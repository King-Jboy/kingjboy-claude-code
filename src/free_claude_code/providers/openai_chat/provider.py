"""Concrete OpenAI-compatible provider and per-request stream execution."""

import asyncio
import json
import sys
import time
import uuid
from collections import OrderedDict
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
)
from contextlib import aclosing, suppress
from dataclasses import dataclass
from typing import Any

import httpx2
from loguru import logger
from openai import (
    AsyncOpenAI,
    AuthenticationError,
    DefaultAsyncHttpx2Client,
    PermissionDeniedError,
    RateLimitError,
)

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.core.anthropic import (
    ContentType,
    FunctionTagToolParser,
    HeuristicToolParser,
    OpenAIToolNameCodec,
    ThinkTagParser,
)
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.streaming import (
    AnthropicStreamLedger,
    accept_tool_json_repair,
    anthropic_ping_frame,
    continuation_suffix,
    make_response_recovery_body,
    make_text_recovery_body,
    make_tool_repair_body,
    map_stop_reason,
    parse_complete_tool_input,
    tool_schemas_by_name,
)
from free_claude_code.core.anthropic.usage import anthropic_input_usage_fields
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.openai_chat_wire import (
    OPENAI_CHAT_SSE_DONE,
    format_chat_completion_sse_chunk,
    format_chat_completion_sse_error,
    new_chat_completion_id,
    serialize_upstream_chat_chunk,
)
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.core.trace import (
    LazyTraceValue,
    provider_chat_body_snapshot,
    trace_event,
)
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderAttempt,
    ProviderRetrySession,
)
from free_claude_code.providers.base import BaseProvider, ProviderConfig
from free_claude_code.providers.failure_policy import (
    RetryableToolProtocolError,
    classify_provider_failure,
    context_window_exceeded_provider_failure,
    is_context_window_finish_reason,
    underlying_provider_error,
)
from free_claude_code.providers.http import (
    close_provider_stream,
    maybe_await_aclose,
)
from free_claude_code.providers.key_pool import ApiKeyPool
from free_claude_code.providers.model_listing import extract_openai_model_infos
from free_claude_code.providers.openai_stream import OpenAIStreamAdapter
from free_claude_code.providers.stream_recovery import (
    HoldbackSignal,
    RecoveryController,
    RecoveryFailureAction,
    TruncatedProviderStreamError,
    _discard_pending_task,
    is_retryable_stream_error,
    iter_with_keepalive,
)

from .output_cap import clamp_output_tokens, parse_output_token_cap
from .profiles import OpenAIChatProfile
from .reasoning_details import StructuredReasoningStream
from .request_policy import (
    _apply_common_openai_chat_policy,
    build_openai_chat_request_body,
)
from .stream_create import create_chat_stream
from .tool_call_identity import AmbiguousToolCallIdentityError
from .tool_calls import (
    OpenAIToolCallAssembler,
    OpenAIToolCallCollector,
    all_emitted_tools_complete,
    has_committed_sse_output,
    iter_heuristic_tool_use_sse,
    started_tool_states,
    tool_call_extra_content,
)
from .usage import (
    clone_without_stream_usage,
    is_stream_usage_rejection,
    nested_usage_int,
    request_stream_usage,
    usage_int,
)

OpenAIAsyncCredentialProvider = Callable[[], Awaitable[str]]

# Keep-alive cadence for an already-committed stream that is waiting on
# recovery. A gap this short stays well inside any client's stream-idle budget.
KEEPALIVE_INTERVAL_SECONDS = 1.5

# How long the upstream may say nothing before the client is sent a keepalive.
# Claude Code gives a pending stream 20s of silence before it shows "Waiting for
# API response" and starts aborting, so this leaves a wide margin while staying
# long enough that an ordinary response never commits the reply early.
UPSTREAM_QUIET_KEEPALIVE_SECONDS = 5.0

# Upstream TLS keep-warm pings run this often, and only while the provider has
# served a request within the idle limit.
KEEPALIVE_PING_INTERVAL_SECONDS = 25.0
KEEPALIVE_IDLE_LIMIT_SECONDS = 300.0

# Strong references so losing hedged opens are closed rather than collected.
_HEDGE_CLEANUP_TASKS: set[asyncio.Task[None]] = set()


async def _settled_within(task: asyncio.Task[Any], timeout: float) -> bool:
    """Return whether ``task`` finished within ``timeout`` seconds."""
    if task.done():
        return True
    done, _ = await asyncio.wait((task,), timeout=timeout)
    return bool(done)


# Yielded in place of a chunk when the upstream has gone quiet long enough that
# the client needs to hear something.
_KEEPALIVE = object()

# Preflighted bodies whose stream never started (the client left, or a later
# preflight check rejected the request) are evicted beyond this many.
_PREPARED_BODY_LIMIT = 16


def _chunks_with_keepalive(
    stream: Any,
    *,
    quiet_after: float = UPSTREAM_QUIET_KEEPALIVE_SECONDS,
    interval: float = KEEPALIVE_INTERVAL_SECONDS,
) -> AsyncGenerator[Any]:
    """Yield upstream chunks, inserting ``_KEEPALIVE`` during long silences."""
    return iter_with_keepalive(
        stream,
        sentinel=_KEEPALIVE,
        quiet_after=quiet_after,
        interval=interval,
        pop_ready=getattr(stream, "pop_ready_nowait", None),
    )


@dataclass(frozen=True, slots=True)
class _CollectedRecoveryOutput:
    text: str
    thinking: str
    tool_calls: tuple[dict[str, Any], ...]
    text_tool_uses: tuple[dict[str, Any], ...] = ()


def _iter_visible_text_events(
    ledger: AnthropicStreamLedger,
    text: str,
) -> Iterator[str]:
    yield from ledger.ensure_text_block()
    yield ledger.emit_text_delta(text)


def _iter_text_parser_events(
    ledger: AnthropicStreamLedger,
    parser: HeuristicToolParser,
    text: str,
    *,
    tool_names: OpenAIToolNameCodec,
) -> Iterator[str]:
    """Route visible text through the established heuristic tool parser."""
    filtered_text, detected_tools = parser.feed(text)
    if filtered_text:
        yield from _iter_visible_text_events(ledger, filtered_text)
    for tool_use in detected_tools:
        yield from iter_heuristic_tool_use_sse(
            ledger,
            tool_use,
            tool_names=tool_names,
        )


def _iter_text_tool_use_events(
    ledger: AnthropicStreamLedger,
    tool_uses: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    tool_names: OpenAIToolNameCodec,
) -> Iterator[str]:
    for tool_use in tool_uses:
        yield from iter_heuristic_tool_use_sse(
            ledger,
            tool_use,
            tool_names=tool_names,
        )


def _body_requests_reasoning(create_body: Mapping[str, Any]) -> bool:
    """Return whether the chat payload explicitly requests model reasoning."""

    def _mapping_requests_reasoning(mapping: Mapping[str, Any]) -> bool:
        effort = mapping.get("reasoning_effort")
        if isinstance(effort, str) and effort.strip().lower() not in (
            "",
            "none",
            "off",
        ):
            return True
        reasoning = mapping.get("reasoning")
        if reasoning is True:
            return True
        if isinstance(reasoning, Mapping):
            if reasoning.get("enabled") is False:
                return False
            r_effort = reasoning.get("effort")
            return not (
                isinstance(r_effort, str)
                and r_effort.strip().lower() in ("none", "off")
            )
        thinking = mapping.get("thinking")
        if thinking is True:
            return True
        if isinstance(thinking, Mapping):
            if thinking.get("enabled") is False:
                return False
            t_type = thinking.get("type")
            return not (
                isinstance(t_type, str) and t_type.strip().lower() == "disabled"
            )
        template_kwargs = mapping.get("chat_template_kwargs")
        return isinstance(template_kwargs, Mapping) and (
            template_kwargs.get("thinking") is True
            or template_kwargs.get("enable_thinking") is True
        )

    if _mapping_requests_reasoning(create_body):
        return True
    extra_body = create_body.get("extra_body")
    return isinstance(extra_body, Mapping) and _mapping_requests_reasoning(extra_body)


class OpenAIChatProvider(BaseProvider):
    """OpenAI-compatible ``/chat/completions`` provider configured by a profile."""

    _supports_deferred_input_tokens: bool = True

    def __init__(
        self,
        config: ProviderConfig,
        *,
        profile: OpenAIChatProfile,
        admission: ProviderAdmissionController,
        default_headers: Mapping[str, str] | None = None,
        api_key_provider: OpenAIAsyncCredentialProvider | None = None,
    ):
        super().__init__(config)
        self._profile = profile
        self._provider_name = profile.provider_name
        self._api_key = config.api_key
        self._base_url = profile.base_url(config.base_url).rstrip("/")
        # Learned per-model output-token caps from upstream 400 rejections, so
        # later requests clamp proactively instead of paying the 400 each time.
        self._model_output_caps: dict[str, int] = {}
        # Bodies converted by preflight_stream, keyed by the request object, so
        # the stream that follows reuses the conversion instead of repeating it.
        self._prepared_bodies: OrderedDict[
            int,
            tuple[
                MessagesRequest,
                ReasoningPolicy,
                dict[str, Any],
                OpenAIToolNameCodec,
            ],
        ] = OrderedDict()
        self._pending_tool_names: tuple[MessagesRequest, OpenAIToolNameCodec] | None = (
            None
        )
        self._admission = admission
        self._default_headers = default_headers
        self._client = self._build_client(api_key_provider or self._api_key)
        self._key_clients_owner: Any = self._client
        self._key_clients: dict[str, Any] = {}
        self._last_synced_rate_limit: int | None = None
        self._hedge_cleanup_tasks: set[asyncio.Task[None]] = set()
        self._key_pool = (
            ApiKeyPool(
                config.api_keys,
                rate_limit=config.key_rate_limit,
                rate_window=config.key_rate_window,
                on_capacity_change=self._sync_pool_rate_limit,
            )
            if config.api_keys and config.key_rate_limit is not None
            else None
        )
        # Counts as activity so a freshly started provider stays eligible for
        # periodic keep-warm pings after the first interval.
        self._last_activity_at = time.monotonic()
        self._keepalive_task: asyncio.Task[None] | None = None
        try:
            loop = asyncio.get_running_loop()
            self._keepalive_task = loop.create_task(self._prewarm_and_keepalive())
        except RuntimeError:
            pass

    def _sync_pool_rate_limit(self, pool_rate_limit: int) -> None:
        """Apply eligible key-pool capacity without exceeding configured rate_limit."""
        set_rate_limit = getattr(self._admission, "set_rate_limit", None)
        if set_rate_limit is None:
            return
        rate_cap = self._config.rate_limit
        effective = (
            min(max(1, pool_rate_limit), max(1, rate_cap))
            if rate_cap is not None
            else max(1, pool_rate_limit)
        )
        if effective == self._last_synced_rate_limit:
            return
        self._last_synced_rate_limit = effective
        set_rate_limit(effective)

    def _build_client(
        self, credential: str | OpenAIAsyncCredentialProvider
    ) -> AsyncOpenAI:
        """Build one client bound to a single credential."""
        config = self._config
        timeout = httpx2.Timeout(
            config.http_read_timeout,
            connect=config.http_connect_timeout,
            read=config.http_read_timeout,
            write=config.http_write_timeout,
        )
        limits = httpx2.Limits(
            max_keepalive_connections=64,
            max_connections=128,
            keepalive_expiry=60.0,
        )
        use_http2 = not (config.proxy and config.proxy.lower().startswith("socks"))
        http_client = DefaultAsyncHttpx2Client(
            proxy=config.proxy or None,
            timeout=timeout,
            limits=limits,
            http2=use_http2,
        )
        return AsyncOpenAI(
            api_key=credential,
            base_url=self._base_url,
            max_retries=0,
            default_headers=self._default_headers,
            timeout=timeout,
            http_client=http_client,
        )

    def _client_for_key(self, key: str) -> Any:
        """Return a cached per-key AsyncOpenAI view sharing the underlying HTTP pool."""
        if self._key_clients_owner is not self._client:
            self._key_clients.clear()
            self._key_clients_owner = self._client
        cached = self._key_clients.get(key)
        if cached is None:
            cached = self._client.with_options(api_key=key)
            self._key_clients[key] = cached
        return cached

    @property
    def api_key_pool(self) -> ApiKeyPool | None:
        """Return this runtime generation's shared credential pool."""
        return self._key_pool

    async def _prewarm_and_keepalive(self) -> None:
        """Keep the upstream TLS socket warm across idle gaps."""
        while True:
            await asyncio.sleep(KEEPALIVE_PING_INTERVAL_SECONDS)
            # An idle proxy has no socket worth keeping warm; pinging anyway is
            # constant traffic to every configured provider for nothing.
            idle_for = time.monotonic() - self._last_activity_at
            if idle_for < KEEPALIVE_IDLE_LIMIT_SECONDS:
                await self.warmup()

    async def warmup(self) -> None:
        """Pre-warm the HTTP/2 TLS socket to the upstream provider."""
        try:
            raw_http = getattr(self._client, "_client", None)
            if raw_http is not None and hasattr(raw_http, "head"):
                await raw_http.head(self._base_url, timeout=3.0)
        except Exception:
            pass

    async def cleanup(self) -> None:
        """Release HTTP client resources."""
        task = getattr(self, "_keepalive_task", None)
        if task is not None:
            self._keepalive_task = None
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        hedge_tasks = list(getattr(self, "_hedge_cleanup_tasks", ()))
        if hedge_tasks:
            for hedge_task in hedge_tasks:
                if not hedge_task.done():
                    hedge_task.cancel()
            await asyncio.gather(*hedge_tasks, return_exceptions=True)
            self._hedge_cleanup_tasks.clear()
        key_pool = getattr(self, "_key_pool", None)
        if key_pool is not None:
            key_pool.close()
        key_clients = getattr(self, "_key_clients", None)
        if key_clients is not None:
            key_clients.clear()
        self._key_clients_owner = None
        client = getattr(self, "_client", None)
        if client is not None:
            await client.close()

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        """Return model metadata from the OpenAI-compatible models endpoint."""
        payload = await self._list_models_payload()
        if not self._profile.model_ids_are_routable:
            return frozenset()
        return extract_openai_model_infos(payload, provider_name=self._provider_name)

    async def _list_models_payload(self) -> Any:
        """Fetch one OpenAI-compatible model-list payload with shared retries."""
        if self._key_pool is None:
            return await self._admission.run_with_retry(
                self._client.models.list,
                provider_failure_override=self._provider_failure_override,
            )

        async def _list_with_pool() -> Any:
            assert self._key_pool is not None
            last_error: Exception | None = None
            for _ in self._config.api_keys:
                key = self._key_pool.get_next_key()
                if key is None:
                    break
                try:
                    payload = await self._client_for_key(key).models.list()
                except AuthenticationError as error:
                    self._key_pool.mark_failed(key)
                    last_error = error
                except PermissionDeniedError as error:
                    if not self._rotate_on_permission_denied():
                        raise
                    self._key_pool.mark_failed(key)
                    last_error = error
                except RateLimitError as error:
                    self._key_pool.mark_rate_limited(key)
                    last_error = error
                else:
                    self._key_pool.mark_succeeded(key)
                    return payload
            if last_error is not None:
                raise last_error
            if self._key_pool.all_keys_disabled():
                raise ExecutionFailure(
                    kind=FailureKind.AUTHENTICATION,
                    status_code=401,
                    message=(
                        "Every API key in the configured pool was disabled after "
                        "repeated authentication failures. Replace the keys and "
                        "restart or re-apply the configuration."
                    ),
                    retryable=False,
                )
            raise ExecutionFailure(
                kind=FailureKind.RATE_LIMIT,
                status_code=429,
                message="No API key in the configured pool is currently available.",
                retryable=True,
            )

        return await self._admission.run_with_retry(
            _list_with_pool,
            provider_failure_override=self._provider_failure_override,
        )

    def _build_request_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> dict[str, Any]:
        """Build a provider request from the immutable profile."""
        pending = getattr(self, "_pending_tool_names", None)
        tool_names = (
            pending[1] if pending is not None and pending[0] is request else None
        )
        body = build_openai_chat_request_body(
            request,
            reasoning=reasoning,
            policy=self._profile.request_policy,
            postprocessors=self._profile.request_postprocessors,
            tool_names=tool_names,
        )
        return self._finalize_chat_body(body, reasoning=reasoning)

    def _finalize_chat_body(
        self,
        body: dict[str, Any],
        *,
        reasoning: ReasoningPolicy,
    ) -> dict[str, Any]:
        """Hook for specialized provider adapters to finalize the chat request body."""
        return body

    def stream_messages(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        response_model: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> AsyncIterator[str]:
        return self.stream_response(
            request,
            input_tokens=input_tokens,
            request_id=request_id,
            response_model=response_model,
            reasoning=reasoning,
        )

    def preflight_stream(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> None:
        """Validate OpenAI-chat request conversion before streaming."""
        tool_names = OpenAIToolNameCodec.from_request(request)
        self._pending_tool_names = (request, tool_names)
        try:
            body = self._build_request_body(request, reasoning=reasoning)
        finally:
            self._pending_tool_names = None
        # The entry holds the request, so its id cannot be reused while cached.
        self._prepared_bodies[id(request)] = (request, reasoning, body, tool_names)
        while len(self._prepared_bodies) > _PREPARED_BODY_LIMIT:
            self._prepared_bodies.popitem(last=False)

    def _peek_prepared_tool_names(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy,
    ) -> OpenAIToolNameCodec | None:
        """Return the preflighted tool-name codec when available for this request."""
        prepared = self._prepared_bodies.get(id(request))
        if prepared is not None and prepared[1] == reasoning:
            return prepared[3]
        return None

    def _stream_request_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy,
        tool_names: OpenAIToolNameCodec | None = None,
    ) -> dict[str, Any]:
        """Return the preflighted body for this request, or convert it now."""
        prepared = self._prepared_bodies.pop(id(request), None)
        if prepared is not None and prepared[1] == reasoning:
            return prepared[2]
        if tool_names is not None:
            self._pending_tool_names = (request, tool_names)
        try:
            return self._build_request_body(request, reasoning=reasoning)
        finally:
            if tool_names is not None:
                self._pending_tool_names = None

    def _handle_extra_reasoning(
        self, delta: Any, ledger: AnthropicStreamLedger, *, output_reasoning: bool
    ) -> Iterator[str]:
        """Hook for provider-specific reasoning."""
        return iter(())

    def _get_retry_request_body(self, error: Exception, body: dict) -> dict | None:
        """Return a modified request body for one retry, or None."""
        return None

    def _provider_failure_override(self, error: Exception) -> ExecutionFailure | None:
        """Return provider-specific failure semantics, or defer to shared policy."""
        return None

    def _stream_failure_override(
        self,
        error: Exception,
        *,
        attempts_started: int,
        stream_opened: bool,
        accepted: bool,
    ) -> ExecutionFailure | None:
        """Return stream-specific retry semantics before shared recovery runs."""
        del attempts_started, stream_opened, accepted
        return self._provider_failure_override(error)

    def _open_failure_override(self, error: Exception) -> ExecutionFailure | None:
        """Classify a failure before any response headers arrived."""
        return self._provider_failure_override(error)

    def _prepare_create_body(self, body: dict[str, Any]) -> dict[str, Any]:
        """Return the body passed to the upstream OpenAI-compatible client."""
        return body

    def _record_tool_call_extra_content(
        self, tool_call_id: str, extra_content: dict[str, Any]
    ) -> None:
        """Hook for providers that must replay OpenAI tool-call metadata later."""

    def _tool_argument_aliases(self, body: dict[str, Any]) -> dict[str, dict[str, str]]:
        """Return provider-specific per-tool argument aliases for this request."""
        return {}

    def _cached_input_tokens(self, usage_info: object) -> int | None:
        """Return the provider's cached-input count from final Chat usage."""
        return nested_usage_int(
            usage_info,
            "prompt_tokens_details",
            "cached_tokens",
        )

    def _cache_write_input_tokens(self, usage_info: object) -> int | None:
        """Return the provider's cache-write count from final Chat usage."""
        return nested_usage_int(
            usage_info,
            "prompt_tokens_details",
            "cache_write_tokens",
        )

    def _anthropic_usage_fields(self, usage_info: Any) -> dict[str, int]:
        """Split standard prompt cache counts for final Anthropic usage."""
        return anthropic_input_usage_fields(
            usage_int(usage_info, "prompt_tokens"),
            cache_read_tokens=self._cached_input_tokens(usage_info),
            cache_creation_tokens=self._cache_write_input_tokens(usage_info),
        )

    async def _create_stream(
        self,
        body: dict,
        retry_session: ProviderRetrySession,
        *,
        raw_chunks: bool = False,
    ) -> tuple[Any, dict, ProviderAttempt]:
        """Create a streaming chat completion with bounded request fallbacks."""
        self._last_activity_at = time.monotonic()
        body = self._apply_learned_output_cap(body)
        used_retry_kinds: set[str] = set()

        while retry_session.can_attempt:
            if isinstance(body.get("model"), str) and body["model"]:
                retry_session.model = body["model"]
            if self._key_pool is not None:
                self._sync_pool_rate_limit(self._key_pool.active_rate_limit())
            attempt = await self._admission.open_attempt(retry_session)
            stream: Any | None = None
            retain_attempt = False
            try:
                create_body = self._prepare_create_body(body)
                stream = (
                    await self._open_chat_stream(create_body, raw_chunks=True)
                    if raw_chunks
                    else await self._open_chat_stream(create_body)
                )
                stream = self._normalize_stream(stream, body)
                retain_attempt = True
                return stream, body, attempt
            except asyncio.CancelledError:
                raise
            except Exception as error:
                retry_body = self._next_create_retry_body(error, body, used_retry_kinds)
                if retry_body is not None and retry_session.can_attempt:
                    await attempt.retry_immediately()
                    body = retry_body
                    continue
                should_retry = await attempt.retry(
                    error,
                    provider_failure_override=self._open_failure_override,
                )
                if not should_retry:
                    raise
            finally:
                if not retain_attempt:
                    if stream is not None:
                        await close_provider_stream(
                            stream,
                            active_error=sys.exception(),
                            provider_name=self._provider_name,
                            request_id=retry_session.request_id,
                        )
                    await attempt.aclose()

        raise RuntimeError("provider retry session exhausted without a final error")

    async def _open_chat_stream(
        self, create_body: dict[str, Any], *, raw_chunks: bool = False
    ) -> Any:
        """Open one upstream stream."""
        if self._key_pool is not None:
            if (
                self._config.key_hedge_delay_seconds > 0.0
                and len(self._config.api_keys) >= 2
            ):
                return await self._open_chat_stream_hedged(
                    create_body, raw_chunks=raw_chunks
                )
            return await self._open_chat_stream_sequential(
                create_body, raw_chunks=raw_chunks
            )
        return OpenAIStreamAdapter(
            await create_chat_stream(self._client, create_body, raw_chunks=raw_chunks)
        )

    async def _open_chat_stream_sequential(
        self,
        create_body: dict[str, Any],
        *,
        prior_error: Exception | None = None,
        raw_chunks: bool = False,
    ) -> Any:
        assert self._key_pool is not None
        last_error: Exception | None = None
        for _ in self._config.api_keys:
            key = self._key_pool.get_next_key()
            if (
                key is None
                and last_error is None
                and hasattr(self._key_pool, "next_available_in")
            ):
                wait_s = self._key_pool.next_available_in()
                if wait_s is not None and 0.0 < wait_s <= 0.25:
                    await asyncio.sleep(wait_s)
                    key = self._key_pool.get_next_key()
            if key is None:
                break
            try:
                stream = await create_chat_stream(
                    self._client_for_key(key), create_body, raw_chunks=raw_chunks
                )
            except AuthenticationError as error:
                self._key_pool.mark_failed(key)
                last_error = error
            except PermissionDeniedError as error:
                if not self._rotate_on_permission_denied():
                    raise
                self._key_pool.mark_failed(key)
                last_error = error
            except RateLimitError as error:
                self._key_pool.mark_rate_limited(key)
                last_error = error
            else:
                self._key_pool.mark_succeeded(key)
                return OpenAIStreamAdapter(stream)
        if last_error is not None:
            raise last_error
        if prior_error is not None:
            raise prior_error
        if self._key_pool.all_keys_disabled():
            # Retrying cannot help, and calling it a rate limit hides the cause.
            raise ExecutionFailure(
                kind=FailureKind.AUTHENTICATION,
                status_code=401,
                message=(
                    "Every API key in the configured pool was disabled after "
                    "repeated authentication failures. Replace the keys and "
                    "restart or re-apply the configuration."
                ),
                retryable=False,
            )
        raise ExecutionFailure(
            kind=FailureKind.RATE_LIMIT,
            status_code=429,
            message="No API key in the configured pool is currently available.",
            retryable=True,
        )

    async def _open_chat_stream_hedged(
        self, create_body: dict[str, Any], *, raw_chunks: bool = False
    ) -> Any:
        key_pool = self._key_pool
        assert key_pool is not None
        hedge_delay = self._config.key_hedge_delay_seconds

        async def _open_on_key(
            key: str,
            *,
            headers_event: asyncio.Event | None = None,
        ) -> OpenAIStreamAdapter[Any]:
            raw_stream = await create_chat_stream(
                self._client_for_key(key), create_body, raw_chunks=raw_chunks
            )
            if headers_event is not None:
                headers_event.set()
            adapter = OpenAIStreamAdapter(raw_stream)
            try:
                found_token = await adapter.prime_first_chunk()
            except BaseException:
                await adapter.aclose()
                raise
            if not found_token:
                await adapter.aclose()
                raise TruncatedProviderStreamError(
                    "Provider stream ended before the first token."
                )
            return adapter

        async def _cancel_task(task: asyncio.Task[Any]) -> None:
            task.cancel()
            try:
                stream_obj = await task
                await maybe_await_aclose(stream_obj)
            except asyncio.CancelledError, Exception:
                pass

        def _handle_key_error(key: str, error: Exception) -> bool:
            if isinstance(error, AuthenticationError):
                key_pool.mark_failed(key)
                return True
            if isinstance(error, PermissionDeniedError):
                if not self._rotate_on_permission_denied():
                    return False
                key_pool.mark_failed(key)
                return True
            if isinstance(error, RateLimitError):
                key_pool.mark_rate_limited(key)
                return True
            return False

        def _acquire_hedged_key(excluded: set[str]) -> tuple[str | None, bool]:
            exclude_arg: str | set[str] = (
                next(iter(excluded)) if len(excluded) == 1 else excluded
            )
            has_distinct_key = (
                key_pool.has_eligible_key(exclude=exclude_arg)
                if hasattr(key_pool, "has_eligible_key")
                else True
            )
            slot_acquired = has_distinct_key and (
                self._admission.try_acquire_hedge_slot()
                if hasattr(self._admission, "try_acquire_hedge_slot")
                else True
            )
            if not slot_acquired:
                return None, False
            try:
                next_key = key_pool.get_next_key(exclude=exclude_arg)
            except TypeError:
                next_key = key_pool.get_next_key()
            if next_key is None or next_key in excluded:
                if hasattr(self._admission, "release_unsent_hedge_slot"):
                    self._admission.release_unsent_hedge_slot()
                elif hasattr(self._admission, "release_hedge_slot"):
                    self._admission.release_hedge_slot()
                return None, False
            return next_key, True

        key1 = key_pool.get_next_key()
        if key1 is None:
            return await self._open_chat_stream_sequential(
                create_body, raw_chunks=raw_chunks
            )

        tasks: dict[asyncio.Task[Any], str] = {}
        used_keys: set[str] = {key1}
        hedge_slots_held = 0
        task1_headers_received = asyncio.Event()
        reasoning_requested = _body_requests_reasoning(create_body)
        try:
            task1: asyncio.Task[Any] = asyncio.create_task(
                _open_on_key(key1, headers_event=task1_headers_received)
            )
            tasks[task1] = key1
            done, _ = await asyncio.wait({task1}, timeout=hedge_delay)

            if task1 in done:
                if task1.cancelled():
                    tasks.clear()
                    raise asyncio.CancelledError
                exc = task1.exception()
                if exc is None:
                    key_pool.mark_succeeded(key1)
                    tasks.clear()
                    return task1.result()
                tasks.clear()
                if isinstance(exc, Exception) and _handle_key_error(key1, exc):
                    return await self._open_chat_stream_sequential(
                        create_body,
                        prior_error=exc,
                        raw_chunks=raw_chunks,
                    )
                if isinstance(exc, BaseException):
                    raise exc

            # When a reasoning-enabled request already received HTTP 200
            # headers, the model is thinking silently rather than stalled in
            # TCP/TLS/queue setup; avoid launching a second billed generation.
            if reasoning_requested and task1_headers_received.is_set():
                logger.debug(
                    "{} key hedging: key ...{} returned headers for a reasoning "
                    "request; waiting instead of double-billing",
                    self._provider_name,
                    key1[-6:] if len(key1) >= 6 else "...",
                )
                key2, acquired2 = None, False
            else:
                # Key 1 did not produce a first token within hedge_delay.
                # Speculatively launch Key 2 if another eligible key exists.
                key2, acquired2 = _acquire_hedged_key(used_keys)
            if acquired2:
                hedge_slots_held += 1

            if key2 is None:
                try:
                    stream_adapter = await task1
                    key_pool.mark_succeeded(key1)
                    tasks.clear()
                    return stream_adapter
                except Exception as exc:
                    tasks.clear()
                    if _handle_key_error(key1, exc):
                        return await self._open_chat_stream_sequential(
                            create_body,
                            prior_error=exc,
                            raw_chunks=raw_chunks,
                        )
                    raise

            used_keys.add(key2)
            logger.info(
                "{} key hedging: key ...{} quiet after {}s, racing with key ...{}",
                self._provider_name,
                key1[-6:] if len(key1) >= 6 else "...",
                hedge_delay,
                key2[-6:] if len(key2) >= 6 else "...",
            )
            task2: asyncio.Task[Any] = asyncio.create_task(_open_on_key(key2))
            tasks[task2] = key2

            # At most two racers. Each racer is a full upstream generation, and
            # a model that thinks silently before its first token would turn a
            # third racer into a third billed completion on most requests.
            hard_exc: BaseException | None = None
            last_rotatable: Exception | None = None
            while tasks:
                done_tasks, _ = await asyncio.wait(
                    tasks.keys(), return_when=asyncio.FIRST_COMPLETED
                )
                for finished in done_tasks:
                    k = tasks.pop(finished)
                    exc = (
                        asyncio.CancelledError()
                        if finished.cancelled()
                        else finished.exception()
                    )
                    if exc is None:
                        winner_stream = finished.result()
                        key_pool.mark_succeeded(k)
                        return winner_stream

                    if hedge_slots_held > 0 and len(tasks) <= hedge_slots_held:
                        if hasattr(self._admission, "release_hedge_slot"):
                            self._admission.release_hedge_slot()
                        hedge_slots_held -= 1
                    if isinstance(exc, Exception) and _handle_key_error(k, exc):
                        last_rotatable = exc
                    elif hard_exc is None:
                        # A later 429 must not hide an earlier 400.
                        hard_exc = exc
                    # Allow any other racing task to complete before aborting

            # A request error is the client's problem. Credential errors still
            # fall through to the rest of the pool.
            if hard_exc is not None:
                raise hard_exc
            return await self._open_chat_stream_sequential(
                create_body,
                prior_error=last_rotatable,
                raw_chunks=raw_chunks,
            )
        finally:
            remaining_tasks = list(tasks.keys())
            if remaining_tasks:
                slots_to_release = (
                    hedge_slots_held
                    if hasattr(self._admission, "release_hedge_slot")
                    else 0
                )
                hedge_slots_held = 0

                async def _cancel_remaining(
                    to_cancel: list[asyncio.Task[Any]],
                    release_count: int,
                ) -> None:
                    try:
                        await asyncio.gather(
                            *(_cancel_task(t) for t in to_cancel),
                            return_exceptions=True,
                        )
                    finally:
                        for _ in range(release_count):
                            self._admission.release_hedge_slot()

                cleanup = asyncio.create_task(
                    _cancel_remaining(remaining_tasks, slots_to_release)
                )
                _HEDGE_CLEANUP_TASKS.add(cleanup)
                self._hedge_cleanup_tasks.add(cleanup)
                cleanup.add_done_callback(_HEDGE_CLEANUP_TASKS.discard)
                cleanup.add_done_callback(self._hedge_cleanup_tasks.discard)
            elif hedge_slots_held > 0 and hasattr(
                self._admission, "release_hedge_slot"
            ):
                for _ in range(hedge_slots_held):
                    self._admission.release_hedge_slot()
                hedge_slots_held = 0

    def _normalize_stream(self, stream: Any, _body: Mapping[str, Any]) -> Any:
        """Return the provider-specific stream view consumed by the base runner."""
        return stream

    def _rotate_on_permission_denied(self) -> bool:
        """Return whether a 403 identifies one credential rather than the request."""
        return True

    def _next_create_retry_body(
        self,
        error: Exception,
        body: dict,
        used_retry_kinds: set[str],
    ) -> dict | None:
        retry_body = self._retry_body_for_output_cap(error, body)
        if retry_body is not None:
            return retry_body

        if "stream_usage" not in used_retry_kinds and is_stream_usage_rejection(error):
            retry_body = clone_without_stream_usage(body)
            if retry_body is not None:
                used_retry_kinds.add("stream_usage")
                logger.warning(
                    "{}_STREAM: retrying without stream_options.include_usage "
                    "after upstream rejection",
                    self._provider_name,
                )
                return retry_body

        if "provider_specific" not in used_retry_kinds:
            retry_body = self._get_retry_request_body(error, body)
            if retry_body is not None:
                used_retry_kinds.add("provider_specific")
                return retry_body

        return None

    def _apply_learned_output_cap(self, body: dict) -> dict:
        """Clamp output tokens to a previously learned cap for this model."""
        model = body.get("model")
        if not isinstance(model, str):
            return body
        cap = self._model_output_caps.get(model)
        if cap is None:
            return body
        clamped = clamp_output_tokens(body, cap)
        return clamped if clamped is not None else body

    def _retry_body_for_output_cap(self, error: Exception, body: dict) -> dict | None:
        """Learn an upstream output-token cap from a 400 and clamp for one retry."""
        cap = parse_output_token_cap(error)
        if cap is None:
            return None
        model = body.get("model")
        if isinstance(model, str):
            previous = self._model_output_caps.get(model)
            cap = cap if previous is None else min(previous, cap)
            self._model_output_caps[model] = cap
        clamped = clamp_output_tokens(body, cap)
        if clamped is None:
            return None
        logger.warning(
            "{}_STREAM: clamping output tokens to {} after upstream cap rejection",
            self._provider_name,
            cap,
        )
        return clamped

    async def stream_openai_chat_passthrough(
        self,
        body: dict[str, Any],
        *,
        request_id: str | None = None,
        response_model: str | None = None,
        reasoning: ReasoningPolicy | None = None,
    ) -> AsyncIterator[str]:
        """Stream an OpenAI Chat Completions body directly without Anthropic conversion."""
        tag = self._provider_name
        req_tag = f" request_id={request_id}" if request_id else ""
        passthrough_body = dict(body)
        _apply_common_openai_chat_policy(passthrough_body, self._profile.request_policy)
        if reasoning is not None:
            self._profile.reasoning.encode(passthrough_body, reasoning)
        completion_id = new_chat_completion_id()
        created_ts = int(time.time())
        resolved_model = response_model or str(passthrough_body.get("model") or "")
        retry_session = self._admission.new_retry_session(request_id=request_id)

        stream: Any | None = None
        attempt: ProviderAttempt | None = None
        emitted_any = False
        try:
            stream, _, attempt = await self._create_stream(
                passthrough_body, retry_session, raw_chunks=True
            )
            async with aclosing(_chunks_with_keepalive(stream)) as chunks:
                async for chunk in chunks:
                    if chunk is _KEEPALIVE:
                        emitted_any = True
                        yield ": keepalive\n\n"
                        continue
                    if not attempt.accepted:
                        await attempt.succeeded()
                    payload = serialize_upstream_chat_chunk(
                        chunk,
                        response_model=resolved_model,
                        completion_id=completion_id,
                        created=created_ts,
                        inplace=isinstance(chunk, dict),
                    )
                    if payload is None:
                        continue
                    emitted_any = True
                    yield format_chat_completion_sse_chunk(payload)
            yield OPENAI_CHAT_SSE_DONE
        except asyncio.CancelledError, GeneratorExit:
            raise
        except Exception as raw_error:
            failure = self._provider_failure_override(
                raw_error
            ) or classify_provider_failure(
                raw_error,
                provider_name=tag,
                read_timeout_s=self._config.http_read_timeout,
                request_id=request_id,
            )
            self._log_stream_transport_error(
                tag,
                req_tag,
                raw_error,
                request_id=request_id,
                downstream_model=str(passthrough_body.get("model") or ""),
                attempts_started=retry_session.attempts_started,
                max_attempts=retry_session.max_attempts,
            )
            if not emitted_any:
                raise failure from raw_error
            yield format_chat_completion_sse_error(failure)
            yield OPENAI_CHAT_SSE_DONE
        finally:
            if stream is not None:
                await close_provider_stream(
                    stream,
                    active_error=sys.exception(),
                    provider_name=tag,
                    request_id=request_id,
                )
            if attempt is not None:
                await attempt.aclose()

    def stream_response(
        self,
        request: MessagesRequest,
        input_tokens: int | Awaitable[int] = 0,
        *,
        request_id: str | None = None,
        response_model: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> AsyncIterator[str]:
        """Stream response in Anthropic SSE format."""
        runner = _OpenAIChatStreamRunner(
            self,
            request=request,
            input_tokens=input_tokens,
            request_id=request_id,
            response_model=response_model,
            reasoning=reasoning,
        )
        return runner.run_with_timing()


def _reserved_anthropic_tool_ids(request: MessagesRequest) -> frozenset[str]:
    """Return prior tool-use IDs that generated output must not reuse."""
    ids: set[str] = set()
    for message in request.messages:
        content = getattr(message, "content", None)
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_id = block.get("id")
                    if isinstance(tool_id, str) and tool_id.strip():
                        ids.add(tool_id)
                elif (
                    hasattr(block, "id") and getattr(block, "type", None) == "tool_use"
                ):
                    tool_id = getattr(block, "id", None)
                    if isinstance(tool_id, str) and tool_id.strip():
                        ids.add(tool_id)
    return frozenset(ids)


class _OpenAIChatStreamRunner:
    """Own one OpenAI-chat request's stream, parsing, and recovery state."""

    def __init__(
        self,
        provider: OpenAIChatProvider,
        *,
        request: MessagesRequest,
        input_tokens: int | Awaitable[int],
        request_id: str | None,
        response_model: str | None,
        reasoning: ReasoningPolicy,
    ) -> None:
        self._provider = provider
        self._request = request
        self._input_tokens_source: int | Awaitable[int] = input_tokens
        self._input_tokens = input_tokens if isinstance(input_tokens, int) else 0
        self._request_id = request_id
        self._response_model = (
            request.model if response_model is None else response_model
        )
        self._reasoning = reasoning
        self._tool_names = provider._peek_prepared_tool_names(
            request, reasoning=reasoning
        ) or OpenAIToolNameCodec.from_request(request)
        self._allowed_heuristic_web_tools: frozenset[str] = frozenset(
            tool.name for tool in (request.tools or ()) if tool.name
        )
        self._message_id = f"msg_{uuid.uuid4()}"
        self._tool_calls = self._new_tool_calls()
        # Filled in by run() for the timing line.
        self._retry_session: ProviderRetrySession | None = None
        self._downstream_model: object = None
        self._headers_at: float | None = None

    async def run_with_timing(self) -> AsyncIterator[str]:
        """Run the stream, then log one INFO line with where its time went."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        first_token: float | None = None
        first_answer: float | None = None
        outcome = "cancelled"
        try:
            async with aclosing(self.run()) as events:
                async for event in events:
                    if first_answer is None and event.startswith(
                        "event: content_block_delta"
                    ):
                        now = loop.time()
                        if first_token is None:
                            first_token = now
                        if '"text_delta"' in event or '"input_json_delta"' in event:
                            first_answer = now
                    elif event.startswith("event: message_stop"):
                        # Clients hang up as soon as this arrives, before the
                        # stream ends; the answer was delivered in full.
                        outcome = "completed"
                    yield event
            outcome = "completed"
        except Exception as error:
            outcome = type(error).__name__
            raise
        finally:

            def since_start(moment: float | None) -> str:
                return "-" if moment is None else f"{moment - started:.1f}s"

            logger.info(
                "{}_REQUEST: request_id={} model={} outcome={} attempts={} "
                "headers={} first_token={} first_answer={} total={}",
                self._provider._provider_name,
                self._request_id,
                self._downstream_model,
                outcome,
                self._retry_session.attempts_started if self._retry_session else 0,
                since_start(self._headers_at),
                since_start(first_token),
                since_start(first_answer),
                since_start(loop.time()),
            )

    async def run(self) -> AsyncGenerator[str]:
        """Convert the upstream OpenAI-chat stream into Anthropic SSE."""
        tag = self._provider._provider_name
        req_tag = f" request_id={self._request_id}" if self._request_id else ""
        ledger = self._new_ledger()
        recovery = RecoveryController()
        retry_session = self._provider._admission.new_retry_session(
            request_id=self._request_id
        )
        self._retry_session = retry_session

        def hold_event(event: str) -> list[str] | tuple[str]:
            if recovery.committed:
                return (event,)
            return recovery.push(event)

        def _hold_events_uncommitted(events: Iterator[str]) -> Iterator[str]:
            for event in events:
                yield from recovery.push(event)

        def hold_events(events: Iterator[str]) -> Iterator[str]:
            if recovery.committed:
                return events
            return _hold_events_uncommitted(events)

        body = self._provider._stream_request_body(
            self._request,
            reasoning=self._reasoning,
            tool_names=self._tool_names,
        )
        request_stream_usage(body)
        self._downstream_model = body.get("model")
        if isinstance(self._downstream_model, str) and self._downstream_model:
            retry_session.model = self._downstream_model
        output_reasoning = self._reasoning.output_enabled
        trace_event(
            stage="provider",
            event="provider.request.sent",
            source="provider",
            provider=tag,
            request_id=self._request_id,
            gateway_model=self._response_model,
            downstream_model=body.get("model"),
            message_count=len(body.get("messages", [])),
            tool_count=len(body.get("tools", [])),
            body=LazyTraceValue(
                lambda snapshot_body=body: provider_chat_body_snapshot(snapshot_body)
            ),
        )

        think_parser = ThinkTagParser()
        function_tag_parser = FunctionTagToolParser(
            self._request,
            tool_names=self._tool_names,
        )
        heuristic_parser = HeuristicToolParser(
            allowed_web_tools=self._allowed_heuristic_web_tools,
        )
        finish_reason = None
        usage_info = None
        tool_argument_aliases: dict[str, dict[str, str]] = {}
        tool_argument_alias_buffers: dict[int, str] = {}
        tool_name_buffers: dict[int, str] = {}

        while True:
            structured_reasoning = (
                StructuredReasoningStream()
                if self._provider._profile.structured_reasoning_details
                else None
            )
            stream: Any | None = None
            attempt: ProviderAttempt | None = None
            stream_opened = False
            try:
                # Launch the upstream HTTP stream first so deferred background
                # token counting overlaps with admission, connect, and prefill.
                # Opening the stream is the other place this request can go
                # quiet, and the longer of the two: it covers admission, the
                # connect, and however long the model takes
                # to return response headers. Measured at 209s on a loaded NIM
                # model, against a client that gives up at 20.
                create_task = asyncio.ensure_future(
                    self._provider._create_stream(body, retry_session)
                )
                try:
                    waited = 0.0
                    while not await _settled_within(
                        create_task, KEEPALIVE_INTERVAL_SECONDS
                    ):
                        waited += KEEPALIVE_INTERVAL_SECONDS
                        # A queued upstream withholds its headers, so this wait
                        # gets the same quiet threshold as the chunk wait below.
                        if (
                            recovery.committed
                            or waited >= UPSTREAM_QUIET_KEEPALIVE_SECONDS
                        ):
                            if not ledger.message_started:
                                ledger.input_tokens = await self._resolve_input_tokens()
                                for event in hold_event(ledger.message_start()):
                                    yield event
                            for event in recovery.flush():
                                yield event
                            yield anthropic_ping_frame()
                except BaseException:
                    if not create_task.done():
                        await _discard_pending_task(create_task)
                    if (
                        create_task.done()
                        and not create_task.cancelled()
                        and create_task.exception() is None
                    ):
                        stream, _, attempt = create_task.result()
                    raise
                stream, body, attempt = create_task.result()
                stream_opened = True
                if not ledger.message_started:
                    ledger.input_tokens = await self._resolve_input_tokens()
                    for event in hold_event(ledger.message_start()):
                        yield event
                if self._headers_at is None:
                    self._headers_at = asyncio.get_running_loop().time()
                tool_argument_aliases = self._provider._tool_argument_aliases(body)
                async with recovery.read_stream(
                    _chunks_with_keepalive(
                        stream,
                        quiet_after=UPSTREAM_QUIET_KEEPALIVE_SECONDS,
                        interval=KEEPALIVE_INTERVAL_SECONDS,
                    )
                ) as chunks:
                    async for chunk in chunks:
                        if chunk is HoldbackSignal.EXPIRED:
                            for event in recovery.flush():
                                yield event
                            continue
                        if chunk is _KEEPALIVE:
                            # message_start is still sitting in the holdback buffer,
                            # and a ping ahead of it would be an illegal event order.
                            # Releasing it here is what commits the response.
                            for event in recovery.flush():
                                yield event
                            yield anthropic_ping_frame()
                            continue
                        if not attempt.accepted:
                            await attempt.succeeded()
                        chunk_usage = getattr(chunk, "usage", None)
                        if chunk_usage is not None:
                            usage_info = chunk_usage

                        if not chunk.choices:
                            continue

                        choice = chunk.choices[0]
                        # Some backends send the terminal chunk with no delta,
                        # so the finish reason is read before that guard.
                        if choice.finish_reason:
                            finish_reason = choice.finish_reason
                            if is_context_window_finish_reason(finish_reason):
                                raise context_window_exceeded_provider_failure()
                            logger.debug("{} finish_reason: {}", tag, finish_reason)

                        delta = getattr(choice, "delta", None)
                        if delta is None:
                            continue

                        reasoning = self._provider._profile.reasoning_delta(delta)
                        if output_reasoning:
                            if structured_reasoning is not None:
                                for event in structured_reasoning.events(
                                    delta,
                                    ledger,
                                    native_reasoning=reasoning,
                                ):
                                    for out_event in hold_event(event):
                                        yield out_event
                            elif reasoning is not None:
                                for event in hold_events(
                                    ledger.ensure_thinking_block()
                                ):
                                    yield event
                                if reasoning:
                                    for event in hold_event(
                                        ledger.emit_thinking_delta(reasoning)
                                    ):
                                        yield event

                        for event in self._provider._handle_extra_reasoning(
                            delta,
                            ledger,
                            output_reasoning=output_reasoning,
                        ):
                            for out_event in hold_event(event):
                                yield out_event

                        native_tool_calls = delta.tool_calls
                        if native_tool_calls:
                            released_text = function_tag_parser.disable()
                            if released_text:
                                for event in hold_events(
                                    _iter_visible_text_events(
                                        ledger,
                                        released_text,
                                    )
                                ):
                                    yield event

                        if delta.content:
                            for part in think_parser.feed(delta.content):
                                if part.type == ContentType.THINKING:
                                    if not output_reasoning:
                                        continue
                                    for event in hold_events(
                                        ledger.ensure_thinking_block()
                                    ):
                                        yield event
                                    for event in hold_event(
                                        ledger.emit_thinking_delta(part.content)
                                    ):
                                        yield event
                                else:
                                    safe_text = function_tag_parser.feed(part.content)
                                    if safe_text:
                                        for event in hold_events(
                                            _iter_text_parser_events(
                                                ledger,
                                                heuristic_parser,
                                                safe_text,
                                                tool_names=self._tool_names,
                                            )
                                        ):
                                            yield event

                        if native_tool_calls:
                            for event in hold_events(ledger.close_content_blocks()):
                                yield event
                            for tool_call in native_tool_calls:
                                extra_content = tool_call_extra_content(tool_call)
                                fn = getattr(tool_call, "function", None)
                                tool_call_info = {
                                    "index": tool_call.index,
                                    "id": tool_call.id,
                                    "function": {
                                        "name": getattr(fn, "name", None)
                                        if fn is not None
                                        else None,
                                        "arguments": (
                                            getattr(fn, "arguments", "") or ""
                                        )
                                        if fn is not None
                                        else "",
                                    },
                                }
                                if extra_content:
                                    tool_call_info["extra_content"] = extra_content
                                for event in self._tool_calls.process_tool_call(
                                    tool_call_info,
                                    ledger,
                                    tool_names=self._tool_names,
                                    tool_name_buffers=tool_name_buffers,
                                    tool_argument_aliases=tool_argument_aliases,
                                    tool_argument_alias_buffers=tool_argument_alias_buffers,
                                ):
                                    for out_event in hold_event(event):
                                        yield out_event

                if finish_reason is None:
                    raise TruncatedProviderStreamError(
                        "Provider stream ended without finish_reason."
                    )
                if any(
                    not self._tool_names.is_unchanged_name(name)
                    for name in tool_name_buffers.values()
                ):
                    raise TruncatedProviderStreamError(
                        "Provider stream ended with an incomplete tool name."
                    )

                remaining = think_parser.flush()
                if remaining:
                    if remaining.type == ContentType.THINKING:
                        if output_reasoning:
                            for event in hold_events(ledger.ensure_thinking_block()):
                                yield event
                            for event in hold_event(
                                ledger.emit_thinking_delta(remaining.content)
                            ):
                                yield event
                    else:
                        safe_text = function_tag_parser.feed(remaining.content)
                        if safe_text:
                            for event in hold_events(
                                _iter_text_parser_events(
                                    ledger,
                                    heuristic_parser,
                                    safe_text,
                                    tool_names=self._tool_names,
                                )
                            ):
                                yield event

                fallback_text, function_tag_tools = function_tag_parser.finish()
                if fallback_text:
                    for event in hold_events(
                        _iter_visible_text_events(
                            ledger,
                            fallback_text,
                        )
                    ):
                        yield event
                for event in hold_events(
                    _iter_text_tool_use_events(
                        ledger,
                        function_tag_tools,
                        tool_names=self._tool_names,
                    )
                ):
                    yield event
                heuristic_tools = heuristic_parser.flush()
                if heuristic_text := heuristic_parser.flush_text():
                    for event in hold_events(
                        _iter_visible_text_events(ledger, heuristic_text)
                    ):
                        yield event
                for event in hold_events(
                    _iter_text_tool_use_events(
                        ledger,
                        heuristic_tools,
                        tool_names=self._tool_names,
                    )
                ):
                    yield event
                break

            except asyncio.CancelledError, GeneratorExit:
                raise
            except Exception as error:
                retry_body = None
                if (
                    attempt is not None
                    and not attempt.accepted
                    and retry_session.can_attempt
                ):
                    retry_body = self._provider._get_retry_request_body(error, body)
                if retry_body is not None and attempt is not None:
                    await attempt.retry_immediately()
                    body = retry_body
                    trace_event(
                        stage="provider",
                        event="provider.recovery.request_corrected",
                        source="provider",
                        provider=tag,
                        request_id=self._request_id,
                        attempts_started=retry_session.attempts_started,
                        max_attempts=retry_session.max_attempts,
                    )
                    if not recovery.committed:
                        ledger = self._new_ledger()
                        recovery = RecoveryController()
                    think_parser = ThinkTagParser()
                    function_tag_parser = FunctionTagToolParser(
                        self._request,
                        tool_names=self._tool_names,
                    )
                    heuristic_parser = HeuristicToolParser(
                        allowed_web_tools=self._allowed_heuristic_web_tools,
                    )
                    finish_reason = None
                    usage_info = None
                    tool_argument_aliases = {}
                    tool_argument_alias_buffers = {}
                    tool_name_buffers = {}
                    self._tool_calls = self._new_tool_calls()
                    continue
                if attempt is not None:
                    if attempt.accepted:
                        await attempt.retry_after_acceptance(
                            error,
                            provider_failure_override=(
                                lambda stream_error, attempts_started=retry_session.attempts_started, stream_was_opened=stream_opened: (
                                    self._provider._stream_failure_override(
                                        stream_error,
                                        attempts_started=attempts_started,
                                        stream_opened=stream_was_opened,
                                        accepted=True,
                                    )
                                )
                            ),
                        )
                    else:
                        await attempt.retry(
                            error,
                            provider_failure_override=(
                                lambda stream_error, attempts_started=retry_session.attempts_started, stream_was_opened=stream_opened: (
                                    self._provider._stream_failure_override(
                                        stream_error,
                                        attempts_started=attempts_started,
                                        stream_opened=stream_was_opened,
                                        accepted=False,
                                    )
                                )
                            ),
                        )
                generated_output = has_committed_sse_output(ledger)
                identity_failure = isinstance(error, AmbiguousToolCallIdentityError)
                complete_tool_salvageable = (
                    not identity_failure
                    and generated_output
                    and ledger.has_emitted_tool_block()
                    and all_emitted_tools_complete(ledger, self._request)
                )
                decision = recovery.advance_failure(
                    error,
                    stream_opened=stream_opened,
                    generated_output=generated_output,
                    complete_tool_salvageable=complete_tool_salvageable,
                    attempts_remaining=retry_session.attempts_remaining,
                    retryable_override=(
                        attempt.failure_retryable if attempt is not None else None
                    ),
                )
                if decision.action == RecoveryFailureAction.EARLY_RETRY:
                    trace_event(
                        stage="provider",
                        event="provider.recovery.early_retry",
                        source="provider",
                        provider=tag,
                        request_id=self._request_id,
                        attempts_started=retry_session.attempts_started,
                        max_attempts=retry_session.max_attempts,
                        retryable=True,
                    )
                    ledger = self._new_ledger()
                    # A keepalive already delivered message_start; do not repeat it.
                    ledger.message_started = decision.committed
                    think_parser = ThinkTagParser()
                    function_tag_parser = FunctionTagToolParser(
                        self._request,
                        tool_names=self._tool_names,
                    )
                    heuristic_parser = HeuristicToolParser(
                        allowed_web_tools=self._allowed_heuristic_web_tools,
                    )
                    finish_reason = None
                    usage_info = None
                    tool_argument_aliases = {}
                    tool_argument_alias_buffers = {}
                    tool_name_buffers = {}
                    self._tool_calls = self._new_tool_calls()
                    continue

                if decision.action == RecoveryFailureAction.MIDSTREAM_RECOVERY:
                    if stream is not None:
                        await close_provider_stream(
                            stream,
                            active_error=error,
                            provider_name=tag,
                            request_id=self._request_id,
                        )
                        stream = None
                    if attempt is not None:
                        await attempt.aclose()
                        attempt = None
                    recovery_task = asyncio.create_task(
                        self._recovery_events(
                            body=body,
                            ledger=ledger,
                            error=error,
                            tool_argument_alias_buffers=tool_argument_alias_buffers,
                            output_reasoning=output_reasoning,
                            retry_session=retry_session,
                            usage_info=usage_info,
                        ),
                        name="fcc-provider-midstream-recovery",
                    )
                    try:
                        # Recovery can wait on upstream admission.
                        # Keep-alive frames are only safe once this response is
                        # already committed; before that, the HTTP boundary must
                        # stay free to report a failure as typed non-2xx JSON.
                        while decision.committed and not await _settled_within(
                            recovery_task, KEEPALIVE_INTERVAL_SECONDS
                        ):
                            yield anthropic_ping_frame()
                        recovery_events = await recovery_task
                    except Exception as recovery_error:
                        trace_event(
                            stage="provider",
                            event="provider.recovery.failed",
                            source="provider",
                            provider=tag,
                            request_id=self._request_id,
                            exc_type=type(recovery_error).__name__,
                        )
                        recovery_failure = classify_provider_failure(
                            underlying_provider_error(recovery_error),
                            provider_name=tag,
                            read_timeout_s=self._provider._config.http_read_timeout,
                            request_id=self._request_id,
                            provider_failure_override=(
                                self._provider._provider_failure_override
                            ),
                        )
                        if recovery_failure.kind is FailureKind.CONTEXT_WINDOW_EXCEEDED:
                            error = recovery_failure
                        recovery_events = None
                    finally:
                        await _discard_pending_task(recovery_task)
                    if recovery_events is not None:
                        for event in recovery.flush_uncommitted(decision):
                            yield event
                        for event in recovery_events:
                            yield event
                        return

                reported_error = underlying_provider_error(error)
                self._provider._log_stream_transport_error(
                    tag,
                    req_tag,
                    reported_error,
                    request_id=self._request_id,
                    downstream_model=body.get("model"),
                    attempts_started=retry_session.attempts_started,
                    max_attempts=retry_session.max_attempts,
                )
                failure = classify_provider_failure(
                    reported_error,
                    provider_name=tag,
                    read_timeout_s=self._provider._config.http_read_timeout,
                    request_id=self._request_id,
                    provider_failure_override=(
                        self._provider._provider_failure_override
                        if stream_opened
                        else self._provider._open_failure_override
                    ),
                )
                error_trace: dict[str, Any] = {
                    "stage": "provider",
                    "event": "provider.response.error",
                    "source": "provider",
                    "provider": tag,
                    "request_id": self._request_id,
                    "downstream_model": body.get("model"),
                    "attempts_started": retry_session.attempts_started,
                    "max_attempts": retry_session.max_attempts,
                    "exc_type": type(reported_error).__name__,
                    "failure_kind": failure.kind.value,
                    "status_code": failure.status_code,
                    "provider_retryable": failure.retryable,
                }
                if self._provider._config.log_api_error_tracebacks:
                    error_trace["error_message"] = failure.message
                trace_event(**error_trace)
                if (
                    not decision.committed
                    and decision.has_buffered
                    and complete_tool_salvageable
                ):
                    for event in recovery.flush():
                        yield event
                elif not decision.committed:
                    recovery.discard()
                    raise failure from error
                for event in ledger.close_unclosed_blocks():
                    yield event
                raise failure from error
            finally:
                if stream is not None:
                    await close_provider_stream(
                        stream,
                        active_error=sys.exception(),
                        provider_name=tag,
                        request_id=self._request_id,
                    )
                if attempt is not None:
                    await attempt.aclose()

        for event in self._tool_calls.flush_tool_name_buffers(
            ledger,
            tool_names=self._tool_names,
            tool_name_buffers=tool_name_buffers,
            tool_argument_aliases=tool_argument_aliases,
            tool_argument_alias_buffers=tool_argument_alias_buffers,
        ):
            for out_event in hold_event(event):
                yield out_event

        has_emitted_tool = ledger.has_emitted_tool_block()
        has_content_blocks = (
            ledger.blocks.text_index != -1
            or ledger.blocks.thinking_index != -1
            or has_emitted_tool
        )
        if not has_content_blocks or (
            not has_emitted_tool
            and not ledger.accumulated_text.strip()
            and ledger.accumulated_reasoning.strip()
        ):
            for event in hold_events(ledger.ensure_text_block()):
                yield event
            for event in hold_event(ledger.emit_text_delta(" ")):
                yield event

        for event in self._tool_calls.flush_tool_argument_alias_buffers(
            ledger, tool_argument_aliases, tool_argument_alias_buffers
        ):
            for out_event in hold_event(event):
                yield out_event

        for event in self._tool_calls.flush_task_arg_buffers(
            ledger, tool_argument_aliases
        ):
            for out_event in hold_event(event):
                yield out_event

        for event in hold_events(ledger.close_all_blocks()):
            yield event

        completion = usage_int(usage_info, "completion_tokens")
        if isinstance(completion, int):
            output_tokens = completion
        else:
            output_tokens = ledger.estimate_output_tokens()
        provider_input = usage_int(usage_info, "prompt_tokens")
        if provider_input is not None:
            logger.debug(
                "TOKEN_ESTIMATE: our={} provider={} diff={:+d}",
                self._input_tokens,
                provider_input,
                provider_input - self._input_tokens,
            )
        input_tokens = (
            provider_input if provider_input is not None else self._input_tokens
        )
        trace_event(
            stage="provider",
            event="provider.response.completed",
            source="provider",
            provider=tag,
            request_id=self._request_id,
            finish_reason=(None if finish_reason is None else str(finish_reason)),
            output_tokens=output_tokens,
            prompt_tokens=input_tokens,
            prompt_tokens_estimate=self._input_tokens,
        )
        for event in hold_event(
            ledger.message_delta(
                ledger.final_stop_reason(map_stop_reason(finish_reason)),
                output_tokens,
                input_tokens=input_tokens,
                usage_fields=self._provider._anthropic_usage_fields(usage_info),
            )
        ):
            yield event
        for event in hold_event(ledger.message_stop()):
            yield event
        for event in recovery.flush():
            yield event

    async def _collect_recovery_output(
        self,
        body: dict[str, Any],
        *,
        include_reasoning: bool,
        retry_session: ProviderRetrySession,
    ) -> _CollectedRecoveryOutput:
        """Collect one complete buffered continuation response."""
        last_error: Exception | None = None
        while retry_session.can_attempt:
            stream: Any | None = None
            attempt: ProviderAttempt | None = None
            try:
                stream, accepted_body, attempt = await self._provider._create_stream(
                    body,
                    retry_session,
                )
                text_parts: list[str] = []
                thinking_parts: list[str] = []
                text_tool_uses: list[dict[str, Any]] = []
                tool_calls = OpenAIToolCallCollector()
                terminal_seen = False
                recovery_think_parser = ThinkTagParser()
                recovery_function_tag_parser = FunctionTagToolParser(
                    self._request,
                    tool_names=self._tool_names,
                )
                recovery_heuristic_parser = HeuristicToolParser(
                    allowed_web_tools=self._allowed_heuristic_web_tools,
                )

                for_parts = (
                    recovery_function_tag_parser,
                    recovery_heuristic_parser,
                    text_parts,
                    text_tool_uses,
                )

                def _consume_visible_text(
                    raw_text: str,
                    _state: tuple[
                        FunctionTagToolParser,
                        HeuristicToolParser,
                        list[str],
                        list[dict[str, Any]],
                    ] = for_parts,
                ) -> None:
                    fn_parser, heur_parser, t_parts, t_tools = _state
                    safe_text = fn_parser.feed(raw_text)
                    if not safe_text:
                        return
                    filtered_text, detected_tools = heur_parser.feed(safe_text)
                    if filtered_text:
                        t_parts.append(filtered_text)
                    t_tools.extend(detected_tools)

                async for chunk in stream:
                    if not attempt.accepted:
                        await attempt.succeeded()
                    if not getattr(chunk, "choices", None):
                        continue
                    choice = chunk.choices[0]
                    finish_reason = choice.finish_reason
                    if is_context_window_finish_reason(finish_reason):
                        raise context_window_exceeded_provider_failure()
                    if finish_reason is not None:
                        terminal_seen = True
                    delta = choice.delta
                    if delta is None:
                        continue
                    if include_reasoning:
                        reasoning = self._provider._profile.reasoning_delta(delta)
                        if reasoning:
                            thinking_parts.append(reasoning)
                    native_tool_calls = getattr(delta, "tool_calls", None)
                    if (
                        isinstance(native_tool_calls, list | tuple)
                        and native_tool_calls
                    ):
                        released_text = recovery_function_tag_parser.disable()
                        if released_text:
                            filtered_text, detected_tools = (
                                recovery_heuristic_parser.feed(released_text)
                            )
                            if filtered_text:
                                text_parts.append(filtered_text)
                            text_tool_uses.extend(detected_tools)
                    content = getattr(delta, "content", None)
                    if isinstance(content, str) and content:
                        for part in recovery_think_parser.feed(content):
                            if part.type == ContentType.THINKING:
                                if include_reasoning:
                                    thinking_parts.append(part.content)
                            else:
                                _consume_visible_text(part.content)
                    if isinstance(native_tool_calls, list | tuple):
                        for tool_call in native_tool_calls:
                            tool_calls.add(tool_call)

                remaining = recovery_think_parser.flush()
                if remaining:
                    if remaining.type == ContentType.THINKING:
                        if include_reasoning:
                            thinking_parts.append(remaining.content)
                    else:
                        _consume_visible_text(remaining.content)

                fallback_text, function_tag_tools = (
                    recovery_function_tag_parser.finish()
                )
                if fallback_text:
                    filtered_text, detected_tools = recovery_heuristic_parser.feed(
                        fallback_text
                    )
                    if filtered_text:
                        text_parts.append(filtered_text)
                    text_tool_uses.extend(detected_tools)
                text_tool_uses.extend(function_tag_tools)

                heuristic_tools = recovery_heuristic_parser.flush()
                if heuristic_text := recovery_heuristic_parser.flush_text():
                    text_parts.append(heuristic_text)
                text_tool_uses.extend(heuristic_tools)

                completed_tool_calls = tool_calls.completed_calls(
                    tool_schemas_by_name(self._request),
                    tool_names=self._tool_names,
                    tool_argument_aliases=self._provider._tool_argument_aliases(
                        accepted_body
                    ),
                )
                if tool_calls.has_calls and completed_tool_calls is None:
                    raise TruncatedProviderStreamError(
                        "Recovery stream ended with an incomplete tool call."
                    )
                if (
                    not terminal_seen
                    and not completed_tool_calls
                    and not text_tool_uses
                ):
                    raise TruncatedProviderStreamError(
                        "Recovery stream ended without finish_reason."
                    )
                return _CollectedRecoveryOutput(
                    text="".join(text_parts),
                    thinking="".join(thinking_parts),
                    tool_calls=completed_tool_calls or (),
                    text_tool_uses=tuple(text_tool_uses),
                )
            except Exception as error:
                last_error = error
                retryable = is_retryable_stream_error(error)
                if attempt is not None:
                    if attempt.accepted:
                        await attempt.retry_after_acceptance(
                            error,
                            provider_failure_override=(
                                self._provider._provider_failure_override
                            ),
                        )
                    else:
                        await attempt.retry(
                            error,
                            provider_failure_override=(
                                self._provider._provider_failure_override
                            ),
                        )
                    if attempt.failure_retryable is not None:
                        retryable = attempt.failure_retryable
                if (
                    not retryable
                    or not retry_session.can_attempt
                    or (
                        isinstance(error, AmbiguousToolCallIdentityError)
                        and terminal_seen
                    )
                ):
                    raise
                trace_event(
                    stage="provider",
                    event="provider.recovery.retry",
                    source="provider",
                    provider=self._provider._provider_name,
                    recovery_kind="openai_text",
                    attempts_started=retry_session.attempts_started,
                    max_attempts=retry_session.max_attempts,
                    exc_type=type(error).__name__,
                )
            finally:
                if stream is not None:
                    await maybe_await_aclose(stream)
                if attempt is not None:
                    await attempt.aclose()
        if last_error is not None:
            raise last_error
        return _CollectedRecoveryOutput(text="", thinking="", tool_calls=())

    def _new_tool_calls(self) -> OpenAIToolCallAssembler:
        """Return an assembler with no identities from an earlier attempt."""
        return OpenAIToolCallAssembler(
            reserved_tool_ids=_reserved_anthropic_tool_ids(self._request),
            record_extra_content=self._provider._record_tool_call_extra_content,
        )

    def _recovered_message_delta(
        self,
        ledger: AnthropicStreamLedger,
        usage_info: object,
        fallback_stop: str,
    ) -> str:
        """Finish a recovered stream with upstream usage when a chunk already had it."""
        if usage_info is None:
            return ledger.message_delta(
                ledger.final_stop_reason(fallback_stop),
                ledger.estimate_output_tokens(),
            )
        completion = usage_int(usage_info, "completion_tokens")
        output_tokens = (
            completion
            if isinstance(completion, int)
            else ledger.estimate_output_tokens()
        )
        provider_input = usage_int(usage_info, "prompt_tokens")
        input_tokens = (
            provider_input if provider_input is not None else self._input_tokens
        )
        return ledger.message_delta(
            ledger.final_stop_reason(fallback_stop),
            output_tokens,
            input_tokens=input_tokens,
            usage_fields=self._provider._anthropic_usage_fields(usage_info),
        )

    async def _recovery_events(
        self,
        *,
        body: dict[str, Any],
        ledger: AnthropicStreamLedger,
        error: Exception,
        tool_argument_alias_buffers: dict[int, str],
        output_reasoning: bool,
        retry_session: ProviderRetrySession,
        usage_info: object = None,
    ) -> list[str] | None:
        """Build terminal recovery events when the interrupted stream permits it."""
        if not is_retryable_stream_error(error):
            return None

        if ledger.has_emitted_tool_block():
            if not all_emitted_tools_complete(ledger, self._request):
                repair_events = await self._repair_tool_args(
                    body=body,
                    ledger=ledger,
                    tool_argument_alias_buffers=tool_argument_alias_buffers,
                    retry_session=retry_session,
                )
                if repair_events is None:
                    return None
            else:
                repair_events = []
            events = list(repair_events)
            events.extend(ledger.close_all_blocks())
            events.append(self._recovered_message_delta(ledger, usage_info, "end_turn"))
            events.append(ledger.message_stop())
            trace_event(
                stage="provider",
                event="provider.recovery.tool_salvaged",
                source="provider",
                provider=self._provider._provider_name,
                request_id=self._request_id,
            )
            return events

        partial_text = ledger.accumulated_text
        partial_thinking = ledger.accumulated_reasoning
        if not partial_text and not partial_thinking:
            return None

        if isinstance(error, RetryableToolProtocolError):
            recovery_body = make_response_recovery_body(
                body,
                partial_text,
                partial_thinking,
            )
        else:
            recovery_body = make_text_recovery_body(
                body,
                partial_text,
                partial_thinking,
            )
        recovered = await self._collect_recovery_output(
            recovery_body,
            include_reasoning=output_reasoning,
            retry_session=retry_session,
        )
        text_suffix = continuation_suffix(partial_text, recovered.text)
        thinking_suffix = continuation_suffix(partial_thinking, recovered.thinking)
        events: list[str] = []
        if thinking_suffix:
            events.extend(ledger.ensure_thinking_block())
            events.append(ledger.emit_thinking_delta(thinking_suffix))
        if text_suffix:
            events.extend(ledger.ensure_text_block())
            events.append(ledger.emit_text_delta(text_suffix))
        if recovered.tool_calls:
            events.extend(ledger.close_content_blocks())
            events.extend(
                self._tool_calls.process_completed_calls(recovered.tool_calls, ledger)
            )
        text_tool_uses = getattr(recovered, "text_tool_uses", ())
        if text_tool_uses:
            events.extend(
                _iter_text_tool_use_events(
                    ledger,
                    text_tool_uses,
                    tool_names=self._tool_names,
                )
            )
        if not events:
            return None
        events.extend(ledger.close_all_blocks())
        events.append(self._recovered_message_delta(ledger, usage_info, "end_turn"))
        events.append(ledger.message_stop())
        trace_event(
            stage="provider",
            event="provider.recovery.continued",
            source="provider",
            provider=self._provider._provider_name,
            request_id=self._request_id,
        )
        return events

    async def _repair_tool_args(
        self,
        *,
        body: dict[str, Any],
        ledger: AnthropicStreamLedger,
        tool_argument_alias_buffers: dict[int, str],
        retry_session: ProviderRetrySession,
    ) -> list[str] | None:
        schemas = tool_schemas_by_name(self._request)
        tool_argument_aliases = self._provider._tool_argument_aliases(body)
        events: list[str] = []
        for tool_index, state in started_tool_states(ledger):
            block = ledger.tool_block_for_tool_index(tool_index)
            emitted_prefix = block.content if block is not None else ""
            repair_prefix = emitted_prefix
            from_task_buffer = False
            from_alias_buffer = False
            if not repair_prefix and state.name == "Task" and state.task_arg_buffer:
                repair_prefix = state.task_arg_buffer
                from_task_buffer = True
            if not repair_prefix and tool_index in tool_argument_alias_buffers:
                repair_prefix = tool_argument_alias_buffers[tool_index]
                from_alias_buffer = True
            aliases = tool_argument_aliases.get(state.name, {})
            candidate_for_validation = (
                self._tool_calls._restore_aliased_tool_arguments(repair_prefix, aliases)
                if aliases
                else repair_prefix
            )
            if (
                candidate_for_validation is not None
                and parse_complete_tool_input(
                    candidate_for_validation, state.name, schemas
                )
                is not None
            ):
                if not emitted_prefix and candidate_for_validation:
                    if from_task_buffer:
                        parsed_task = ledger.blocks.buffer_task_args(tool_index, "")
                        if parsed_task is not None:
                            events.append(
                                ledger.emit_tool_delta(
                                    tool_index, json.dumps(parsed_task)
                                )
                            )
                    else:
                        if from_alias_buffer:
                            tool_argument_alias_buffers.pop(tool_index, None)
                        events.append(
                            ledger.emit_tool_delta(tool_index, candidate_for_validation)
                        )
                continue

            schema = schemas.get(state.name)
            recovery_body = make_tool_repair_body(
                body,
                tool_name=state.name,
                prefix=repair_prefix,
                input_schema=schema.input_schema if schema is not None else None,
            )
            accepted_suffix: str | None = None
            restored_full_json: str | None = None
            repair_attempt = 0
            while retry_session.can_attempt:
                repair_attempt += 1
                recovered = await self._collect_recovery_output(
                    recovery_body,
                    include_reasoning=False,
                    retry_session=retry_session,
                )
                if aliases and not emitted_prefix:
                    # Restore wire aliases before validating against the original tool schema.
                    restored_candidate = (
                        self._tool_calls._restore_aliased_tool_arguments(
                            repair_prefix + recovered.text.strip(), aliases
                        )
                    )
                    if (
                        restored_candidate is not None
                        and parse_complete_tool_input(
                            restored_candidate, state.name, schemas
                        )
                        is not None
                    ):
                        accepted_suffix = recovered.text.strip()
                        restored_full_json = restored_candidate
                        trace_event(
                            stage="provider",
                            event="provider.recovery.tool_repaired",
                            source="provider",
                            provider=self._provider._provider_name,
                            tool_name=state.name,
                            attempt=repair_attempt,
                        )
                        break
                repair = accept_tool_json_repair(
                    repair_prefix,
                    recovered.text,
                    tool_name=state.name,
                    schemas=schemas,
                )
                if repair is not None:
                    accepted_suffix = repair.suffix
                    trace_event(
                        stage="provider",
                        event="provider.recovery.tool_repaired",
                        source="provider",
                        provider=self._provider._provider_name,
                        tool_name=state.name,
                        attempt=repair_attempt,
                    )
                    break
            if accepted_suffix is None:
                return None
            if from_task_buffer:
                parsed_task = ledger.blocks.buffer_task_args(
                    tool_index, accepted_suffix
                )
                if parsed_task is not None:
                    events.append(
                        ledger.emit_tool_delta(tool_index, json.dumps(parsed_task))
                    )
                continue
            if from_alias_buffer:
                tool_argument_alias_buffers.pop(tool_index, None)
            if restored_full_json is not None and not emitted_prefix:
                to_emit = restored_full_json
            else:
                to_emit = (
                    accepted_suffix
                    if emitted_prefix
                    else repair_prefix + accepted_suffix
                )
            if to_emit:
                events.append(ledger.emit_tool_delta(tool_index, to_emit))
        if not all_emitted_tools_complete(ledger, self._request):
            return None
        return events

    async def _resolve_input_tokens(self) -> int:
        src = self._input_tokens_source
        if isinstance(src, int):
            return src
        resolved = int(await src)
        self._input_tokens = resolved
        self._input_tokens_source = resolved
        return resolved

    def _new_ledger(self) -> AnthropicStreamLedger:
        return AnthropicStreamLedger(
            self._message_id,
            self._response_model,
            self._input_tokens,
            log_raw_events=self._provider._config.log_raw_sse_events,
        )
