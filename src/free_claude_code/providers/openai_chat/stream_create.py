"""Open Chat Completions streams without the OpenAI SDK's body or chunk overhead."""

import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx2
import orjson
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    AsyncStream,
)
from openai.resources.chat.completions import AsyncCompletions
from openai.types.chat import ChatCompletion, ChatCompletionChunk

# AsyncCompletions.create() deep-walks the body against its TypedDicts and then
# encodes it with the stdlib json module: ~40 ms for a 1 MiB Claude Code
# history on a small VM, paid before the request leaves. FCC bodies are
# already plain JSON, so the walk changes nothing and orjson encodes the same
# bytes in well under a millisecond.
#
# Similarly, the default AsyncStream instantiates a full Pydantic
# ChatCompletionChunk tree on every SSE token. FastOrjsonChatStream parses the
# same SSE byte stream with orjson into lightweight slotted objects while
# keeping AsyncOpenAI's auth headers, HTTP/2 pooling, and error handling intact.
_SDK_CREATE = AsyncCompletions.create
# create() keywords that are request options rather than body fields.
_REQUEST_OPTION_KEYS = frozenset({"extra_headers", "extra_query", "timeout"})
_BUF_COMPACT_THRESHOLD = 65_536


class _FastToolCallFunction:
    __slots__ = ("arguments", "name")

    def __init__(self, name: Any, arguments: Any) -> None:
        self.name = name
        self.arguments = arguments


class _FastToolCall:
    __slots__ = ("extra_content", "function", "id", "index", "model_extra", "type")

    def __init__(self, raw: dict[str, Any]) -> None:
        self.index = raw.get("index")
        self.id = raw.get("id")
        self.type = raw.get("type")
        fn = raw.get("function")
        self.function = (
            _FastToolCallFunction(fn.get("name"), fn.get("arguments"))
            if isinstance(fn, dict)
            else None
        )
        self.extra_content = raw.get("extra_content")
        self.model_extra = raw

    def __getattr__(self, name: str) -> Any:
        return self.model_extra.get(name)


class _FastDelta:
    __slots__ = (
        "content",
        "extra_content",
        "model_extra",
        "reasoning",
        "reasoning_content",
        "reasoning_details",
        "role",
        "tool_calls",
    )

    def __init__(self, raw: dict[str, Any]) -> None:
        self.content = raw.get("content")
        self.role = raw.get("role")
        self.reasoning_content = raw.get("reasoning_content")
        self.reasoning = raw.get("reasoning")
        self.reasoning_details = raw.get("reasoning_details")
        self.extra_content = raw.get("extra_content")
        raw_tcs = raw.get("tool_calls")
        if isinstance(raw_tcs, list) and raw_tcs:
            self.tool_calls: list[_FastToolCall] | None = [
                _FastToolCall(tc) for tc in raw_tcs if isinstance(tc, dict)
            ] or None
        else:
            self.tool_calls = None
        self.model_extra = raw

    def __getattr__(self, name: str) -> Any:
        return self.model_extra.get(name)


class _FastChoice:
    __slots__ = ("delta", "finish_reason", "index", "model_extra")

    def __init__(self, raw: dict[str, Any]) -> None:
        self.index = raw.get("index", 0)
        self.finish_reason = raw.get("finish_reason")
        raw_delta = raw.get("delta")
        self.delta = _FastDelta(raw_delta) if isinstance(raw_delta, dict) else None
        self.model_extra = raw

    def __getattr__(self, name: str) -> Any:
        return self.model_extra.get(name)


class _FastUsageDetails:
    __slots__ = (
        "cache_write_tokens",
        "cached_tokens",
        "model_extra",
        "reasoning_tokens",
    )

    def __init__(self, raw: dict[str, Any]) -> None:
        self.cached_tokens = raw.get("cached_tokens")
        self.cache_write_tokens = raw.get("cache_write_tokens")
        self.reasoning_tokens = raw.get("reasoning_tokens")
        self.model_extra = raw

    def __getattr__(self, name: str) -> Any:
        return self.model_extra.get(name)


class _FastUsage:
    __slots__ = (
        "completion_tokens",
        "completion_tokens_details",
        "model_extra",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "prompt_tokens",
        "prompt_tokens_details",
        "total_tokens",
    )

    def __init__(self, raw: dict[str, Any]) -> None:
        self.prompt_tokens = raw.get("prompt_tokens")
        self.completion_tokens = raw.get("completion_tokens")
        self.total_tokens = raw.get("total_tokens")
        prompt_details = raw.get("prompt_tokens_details")
        self.prompt_tokens_details = (
            _FastUsageDetails(prompt_details)
            if isinstance(prompt_details, dict)
            else prompt_details
        )
        completion_details = raw.get("completion_tokens_details")
        self.completion_tokens_details = (
            _FastUsageDetails(completion_details)
            if isinstance(completion_details, dict)
            else completion_details
        )
        self.prompt_cache_hit_tokens = raw.get("prompt_cache_hit_tokens")
        self.prompt_cache_miss_tokens = raw.get("prompt_cache_miss_tokens")
        self.model_extra = raw

    def __getattr__(self, name: str) -> Any:
        return self.model_extra.get(name)


class _FastChunk:
    __slots__ = ("choices", "id", "model", "model_extra", "usage")

    def __init__(self, raw: dict[str, Any]) -> None:
        self.id = raw.get("id")
        self.model = raw.get("model")
        raw_choices = raw.get("choices")
        if isinstance(raw_choices, list) and raw_choices:
            self.choices: list[_FastChoice] = [
                _FastChoice(choice)
                for choice in raw_choices
                if isinstance(choice, dict)
            ]
        else:
            self.choices = []
        raw_usage = raw.get("usage")
        self.usage = _FastUsage(raw_usage) if isinstance(raw_usage, dict) else None
        self.model_extra = raw

    def __getattr__(self, name: str) -> Any:
        return self.model_extra.get(name)


def _decode_sse_json(raw: bytes | memoryview) -> Any:
    try:
        return orjson.loads(raw)
    except orjson.JSONDecodeError:
        raw_bytes = raw if isinstance(raw, bytes) else bytes(raw)
        return json.loads(raw_bytes.decode("utf-8", errors="replace"))


class FastOrjsonChatStream[ResponseT](AsyncStream[ResponseT]):
    """Zero-Pydantic orjson SSE stream plugged into AsyncOpenAI.post()."""

    _raw_chunks: bool = False

    def __init__(
        self,
        *,
        cast_to: type[ResponseT],
        response: Any,
        client: Any,
        options: Any = None,
    ) -> None:
        self._buf = bytearray()
        self._pos = 0
        self._event_name = ""
        self._data_lines: list[bytes] = []
        self._done = False
        super().__init__(
            cast_to=cast_to,
            response=response,
            client=client,
            options=options,
        )

    async def aclose(self) -> None:
        await self.close()

    def pop_ready_nowait(self) -> tuple[bool, Any]:
        """Synchronously parse and pop one already-buffered SSE chunk if available."""
        if self._done or self._pos >= len(self._buf):
            return False, None
        return self._consume_buffered_event()

    def _dispatch_event(
        self, event_name: str, data_lines: list[bytes]
    ) -> tuple[bool, Any]:
        raw = data_lines[0] if len(data_lines) == 1 else b"\n".join(data_lines)
        stripped = raw.strip()
        if not stripped:
            return False, None
        if stripped == b"[DONE]":
            self._done = True
            return False, None
        try:
            payload = _decode_sse_json(stripped)
        except ValueError:
            if event_name == "error":
                text = stripped.decode("utf-8", errors="replace")
                raise APIError(
                    message=text or "An error occurred during streaming",
                    request=self.response.request,
                    body=text,
                ) from None
            raise
        if event_name == "error" or (
            isinstance(payload, dict)
            and payload.get("error") is not None
            and not payload.get("choices")
        ):
            err = payload.get("error") if isinstance(payload, dict) else payload
            if isinstance(err, dict):
                message = err.get("message") or str(err)
            else:
                message = str(err) if err else "An error occurred during streaming"
            raise APIError(
                message=str(message),
                request=self.response.request,
                body=payload,
            )
        if isinstance(payload, dict):
            return True, payload if self._raw_chunks else _FastChunk(payload)
        return False, None

    def _consume_line(self, line: bytes) -> tuple[bool, Any]:
        if not line:
            if not self._data_lines:
                self._event_name = ""
                return False, None
            event_name = self._event_name
            data_lines = self._data_lines
            self._event_name = ""
            self._data_lines = []
            return self._dispatch_event(event_name, data_lines)
        if line.startswith(b":"):
            return False, None
        if line.startswith(b"data:"):
            val = line[5:]
            if val.startswith(b" "):
                val = val[1:]
            self._data_lines.append(val)
            return False, None
        if line.startswith(b"event:"):
            self._event_name = line[6:].strip().decode("utf-8", errors="replace")
        return False, None

    def _compact_buffer(self) -> None:
        buf = self._buf
        if self._pos >= len(buf):
            buf.clear()
            self._pos = 0
        elif self._pos >= _BUF_COMPACT_THRESHOLD:
            del buf[: self._pos]
            self._pos = 0

    def _dispatch_fast_payload(self, payload: Any) -> tuple[bool, Any]:
        if (
            isinstance(payload, dict)
            and payload.get("error") is not None
            and not payload.get("choices")
        ):
            err = payload.get("error")
            if isinstance(err, dict):
                message = err.get("message") or str(err)
            else:
                message = str(err) if err else "An error occurred during streaming"
            raise APIError(
                message=str(message),
                request=self.response.request,
                body=payload,
            )
        if isinstance(payload, dict):
            return True, payload if self._raw_chunks else _FastChunk(payload)
        return False, None

    def _consume_buffered_event(self) -> tuple[bool, Any]:
        buf = self._buf
        while not self._done:
            pos = self._pos
            buf_len = len(buf)
            if (
                not self._data_lines
                and not self._event_name
                and pos + 5 <= buf_len
                and buf[pos] == 100
                and buf[pos : pos + 5] == b"data:"
            ):
                nl = buf.find(b"\n", pos + 5)
                if nl == -1:
                    break
                next_pos = nl + 1
                frame_end = -1
                if next_pos < buf_len and buf[next_pos] == 10:
                    frame_end = next_pos + 1
                elif (
                    next_pos + 1 < buf_len
                    and buf[next_pos] == 13
                    and buf[next_pos + 1] == 10
                ):
                    frame_end = next_pos + 2
                if frame_end != -1:
                    end = nl - 1 if nl > pos + 5 and buf[nl - 1] == 13 else nl
                    start = pos + 5
                    while start < end and buf[start] in (32, 9):
                        start += 1
                    while end > start and buf[end - 1] in (32, 9):
                        end -= 1
                    self._pos = frame_end
                    if start == end:
                        self._compact_buffer()
                        continue
                    if end - start == 6 and buf[start:end] == b"[DONE]":
                        self._done = True
                        self._compact_buffer()
                        return False, None
                    with memoryview(buf) as view, view[start:end] as payload_view:
                        payload = _decode_sse_json(payload_view)
                    self._compact_buffer()
                    has_event, chunk = self._dispatch_fast_payload(payload)
                    if has_event:
                        return True, chunk
                    continue

            nl = buf.find(b"\n", pos)
            if nl == -1:
                break
            end = nl - 1 if nl > pos and buf[nl - 1] == 13 else nl
            line = bytes(buf[pos:end])
            self._pos = nl + 1
            self._compact_buffer()
            has_event, chunk = self._consume_line(line)
            if has_event:
                return True, chunk
        return False, None

    def _flush_eof(self) -> Any | None:
        if self._pos < len(self._buf):
            trailing = bytes(self._buf[self._pos :]).rstrip(b"\r")
            self._buf.clear()
            self._pos = 0
            if trailing:
                self._consume_line(trailing)
        if self._data_lines:
            event_name = self._event_name
            data_lines = self._data_lines
            self._event_name = ""
            self._data_lines = []
            has_event, chunk = self._dispatch_event(event_name, data_lines)
            if has_event:
                return chunk
        return None

    async def __stream__(self) -> AsyncIterator[Any]:
        try:
            async for raw in self.response.aiter_bytes():
                if self._done:
                    break
                if raw:
                    self._buf.extend(raw)
                while not self._done and self._pos < len(self._buf):
                    has_event, chunk = self._consume_buffered_event()
                    if not has_event:
                        break
                    yield chunk
                if self._done:
                    break
            if not self._done:
                final_chunk = self._flush_eof()
                if final_chunk is not None:
                    yield final_chunk
        except httpx2.TimeoutException as err:
            raise APITimeoutError(request=self.response.request) from err
        except httpx2.RequestError as err:
            raise APIConnectionError(request=self.response.request) from err
        finally:
            self._done = True
            self._buf.clear()
            self._pos = 0
            self._data_lines.clear()
            await self.response.aclose()


_FAST_CHAT_STREAM_CLS = FastOrjsonChatStream[ChatCompletionChunk]


async def create_chat_stream(
    client: Any,
    body: Mapping[str, Any],
    *,
    raw_chunks: bool = False,
) -> Any:
    """Open one streaming chat completion with the same wire request as create()."""
    content = _encoded_body(client, body)
    if content is None:
        return await client.chat.completions.create(**body, stream=True)
    stream = await client.post(
        "/chat/completions",
        cast_to=ChatCompletion,
        content=content,
        options={"security": {"bearer_auth": True}},
        stream=True,
        stream_cls=_FAST_CHAT_STREAM_CLS,
    )
    if raw_chunks and isinstance(stream, FastOrjsonChatStream):
        stream._raw_chunks = True
    return stream


def _encoded_body(client: Any, body: Mapping[str, Any]) -> bytes | None:
    """Return the request bytes, or None when create() must build them itself."""
    if not isinstance(client, AsyncOpenAI):
        return None
    completions = client.chat.completions
    # A wrapped or instrumented create() must still see every request.
    if "create" in vars(completions) or type(completions).create is not _SDK_CREATE:
        return None
    if not _REQUEST_OPTION_KEYS.isdisjoint(body):
        return None
    payload = {key: value for key, value in body.items() if key != "extra_body"}
    payload["stream"] = True
    extra_body = body.get("extra_body")
    if extra_body is not None:
        if not isinstance(extra_body, Mapping):
            return None
        # create() merges extra_body over the body, so its keys win.
        payload.update(extra_body)
    # A usage request on the body must survive an extra_body stream_options
    # object that would otherwise replace it.
    source_options = body.get("stream_options")
    if isinstance(source_options, dict) and source_options.get("include_usage") is True:
        merged_options = payload.get("stream_options")
        if (
            isinstance(merged_options, dict)
            and merged_options.get("include_usage") is not True
        ):
            merged_options = dict(merged_options)
            merged_options["include_usage"] = True
            payload["stream_options"] = merged_options
    try:
        return orjson.dumps(payload)
    except TypeError:
        return None
