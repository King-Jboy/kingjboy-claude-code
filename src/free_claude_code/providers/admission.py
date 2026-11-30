"""Provider-owned admission, concurrency, and coordinated retry lifecycle."""

import asyncio
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TypeVar

from loguru import logger

from free_claude_code.core.async_tasks import wait_owned
from free_claude_code.core.rate_limit import StrictSlidingWindowLimiter
from free_claude_code.core.trace import trace_event
from free_claude_code.providers.failure_policy import (
    ProviderFailureOverride,
    ProviderRecoveryExhausted,
    is_retryable_provider_error,
    retry_after_seconds,
    retryable_upstream_status,
)

T = TypeVar("T")

UPSTREAM_TRANSIENT_TOTAL_ATTEMPTS = 10
DEFAULT_UPSTREAM_BASE_DELAY = 2.0
DEFAULT_UPSTREAM_MAX_DELAY = 60.0
DEFAULT_UPSTREAM_JITTER = 1.0
# The longest upstream Retry-After this proxy waits out. A longer one (a daily
# quota reset, say) would park every request for that model behind a recovery
# episode for hours, so it is reported to the client as a final 429 instead.
MAX_HONORED_RETRY_AFTER_SECONDS = 120.0


def _retry_after_exceeds_ceiling(error: Exception) -> bool:
    retry_after = retry_after_seconds(error)
    return retry_after is not None and retry_after > MAX_HONORED_RETRY_AFTER_SECONDS


class ProviderRetrySession:
    """One non-multiplying upstream-attempt budget for a logical execution."""

    def __init__(
        self,
        *,
        max_attempts: int,
        request_id: str | None = None,
        model: str | None = None,
    ) -> None:
        if max_attempts <= 0:
            raise ValueError("max_attempts must be > 0")
        self._max_attempts = max_attempts
        self._request_id = request_id
        self._model = model
        self._attempts_started = 0
        self._terminal_error: Exception | None = None
        self._retry_not_before: float | None = None

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    @property
    def request_id(self) -> str | None:
        return self._request_id

    @property
    def model(self) -> str | None:
        return self._model

    @model.setter
    def model(self, value: str | None) -> None:
        self._model = value

    @property
    def attempts_started(self) -> int:
        return self._attempts_started

    @property
    def can_attempt(self) -> bool:
        return self._attempts_started < self._max_attempts

    @property
    def attempts_remaining(self) -> int:
        return self._max_attempts - self._attempts_started

    def _claim_attempt(self) -> int:
        if not self.can_attempt:
            raise RuntimeError("provider retry session is exhausted")
        self._attempts_started += 1
        return self._attempts_started

    def _fail_recovery(self, error: Exception) -> None:
        self._terminal_error = error

    def _terminal_failure(self) -> Exception | None:
        return self._terminal_error


@dataclass(frozen=True, slots=True)
class _GatePermit:
    generation: int | None
    probe: bool


@dataclass(slots=True)
class _RecoveryEpisode:
    generation: int
    leader: ProviderRetrySession | None
    ready_at: float
    last_error: Exception
    waiters: set[ProviderRetrySession] = field(default_factory=set)
    probe_active: bool = False
    terminal_until: float | None = None


class _ConcurrencyBulkhead:
    """Async concurrency limiter supporting safe non-blocking try_acquire()."""

    def __init__(self, limit: int) -> None:
        self._available = limit
        self._waiters: deque[asyncio.Future[None]] = deque()

    def try_acquire(self) -> bool:
        if self._available <= 0:
            return False
        self._available -= 1
        return True

    async def acquire(self) -> None:
        while self._available <= 0:
            fut = asyncio.get_running_loop().create_future()
            self._waiters.append(fut)
            try:
                await fut
            except BaseException:
                if fut.done() and not fut.cancelled():
                    self._wake_next()
                raise
        self._available -= 1

    def release(self) -> None:
        self._available += 1
        self._wake_next()

    def _wake_next(self) -> None:
        while self._waiters:
            fut = self._waiters.popleft()
            if not fut.done():
                fut.set_result(None)
                return


class ProviderAttempt:
    """One admitted upstream attempt and its held concurrency slot."""

    def __init__(
        self,
        controller: ProviderAdmissionController,
        session: ProviderRetrySession,
        permit: _GatePermit,
    ) -> None:
        self._controller = controller
        self._session = session
        self._permit = permit
        self._resolved = False
        self._accepted = False
        self._failure_retryable: bool | None = None
        self._closed = False

    @property
    def accepted(self) -> bool:
        """Return whether upstream acceptance has resolved this attempt."""
        return self._accepted

    @property
    def failure_retryable(self) -> bool | None:
        """Return the provider classification recorded for a failed attempt."""
        return self._failure_retryable

    async def succeeded(self) -> None:
        """Record a valid upstream response and close a recovery episode if probing."""
        if self._resolved:
            return
        await self._controller._attempt_succeeded(self._session, self._permit)
        self._resolved = True
        self._accepted = True

    async def retry_immediately(self) -> None:
        """Keep probe ownership for a bounded request-shape correction."""
        if self._resolved:
            return
        await self._controller._attempt_corrected(self._session, self._permit)
        self._resolved = True

    async def retry(
        self,
        error: Exception,
        *,
        provider_failure_override: ProviderFailureOverride | None = None,
    ) -> bool:
        """Record a retryable failure and return whether this execution may retry."""
        if self._resolved:
            return False
        effective_error = (
            provider_failure_override(error)
            if provider_failure_override is not None
            else None
        )
        if effective_error is None:
            effective_error = error
        status = retryable_upstream_status(effective_error)
        retryable = is_retryable_provider_error(
            effective_error
        ) and not _retry_after_exceeds_ceiling(effective_error)
        self._failure_retryable = retryable
        if not retryable:
            await self._controller._attempt_rejected(self._session, self._permit)
            self._resolved = True
            return False
        should_retry = await self._controller._attempt_failed(
            self._session,
            self._permit,
            error=effective_error,
            status=status,
        )
        self._resolved = True
        return should_retry

    async def retry_after_acceptance(
        self,
        error: Exception,
        *,
        provider_failure_override: ProviderFailureOverride | None = None,
    ) -> bool:
        """Schedule recovery for a stream that failed after its first chunk."""
        if not self._accepted:
            return await self.retry(
                error, provider_failure_override=provider_failure_override
            )
        effective_error = (
            provider_failure_override(error)
            if provider_failure_override is not None
            else None
        ) or error
        retryable = is_retryable_provider_error(
            effective_error
        ) and not _retry_after_exceeds_ceiling(effective_error)
        self._failure_retryable = retryable
        if not retryable:
            return False
        return self._controller._accepted_attempt_failed(
            self._session,
            error=effective_error,
            status=retryable_upstream_status(effective_error),
        )

    async def aclose(self) -> None:
        """Release attempt ownership and its concurrency slot exactly once."""
        if self._closed:
            return
        self._closed = True
        try:
            if not self._resolved:
                await asyncio.shield(
                    self._controller._attempt_abandoned(self._session, self._permit)
                )
        finally:
            self._controller._release_concurrency()


class ProviderAdmissionController:
    """Coordinate one provider's rate, concurrency, and recovery state.

    Normal attempts pass through a strict sliding window and concurrency bulkhead.
    The first shared transient failure opens one recovery episode. Exactly one
    logical execution owns its half-open probes; concurrent callers wait for that
    episode instead of starting independent retry loops.
    """

    def __init__(
        self,
        *,
        provider_name: str,
        rate_limit: int = 40,
        rate_window: float = 60.0,
        max_concurrency: int = 5,
        max_attempts: int = UPSTREAM_TRANSIENT_TOTAL_ATTEMPTS,
        base_delay: float = DEFAULT_UPSTREAM_BASE_DELAY,
        max_delay: float = DEFAULT_UPSTREAM_MAX_DELAY,
        jitter: float = DEFAULT_UPSTREAM_JITTER,
    ) -> None:
        if rate_limit <= 0:
            raise ValueError("rate_limit must be > 0")
        if rate_window <= 0:
            raise ValueError("rate_window must be > 0")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be > 0")
        if max_attempts <= 0:
            raise ValueError("max_attempts must be > 0")
        if base_delay < 0:
            raise ValueError("base_delay must be >= 0")
        if max_delay < base_delay:
            raise ValueError("max_delay must be >= base_delay")
        if jitter < 0:
            raise ValueError("jitter must be >= 0")

        self._provider_name = provider_name
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._max_delay = max_delay
        self._jitter = jitter
        self._proactive_limiter = StrictSlidingWindowLimiter(
            rate_limit, float(rate_window)
        )
        self._concurrency_bulkhead = _ConcurrencyBulkhead(max_concurrency)
        self._condition = asyncio.Condition()
        self._episodes: dict[str | None, _RecoveryEpisode] = {}
        self._next_generation = 1
        logger.info(
            "Provider admission initialized for {} ({} req / {}s, "
            "max_concurrency={}, max_attempts={})",
            provider_name,
            rate_limit,
            rate_window,
            max_concurrency,
            max_attempts,
        )

    @property
    def _episode(self) -> _RecoveryEpisode | None:
        return self._episodes.get(None)

    @_episode.setter
    def _episode(self, value: _RecoveryEpisode | None) -> None:
        if value is None:
            self._episodes.pop(None, None)
        else:
            self._episodes[None] = value

    def _episode_for(self, session: ProviderRetrySession) -> _RecoveryEpisode | None:
        return self._episodes.get(session.model)

    def _set_episode_for(
        self,
        session: ProviderRetrySession,
        episode: _RecoveryEpisode | None,
    ) -> None:
        if episode is None:
            self._episodes.pop(session.model, None)
        else:
            self._episodes[session.model] = episode

    def set_rate_limit(self, rate_limit: int) -> None:
        """Retune the proactive sliding-window capacity as pool keys change state."""
        self._proactive_limiter.set_rate_limit(max(1, rate_limit))

    def try_acquire_hedge_slot(self) -> bool:
        """Acquire a non-blocking rate and concurrency slot for a speculative hedge."""
        if not self._concurrency_bulkhead.try_acquire():
            return False
        if not self._proactive_limiter.try_acquire():
            self._concurrency_bulkhead.release()
            return False
        return True

    def release_hedge_slot(self) -> None:
        """Release the extra concurrency slot held while two hedged opens race."""
        self._concurrency_bulkhead.release()

    def release_unsent_hedge_slot(self) -> None:
        """Return a hedge slot that reserved a rate token and then found no key."""
        self._proactive_limiter.refund_latest()
        self.release_hedge_slot()

    def new_retry_session(
        self,
        *,
        request_id: str | None = None,
        model: str | None = None,
    ) -> ProviderRetrySession:
        """Return a fresh logical-execution retry budget."""
        return ProviderRetrySession(
            max_attempts=self._max_attempts,
            request_id=request_id,
            model=model,
        )

    async def open_attempt(self, session: ProviderRetrySession) -> ProviderAttempt:
        """Wait for provider admission and hold one active-operation slot."""
        if not session.can_attempt:
            raise RuntimeError("provider retry session is exhausted")
        await self._wait_for_session_backoff(session)
        while True:
            permit = await self._wait_for_gate(session)
            slot_acquired = False
            rate_stamp: float | None = None
            try:
                rate_stamp = await self._proactive_limiter.acquire_token(
                    lambda permit=permit: self._permit_is_current(session, permit)
                )
                if rate_stamp is None:
                    await self._abandon_probe_permit(session, permit)
                    continue
                await self._concurrency_bulkhead.acquire()
                slot_acquired = True
                if not self._permit_is_current(session, permit):
                    self._proactive_limiter.discard(rate_stamp)
                    rate_stamp = None
                    self._concurrency_bulkhead.release()
                    slot_acquired = False
                    await self._abandon_probe_permit(session, permit)
                    continue
                rate_stamp = None
                session._claim_attempt()
                return ProviderAttempt(self, session, permit)
            except BaseException:
                if rate_stamp is not None:
                    self._proactive_limiter.discard(rate_stamp)
                if slot_acquired:
                    self._concurrency_bulkhead.release()
                if permit.probe:
                    await wait_owned(
                        asyncio.create_task(self._abandon_probe_permit(session, permit))
                    )
                raise

    async def run_with_retry(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        provider_failure_override: ProviderFailureOverride | None = None,
        request_id: str | None = None,
    ) -> T:
        """Run one non-streaming provider operation through coordinated retries."""
        session = self.new_retry_session(request_id=request_id)
        while True:
            attempt = await self.open_attempt(session)
            try:
                result = await fn()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                should_retry = await attempt.retry(
                    error,
                    provider_failure_override=provider_failure_override,
                )
                if not should_retry:
                    raise
            else:
                await attempt.succeeded()
                return result
            finally:
                await attempt.aclose()

    async def _wait_for_gate(self, session: ProviderRetrySession) -> _GatePermit:
        try:
            return await self._wait_for_gate_loop(session)
        except asyncio.CancelledError:
            # A leader between probe resolutions owns the episode but holds no
            # permit, so no other cleanup path exists for it. Cancellation can
            # land while it waits to re-enter the condition (the waiter sleep
            # and the backoff sleep are guarded above their own awaits; the
            # lock acquisition itself is not). Left alone, a cancelled leader
            # strands the episode headless and every later caller parks on a
            # condition nothing will ever notify.
            await wait_owned(
                asyncio.create_task(self._abandon_orphaned_leadership(session))
            )
            raise

    async def _wait_for_gate_loop(self, session: ProviderRetrySession) -> _GatePermit:
        while True:
            if (terminal_error := session._terminal_failure()) is not None:
                raise ProviderRecoveryExhausted(terminal_error)
            sleep_delay: float | None = None
            claimed_generation: int | None = None
            async with self._condition:
                episode = self._episode_for(session)
                if episode is None:
                    return _GatePermit(generation=None, probe=False)

                now = time.monotonic()
                if episode.terminal_until is not None:
                    if now < episode.terminal_until:
                        raise ProviderRecoveryExhausted(episode.last_error)
                    episode = self._start_recovery_episode(
                        leader=session,
                        ready_at=now,
                        last_error=episode.last_error,
                        scope_model=session.model,
                    )

                if episode.leader is None:
                    episode.leader = session
                    episode.waiters.discard(session)
                if episode.leader is session:
                    if episode.probe_active:
                        await self._condition.wait()
                        continue
                    sleep_delay = max(0.0, episode.ready_at - now)
                    claimed_generation = episode.generation
                    if sleep_delay == 0:
                        episode.probe_active = True
                        return self._probe_permit(session, episode)
                else:
                    episode.waiters.add(session)
                    try:
                        await self._condition.wait()
                    except asyncio.CancelledError:
                        current = self._episode_for(session)
                        if (
                            current is not None
                            and current.generation == episode.generation
                        ):
                            current.waiters.discard(session)
                        raise
                    continue

            if sleep_delay is None or claimed_generation is None:
                continue
            try:
                if sleep_delay > 0:
                    logger.warning(
                        "Provider {} recovery active, waiting {:.1f}s for one probe",
                        self._provider_name,
                        sleep_delay,
                    )
                    await asyncio.sleep(sleep_delay)
                async with self._condition:
                    episode = self._episode_for(session)
                    if (
                        episode is not None
                        and episode.generation == claimed_generation
                        and episode.terminal_until is None
                        and episode.leader is session
                        and not episode.probe_active
                    ):
                        # Event-loop timers can wake marginally before their
                        # deadline on coarse clocks. Recalculate instead of
                        # admitting a recovery probe before ``ready_at``.
                        if time.monotonic() < episode.ready_at:
                            continue
                        episode.probe_active = True
                        return self._probe_permit(session, episode)
            except asyncio.CancelledError:
                await wait_owned(
                    asyncio.create_task(
                        self._abandon_waiting_leader(session, claimed_generation)
                    )
                )
                raise

    def _probe_permit(
        self,
        session: ProviderRetrySession,
        episode: _RecoveryEpisode,
    ) -> _GatePermit:
        trace_event(
            stage="provider",
            event="provider.recovery.probe",
            source="provider",
            provider=self._provider_name,
            request_id=session.request_id,
            generation=episode.generation,
            attempt=session.attempts_started + 1,
            max_attempts=session.max_attempts,
        )
        return _GatePermit(generation=episode.generation, probe=True)

    def _permit_is_current(
        self,
        session: ProviderRetrySession,
        permit: _GatePermit,
    ) -> bool:
        episode = self._episode_for(session)
        if not permit.probe:
            return episode is None
        return (
            episode is not None
            and episode.generation == permit.generation
            and episode.terminal_until is None
            and episode.leader is session
            and episode.probe_active
        )

    async def _attempt_succeeded(
        self,
        session: ProviderRetrySession,
        permit: _GatePermit,
    ) -> None:
        if not permit.probe:
            return
        async with self._condition:
            episode = self._matching_probe(session, permit)
            if episode is None:
                return
            self._set_episode_for(session, None)
            self._condition.notify_all()
        trace_event(
            stage="provider",
            event="provider.recovery.closed",
            source="provider",
            provider=self._provider_name,
            request_id=session.request_id,
            generation=permit.generation,
            attempt=session.attempts_started,
            outcome="success",
        )

    async def _attempt_corrected(
        self,
        session: ProviderRetrySession,
        permit: _GatePermit,
    ) -> None:
        if not permit.probe:
            return
        async with self._condition:
            episode = self._matching_probe(session, permit)
            if episode is None:
                return
            episode.probe_active = False
            episode.ready_at = time.monotonic()
            self._condition.notify_all()

    async def _attempt_rejected(
        self,
        session: ProviderRetrySession,
        permit: _GatePermit,
    ) -> None:
        """Close a probe episode when upstream responds with a final rejection."""
        if not permit.probe:
            return
        async with self._condition:
            episode = self._matching_probe(session, permit)
            if episode is None:
                return
            self._set_episode_for(session, None)
            self._condition.notify_all()
        trace_event(
            stage="provider",
            event="provider.recovery.closed",
            source="provider",
            provider=self._provider_name,
            request_id=session.request_id,
            generation=permit.generation,
            attempt=session.attempts_started,
            outcome="rejected",
        )

    async def _attempt_abandoned(
        self,
        session: ProviderRetrySession,
        permit: _GatePermit,
    ) -> None:
        if not permit.probe:
            return
        async with self._condition:
            episode = self._matching_probe(session, permit)
            if episode is None:
                return
            episode.leader = None
            episode.probe_active = False
            episode.ready_at = time.monotonic()
            self._condition.notify_all()

    async def _attempt_failed(
        self,
        session: ProviderRetrySession,
        permit: _GatePermit,
        *,
        error: Exception,
        status: int | None,
    ) -> bool:
        can_retry = session.can_attempt
        delay = self._retry_delay(error, session.attempts_started)
        became_leader = False
        exhausted_episode = False

        async with self._condition:
            episode = self._episode_for(session)
            matching_probe = self._matching_probe(session, permit)
            if can_retry:
                if episode is None:
                    episode = self._start_recovery_episode(
                        leader=session,
                        ready_at=time.monotonic() + delay,
                        last_error=error,
                        scope_model=session.model,
                    )
                    became_leader = True
                elif matching_probe is not None:
                    episode.last_error = error
                    episode.probe_active = False
                    episode.ready_at = time.monotonic() + delay
                    became_leader = True
                elif episode.terminal_until is not None:
                    session._fail_recovery(episode.last_error)
                else:
                    episode.waiters.add(session)
                self._condition.notify_all()
            elif episode is None or matching_probe is not None:
                terminal_delay = self._retry_delay(
                    error,
                    session.attempts_started,
                )
                if episode is None:
                    episode = self._start_recovery_episode(
                        leader=None,
                        ready_at=time.monotonic(),
                        last_error=error,
                        request_id=session.request_id,
                        scope_model=session.model,
                    )
                episode.last_error = error
                episode.leader = None
                episode.probe_active = False
                episode.terminal_until = time.monotonic() + terminal_delay
                for waiter in episode.waiters:
                    waiter._fail_recovery(error)
                episode.waiters.clear()
                exhausted_episode = True
                self._condition.notify_all()

        label = self._failure_label(status, error)
        if became_leader:
            logger.warning(
                "{}, attempt {}/{} failed; one provider recovery probe in {:.1f}s",
                label,
                session.attempts_started,
                session.max_attempts,
                delay,
            )
            trace_event(
                stage="provider",
                event="provider.retry.scheduled",
                source="provider",
                provider=self._provider_name,
                request_id=session.request_id,
                status_code=status,
                exc_type=type(error).__name__,
                attempt=session.attempts_started,
                max_attempts=session.max_attempts,
                delay_s=round(delay, 3),
                coordinated=True,
            )
        elif can_retry:
            trace_event(
                stage="provider",
                event="provider.retry.coalesced",
                source="provider",
                provider=self._provider_name,
                request_id=session.request_id,
                status_code=status,
                exc_type=type(error).__name__,
                attempt=session.attempts_started,
                max_attempts=session.max_attempts,
            )
        else:
            logger.warning(
                "{} retry exhausted (attempts={})",
                label,
                session.attempts_started,
            )
            trace_event(
                stage="provider",
                event="provider.retry.exhausted",
                source="provider",
                provider=self._provider_name,
                request_id=session.request_id,
                status_code=status,
                exc_type=type(error).__name__,
                attempts=session.attempts_started,
                episode_exhausted=exhausted_episode,
            )
        return can_retry

    def _accepted_attempt_failed(
        self,
        session: ProviderRetrySession,
        *,
        error: Exception,
        status: int | None,
    ) -> bool:
        """Back off one accepted stream without pausing the rest of the provider.

        The upstream already answered this request, so a later drop says
        nothing about the provider's health and must not open an episode.
        """
        label = self._failure_label(status, error)
        if not session.can_attempt:
            logger.warning(
                "{} retry exhausted (attempts={})",
                label,
                session.attempts_started,
            )
            trace_event(
                stage="provider",
                event="provider.retry.exhausted",
                source="provider",
                provider=self._provider_name,
                request_id=session.request_id,
                status_code=status,
                exc_type=type(error).__name__,
                attempts=session.attempts_started,
                episode_exhausted=False,
            )
            return False
        delay = self._retry_delay(error, session.attempts_started)
        session._retry_not_before = time.monotonic() + delay
        logger.warning(
            "{} after upstream acceptance, attempt {}/{} failed; "
            "this request retries in {:.1f}s",
            label,
            session.attempts_started,
            session.max_attempts,
            delay,
        )
        trace_event(
            stage="provider",
            event="provider.retry.scheduled",
            source="provider",
            provider=self._provider_name,
            request_id=session.request_id,
            status_code=status,
            exc_type=type(error).__name__,
            attempt=session.attempts_started,
            max_attempts=session.max_attempts,
            delay_s=round(delay, 3),
            coordinated=False,
        )
        return True

    async def _wait_for_session_backoff(self, session: ProviderRetrySession) -> None:
        # Event-loop timers can wake marginally early on coarse clocks, so
        # re-check the deadline rather than trusting one sleep.
        while (not_before := session._retry_not_before) is not None:
            remaining = not_before - time.monotonic()
            if remaining <= 0:
                session._retry_not_before = None
                return
            await asyncio.sleep(remaining)

    def _start_recovery_episode(
        self,
        *,
        leader: ProviderRetrySession | None,
        ready_at: float,
        last_error: Exception,
        request_id: str | None = None,
        scope_model: str | None = None,
    ) -> _RecoveryEpisode:
        episode = _RecoveryEpisode(
            generation=self._next_generation,
            leader=leader,
            ready_at=ready_at,
            last_error=last_error,
        )
        self._next_generation += 1
        model_key = leader.model if leader is not None else scope_model
        now = time.monotonic()
        expired_keys = [
            key
            for key, existing in self._episodes.items()
            if key != model_key
            and existing.terminal_until is not None
            and now >= existing.terminal_until
        ]
        for key in expired_keys:
            self._episodes.pop(key, None)
        self._episodes[model_key] = episode
        trace_event(
            stage="provider",
            event="provider.recovery.opened",
            source="provider",
            provider=self._provider_name,
            request_id=(leader.request_id if leader is not None else request_id),
            generation=episode.generation,
        )
        return episode

    def _matching_probe(
        self,
        session: ProviderRetrySession,
        permit: _GatePermit,
    ) -> _RecoveryEpisode | None:
        episode = self._episode_for(session)
        if (
            not permit.probe
            or episode is None
            or episode.generation != permit.generation
            or episode.leader is not session
            or not episode.probe_active
        ):
            return None
        return episode

    async def _abandon_probe_permit(
        self,
        session: ProviderRetrySession,
        permit: _GatePermit,
    ) -> None:
        if not permit.probe:
            return
        async with self._condition:
            episode = self._matching_probe(session, permit)
            if episode is None:
                return
            episode.leader = None
            episode.probe_active = False
            episode.ready_at = time.monotonic()
            self._condition.notify_all()

    async def _abandon_waiting_leader(
        self,
        session: ProviderRetrySession,
        generation: int,
    ) -> None:
        async with self._condition:
            episode = self._episode_for(session)
            if (
                episode is None
                or episode.generation != generation
                or episode.leader is not session
                or episode.probe_active
            ):
                return
            episode.leader = None
            self._condition.notify_all()

    async def _abandon_orphaned_leadership(self, session: ProviderRetrySession) -> None:
        """Release episode leadership a cancelled leader still holds.

        Unlike ``_abandon_waiting_leader`` this is generation-agnostic - the
        caller was cancelled before it could claim or identify a generation -
        and clears ``probe_active`` too: a leader waiting inside the gate never
        holds a live permit, so an active flag beside a departing leader
        belongs to nobody and would block the next leader forever.
        """
        async with self._condition:
            episode = self._episode_for(session)
            if episode is None or episode.leader is not session:
                return
            episode.leader = None
            episode.probe_active = False
            episode.ready_at = time.monotonic()
            self._condition.notify_all()

    def _release_concurrency(self) -> None:
        self._concurrency_bulkhead.release()

    def _retry_delay(self, error: Exception, attempt: int) -> float:
        exponent = max(0, attempt - 1)
        backoff = min(self._base_delay * (2**exponent), self._max_delay)
        backoff += random.uniform(0, self._jitter)
        retry_after = min(
            retry_after_seconds(error) or 0.0, MAX_HONORED_RETRY_AFTER_SECONDS
        )
        return max(backoff, retry_after)

    @staticmethod
    def _failure_label(status: int | None, error: Exception) -> str:
        if status == 429:
            return "Rate limited (429)"
        if status is not None:
            return f"Upstream server error ({status})"
        return f"Provider transient error ({type(error).__name__})"
