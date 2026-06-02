"""
Retry logic with exponential backoff for toolproxy.

Provides both synchronous and asynchronous retry wrappers that handle
transient failures (network errors, HTTP 429/500/503, tool exceptions)
gracefully.

Usage::

    from toolproxy.retry import RetryConfig, with_retry, awith_retry

    config = RetryConfig(max_attempts=3, initial_delay=1.0, backoff_factor=2.0)

    # Sync
    result = with_retry(lambda: some_api_call(), config=config)

    # Async
    result = await awith_retry(lambda: async_api_call(), config=config)

The UniversalAgent accepts a ``retry_config`` parameter which is applied
to both model calls and tool executions automatically.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple, Type


# ---------------------------------------------------------------------------
# RetryConfig
# ---------------------------------------------------------------------------

@dataclass
class RetryConfig:
    """
    Configuration for retry-with-backoff behaviour.

    Parameters
    ----------
    max_attempts:
        Total number of attempts (including the first). Must be >= 1.
    initial_delay:
        Seconds to wait before the first retry.
    backoff_factor:
        Multiplier applied to the delay after each failure.
        E.g. initial_delay=1, backoff_factor=2 → delays: 1s, 2s, 4s, ...
    max_delay:
        Cap on the per-retry delay in seconds.
    retryable_exceptions:
        Tuple of exception types that should trigger a retry.
        Defaults to ``(Exception,)`` — all exceptions are retried.
        Set to a specific set (e.g. ``(httpx.TransportError,)``) to be
        more selective.
    jitter:
        If True, adds up to 10 % random jitter to each delay to prevent
        thundering-herd effects when multiple agents retry simultaneously.
    """

    max_attempts: int = 3
    initial_delay: float = 1.0
    backoff_factor: float = 2.0
    max_delay: float = 60.0
    retryable_exceptions: Tuple[Type[BaseException], ...] = field(
        default_factory=lambda: (Exception,)
    )
    jitter: bool = True

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.initial_delay < 0:
            raise ValueError("initial_delay must be >= 0")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_delay(attempt: int, config: RetryConfig) -> float:
    """
    Return the sleep duration (seconds) before the *attempt*-th retry.

    *attempt* is 1-indexed (1 = first retry, 2 = second retry, ...).
    """
    import random

    delay = min(
        config.initial_delay * (config.backoff_factor ** (attempt - 1)),
        config.max_delay,
    )
    if config.jitter:
        delay *= 1 + random.uniform(0, 0.1)
    return delay


# ---------------------------------------------------------------------------
# Synchronous retry wrapper
# ---------------------------------------------------------------------------

def with_retry(
    fn: Callable[[], Any],
    config: Optional[RetryConfig] = None,
) -> Any:
    """
    Call *fn()* with retry-backoff logic.

    Parameters
    ----------
    fn:
        A zero-argument callable to invoke. Wrap with ``functools.partial``
        or a lambda to pass arguments.
    config:
        Retry configuration. Defaults to 3 attempts, 1-second initial delay,
        factor-2 backoff.

    Returns
    -------
    The return value of ``fn()`` on success.

    Raises
    ------
    The last exception if all attempts fail.

    Example
    -------
    ::

        result = with_retry(
            lambda: requests.get("https://api.example.com/data").json(),
            config=RetryConfig(max_attempts=4, initial_delay=0.5),
        )
    """
    cfg = config or RetryConfig()
    last_exc: Optional[BaseException] = None

    for attempt in range(1, cfg.max_attempts + 1):
        try:
            return fn()
        except cfg.retryable_exceptions as exc:
            last_exc = exc
            if attempt < cfg.max_attempts:
                delay = _compute_delay(attempt, cfg)
                time.sleep(delay)

    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Asynchronous retry wrapper
# ---------------------------------------------------------------------------

async def awith_retry(
    fn: Callable[[], Any],
    config: Optional[RetryConfig] = None,
) -> Any:
    """
    Async version of :func:`with_retry`.

    *fn* should be a zero-argument async callable (or a callable returning
    an awaitable), e.g. ``lambda: client.agenerate(messages)``.

    Example
    -------
    ::

        result = await awith_retry(
            lambda: client.agenerate(messages, tools=tools),
            config=RetryConfig(max_attempts=3),
        )
    """
    cfg = config or RetryConfig()
    last_exc: Optional[BaseException] = None

    for attempt in range(1, cfg.max_attempts + 1):
        try:
            result = fn()
            if asyncio.isfuture(result) or asyncio.iscoroutine(result):
                return await result
            return result
        except cfg.retryable_exceptions as exc:
            last_exc = exc
            if attempt < cfg.max_attempts:
                delay = _compute_delay(attempt, cfg)
                await asyncio.sleep(delay)

    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Convenience: retryable_http_exceptions
# ---------------------------------------------------------------------------

def _http_retryable_exceptions() -> Tuple[Type[BaseException], ...]:
    """
    Return a tuple of exception types considered transient HTTP errors.

    Imports httpx lazily so this module stays dependency-light.
    """
    try:
        import httpx
        return (httpx.TransportError, httpx.TimeoutException, httpx.NetworkError)
    except ImportError:
        return (OSError, ConnectionError)


#: Pre-built RetryConfig for HTTP model calls (3 attempts, 2s start, factor 2).
HTTP_RETRY_CONFIG = RetryConfig(
    max_attempts=3,
    initial_delay=2.0,
    backoff_factor=2.0,
    max_delay=30.0,
    retryable_exceptions=_http_retryable_exceptions(),
)
