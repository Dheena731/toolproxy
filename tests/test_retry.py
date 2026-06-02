"""
Tests for v0.4 RetryConfig — with_retry and awith_retry.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from toolproxy.retry import RetryConfig, _compute_delay, awith_retry, with_retry


# ---------------------------------------------------------------------------
# RetryConfig validation
# ---------------------------------------------------------------------------

class TestRetryConfig:
    def test_default_values(self):
        cfg = RetryConfig()
        assert cfg.max_attempts == 3
        assert cfg.initial_delay == 1.0
        assert cfg.backoff_factor == 2.0
        assert cfg.max_delay == 60.0
        assert cfg.jitter is True

    def test_invalid_max_attempts_raises(self):
        with pytest.raises(ValueError, match="max_attempts"):
            RetryConfig(max_attempts=0)

    def test_invalid_initial_delay_raises(self):
        with pytest.raises(ValueError, match="initial_delay"):
            RetryConfig(initial_delay=-1.0)

    def test_custom_values(self):
        cfg = RetryConfig(max_attempts=5, initial_delay=0.5, backoff_factor=3.0)
        assert cfg.max_attempts == 5
        assert cfg.initial_delay == 0.5
        assert cfg.backoff_factor == 3.0


# ---------------------------------------------------------------------------
# _compute_delay
# ---------------------------------------------------------------------------

class TestComputeDelay:
    def test_first_retry_uses_initial_delay(self):
        cfg = RetryConfig(initial_delay=1.0, backoff_factor=2.0, max_delay=100.0, jitter=False)
        delay = _compute_delay(1, cfg)
        assert delay == pytest.approx(1.0)

    def test_second_retry_doubles_delay(self):
        cfg = RetryConfig(initial_delay=1.0, backoff_factor=2.0, max_delay=100.0, jitter=False)
        delay = _compute_delay(2, cfg)
        assert delay == pytest.approx(2.0)

    def test_delay_capped_at_max(self):
        cfg = RetryConfig(initial_delay=1.0, backoff_factor=100.0, max_delay=5.0, jitter=False)
        delay = _compute_delay(3, cfg)
        assert delay <= 5.0

    def test_jitter_adds_variance(self):
        """With jitter enabled, delays should vary (run multiple times)."""
        cfg = RetryConfig(initial_delay=1.0, backoff_factor=1.0, max_delay=100.0, jitter=True)
        delays = {_compute_delay(1, cfg) for _ in range(20)}
        assert len(delays) > 1  # should have some variation


# ---------------------------------------------------------------------------
# with_retry (synchronous)
# ---------------------------------------------------------------------------

class TestWithRetry:
    def test_succeeds_on_first_attempt(self):
        fn = MagicMock(return_value="ok")
        result = with_retry(fn, config=RetryConfig(max_attempts=3, initial_delay=0))
        assert result == "ok"
        assert fn.call_count == 1

    def test_retries_on_failure_then_succeeds(self):
        """Fails twice, succeeds on third attempt."""
        call_count = 0

        def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("transient")
            return "success"

        result = with_retry(flaky, config=RetryConfig(max_attempts=3, initial_delay=0))
        assert result == "success"
        assert call_count == 3

    def test_raises_after_all_attempts_exhausted(self):
        fn = MagicMock(side_effect=RuntimeError("always fails"))
        with pytest.raises(RuntimeError, match="always fails"):
            with_retry(fn, config=RetryConfig(max_attempts=2, initial_delay=0))
        assert fn.call_count == 2

    def test_non_retryable_exception_propagates_immediately(self):
        """Only retries exceptions in retryable_exceptions tuple."""
        cfg = RetryConfig(
            max_attempts=5,
            initial_delay=0,
            retryable_exceptions=(ValueError,),
        )
        fn = MagicMock(side_effect=TypeError("not retryable"))
        with pytest.raises(TypeError):
            with_retry(fn, config=cfg)
        assert fn.call_count == 1

    def test_sleep_is_called_between_retries(self):
        fn = MagicMock(side_effect=[ValueError(), "ok"])
        cfg = RetryConfig(max_attempts=2, initial_delay=1.0, jitter=False)
        with patch("time.sleep") as mock_sleep:
            with_retry(fn, config=cfg)
        mock_sleep.assert_called_once()
        # delay should be approximately 1.0 s
        assert mock_sleep.call_args[0][0] == pytest.approx(1.0, abs=0.01)

    def test_default_config_used_when_none(self):
        """with_retry uses RetryConfig() defaults when no config provided."""
        fn = MagicMock(return_value=42)
        result = with_retry(fn)
        assert result == 42

    def test_returns_none_from_fn(self):
        fn = MagicMock(return_value=None)
        result = with_retry(fn, config=RetryConfig(max_attempts=1, initial_delay=0))
        assert result is None


# ---------------------------------------------------------------------------
# awith_retry (asynchronous)
# ---------------------------------------------------------------------------

class TestAwithRetry:
    @pytest.mark.asyncio
    async def test_succeeds_on_first_attempt(self):
        async def fn():
            return "async_ok"

        result = await awith_retry(fn, config=RetryConfig(max_attempts=3, initial_delay=0))
        assert result == "async_ok"

    @pytest.mark.asyncio
    async def test_retries_async_on_failure(self):
        call_count = 0

        async def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("transient")
            return "recovered"

        result = await awith_retry(
            flaky,
            config=RetryConfig(max_attempts=3, initial_delay=0, retryable_exceptions=(ConnectionError,)),
        )
        assert result == "recovered"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_raises_after_all_async_attempts(self):
        async def always_fail():
            raise RuntimeError("always")

        with pytest.raises(RuntimeError, match="always"):
            await awith_retry(
                always_fail,
                config=RetryConfig(max_attempts=2, initial_delay=0),
            )

    @pytest.mark.asyncio
    async def test_async_sleep_called_between_retries(self):
        call_count = 0

        async def flaky():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("first fail")
            return "ok"

        with patch("asyncio.sleep") as mock_sleep:
            mock_sleep.return_value = None
            await awith_retry(flaky, config=RetryConfig(max_attempts=2, initial_delay=0.01, jitter=False))
        mock_sleep.assert_called_once()

    @pytest.mark.asyncio
    async def test_sync_fn_also_works(self):
        """awith_retry should handle both sync and async callables."""
        def sync_fn():
            return "sync_result"

        result = await awith_retry(sync_fn, config=RetryConfig(max_attempts=1, initial_delay=0))
        assert result == "sync_result"


# ---------------------------------------------------------------------------
# HTTP_RETRY_CONFIG
# ---------------------------------------------------------------------------

class TestHttpRetryConfig:
    def test_http_retry_config_is_valid(self):
        from toolproxy.retry import HTTP_RETRY_CONFIG
        assert isinstance(HTTP_RETRY_CONFIG, RetryConfig)
        assert HTTP_RETRY_CONFIG.max_attempts >= 2
        assert HTTP_RETRY_CONFIG.initial_delay > 0
