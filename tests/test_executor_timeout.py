"""
Tests for tool timeout and max_concurrency — v0.5.
"""
from __future__ import annotations

import asyncio
import time
import pytest

from toolproxy import UniversalAgent, tool
from toolproxy.exceptions import ToolTimeoutError
from toolproxy.executor import Executor
from toolproxy.llm_client import MockClient, ModelResponse
from toolproxy.schemas import ToolCall
from toolproxy.tools import ToolRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_registry_with_slow_tool(sleep_secs: float = 1.0):
    registry = ToolRegistry()
    call_log = []

    @tool
    def slow_tool(duration: str) -> str:
        """A slow tool."""
        s = float(duration)
        call_log.append("start")
        time.sleep(s)
        call_log.append("end")
        return "done"

    registry.register(slow_tool)
    return registry, slow_tool, call_log


def _make_fast_tool():
    @tool
    def fast_tool(x: str) -> str:
        """Fast tool."""
        return f"fast:{x}"
    return fast_tool


# ---------------------------------------------------------------------------
# Sync timeout tests
# ---------------------------------------------------------------------------

class TestToolTimeoutSync:
    def test_fast_tool_completes_within_timeout(self):
        registry = ToolRegistry()
        registry.register(_make_fast_tool())
        executor = Executor(registry=registry, tool_timeout=5.0)
        tc = ToolCall(tool_name="fast_tool", arguments={"x": "hello"})
        result = executor.execute(tc)
        assert result.success
        assert "fast:hello" in result.output

    def test_slow_tool_raises_timeout_error(self):
        registry, _, _ = _make_registry_with_slow_tool()
        executor = Executor(registry=registry, tool_timeout=0.05)  # 50ms timeout
        tc = ToolCall(tool_name="slow_tool", arguments={"duration": "5.0"})
        with pytest.raises(ToolTimeoutError) as exc_info:
            executor.execute(tc)
        assert "slow_tool" in str(exc_info.value)
        assert exc_info.value.timeout == 0.05

    def test_no_timeout_slow_tool_completes(self):
        registry, _, call_log = _make_registry_with_slow_tool(0.05)
        executor = Executor(registry=registry, tool_timeout=None)
        tc = ToolCall(tool_name="slow_tool", arguments={"duration": "0.05"})
        result = executor.execute(tc)
        assert result.success
        assert "end" in call_log

    def test_tool_timeout_error_attributes(self):
        exc = ToolTimeoutError("my_tool", 2.5)
        assert exc.tool_name == "my_tool"
        assert exc.timeout == 2.5
        assert "my_tool" in str(exc)
        assert "2.5" in str(exc)


# ---------------------------------------------------------------------------
# Async timeout tests
# ---------------------------------------------------------------------------

class TestToolTimeoutAsync:
    @pytest.mark.asyncio
    async def test_fast_async_tool_completes(self):
        registry = ToolRegistry()
        registry.register(_make_fast_tool())
        executor = Executor(registry=registry, tool_timeout=5.0)
        tc = ToolCall(tool_name="fast_tool", arguments={"x": "async"})
        result = await executor.aexecute(tc)
        assert result.success
        assert "fast:async" in result.output

    @pytest.mark.asyncio
    async def test_slow_async_tool_times_out(self):
        registry, _, _ = _make_registry_with_slow_tool()
        executor = Executor(registry=registry, tool_timeout=0.05)
        tc = ToolCall(tool_name="slow_tool", arguments={"duration": "5.0"})
        with pytest.raises(ToolTimeoutError):
            await executor.aexecute(tc)

    @pytest.mark.asyncio
    async def test_async_native_coroutine_tool_timeout(self):
        registry = ToolRegistry()
        call_log = []

        @tool
        async def slow_async(delay: str) -> str:
            """Slow async tool."""
            call_log.append("started")
            await asyncio.sleep(float(delay))
            return "done"

        registry.register(slow_async)
        executor = Executor(registry=registry, tool_timeout=0.05)
        tc = ToolCall(tool_name="slow_async", arguments={"delay": "5.0"})
        with pytest.raises(ToolTimeoutError):
            await executor.aexecute(tc)


# ---------------------------------------------------------------------------
# Max concurrency tests
# ---------------------------------------------------------------------------

class TestMaxConcurrency:
    @pytest.mark.asyncio
    async def test_max_concurrency_limits_parallel_execution(self):
        """Verify that max_concurrency=1 serializes tool calls."""
        registry = ToolRegistry()
        active = []
        max_active = [0]

        @tool
        async def concurrent_tool(id: str) -> str:
            """Concurrent tool."""
            active.append(id)
            max_active[0] = max(max_active[0], len(active))
            await asyncio.sleep(0.02)
            active.remove(id)
            return f"done:{id}"

        registry.register(concurrent_tool)
        executor = Executor(registry=registry, max_concurrency=1)

        tool_calls = [
            ToolCall(tool_name="concurrent_tool", arguments={"id": str(i)})
            for i in range(5)
        ]
        results = await executor.aexecute_many(tool_calls)
        assert all(r.success for r in results)
        # With max_concurrency=1, never more than 1 active at a time
        assert max_active[0] <= 1

    @pytest.mark.asyncio
    async def test_no_concurrency_limit_allows_parallel(self):
        """With no limit, all calls can run at once."""
        registry = ToolRegistry()
        active = []
        max_active = [0]

        @tool
        async def parallel_tool(id: str) -> str:
            """Parallel tool."""
            active.append(id)
            max_active[0] = max(max_active[0], len(active))
            await asyncio.sleep(0.05)
            active.remove(id)
            return f"done:{id}"

        registry.register(parallel_tool)
        executor = Executor(registry=registry, max_concurrency=None)

        tool_calls = [
            ToolCall(tool_name="parallel_tool", arguments={"id": str(i)})
            for i in range(5)
        ]
        results = await executor.aexecute_many(tool_calls)
        assert all(r.success for r in results)
        # Without limit, all 5 should have started at once
        assert max_active[0] == 5

    @pytest.mark.asyncio
    async def test_max_concurrency_2_allows_pairs(self):
        """max_concurrency=2 allows at most 2 concurrent calls."""
        registry = ToolRegistry()
        active = []
        max_active = [0]

        @tool
        async def pair_tool(id: str) -> str:
            """Pair tool."""
            active.append(id)
            max_active[0] = max(max_active[0], len(active))
            await asyncio.sleep(0.03)
            active.remove(id)
            return f"done:{id}"

        registry.register(pair_tool)
        executor = Executor(registry=registry, max_concurrency=2)

        tool_calls = [
            ToolCall(tool_name="pair_tool", arguments={"id": str(i)})
            for i in range(6)
        ]
        results = await executor.aexecute_many(tool_calls)
        assert all(r.success for r in results)
        assert max_active[0] <= 2


# ---------------------------------------------------------------------------
# Agent-level timeout integration
# ---------------------------------------------------------------------------

class TestAgentTimeout:
    def test_agent_accepts_tool_timeout_param(self):
        """UniversalAgent constructor accepts tool_timeout without error."""
        import json

        @tool
        def instant(x: str) -> str:
            """Instant."""
            return x

        final_resp = ModelResponse(
            raw_text=json.dumps({"type": "final", "content": "done"})
        )
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=[final_resp]),
            tools=[instant],
            tool_timeout=30.0,
        )
        assert agent._executor._tool_timeout == 30.0

    def test_agent_accepts_max_concurrency_param(self):
        """UniversalAgent constructor accepts max_concurrency without error."""
        import json

        final_resp = ModelResponse(
            raw_text=json.dumps({"type": "final", "content": "done"})
        )
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=[final_resp]),
            max_concurrency=3,
        )
        assert agent._executor._max_concurrency == 3
