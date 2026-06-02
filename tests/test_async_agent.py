"""
Tests for Phase 1 async + streaming features (v0.2.0):
  - agent.arun() — async agent execution
  - agent.stream() — streaming async generator
  - Parallel tool calls via executor.aexecute_many
  - Async tool support (async def tools)
  - Dynamic capability probe (probe_tool_support)
"""
from __future__ import annotations

import asyncio
import time
from typing import List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from toolproxy import (
    UniversalAgent,
    MockClient,
    ModelResponse,
    StreamChunk,
    ToolCall,
    ToolResult,
    probe_tool_support,
    tool,
)
from toolproxy.executor import Executor
from toolproxy.schemas import Message
from toolproxy.tools import ToolRegistry


# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


@tool
async def async_greet(name: str) -> str:
    """Asynchronously greet a person."""
    await asyncio.sleep(0)  # simulate async I/O
    return f"Hello, {name}!"


# ---------------------------------------------------------------------------
# agent.arun() — basic async execution
# ---------------------------------------------------------------------------

class TestAgentArun:
    """Tests for UniversalAgent.arun()"""

    @pytest.mark.asyncio
    async def test_arun_emulated_final_answer(self):
        """arun returns AgentResponse for a simple emulated final answer."""
        client = MockClient(
            responses=['{"type": "final", "content": "42"}'],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)
        result = await agent.arun("What is 2 + 2?")

        assert result.content == "42"
        assert result.steps_taken == 1

    @pytest.mark.asyncio
    async def test_arun_emulated_with_tool_call(self):
        """arun correctly executes a tool and returns the final answer."""
        client = MockClient(
            responses=[
                '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 3, "b": 4}}}',
                '{"type": "final", "content": "The answer is 7"}',
            ],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)
        result = await agent.arun("What is 3 + 4?")

        assert result.content == "The answer is 7"
        assert result.steps_taken == 2

    @pytest.mark.asyncio
    async def test_arun_native_final_answer(self):
        """arun works in native tool-calling mode (plain text final answer)."""
        client = MockClient(
            responses=[ModelResponse(raw_text="Paris is the capital of France.")],
            native_tools=True,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)
        result = await agent.arun("What is the capital of France?")

        assert "Paris" in result.content

    @pytest.mark.asyncio
    async def test_arun_native_with_tool_call(self):
        """arun executes a native tool call and then returns the final answer."""
        tc = ToolCall(tool_name="add", arguments={"a": 10, "b": 5}, call_id="c1")
        client = MockClient(
            responses=[
                ModelResponse(tool_calls=[tc]),
                ModelResponse(raw_text="The answer is 15."),
            ],
            native_tools=True,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)
        result = await agent.arun("What is 10 + 5?")

        assert "15" in result.content

    @pytest.mark.asyncio
    async def test_arun_return_trace(self):
        """arun respects return_trace=True."""
        client = MockClient(
            responses=[
                '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 1, "b": 1}}}',
                '{"type": "final", "content": "Done"}',
            ],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)
        result = await agent.arun("1+1", return_trace=True)

        assert result.trace is not None
        assert len(result.trace.tool_calls) == 1
        assert result.trace.tool_calls[0].tool_name == "add"

    @pytest.mark.asyncio
    async def test_arun_callbacks_are_called(self):
        """arun fires on_tool_call and on_tool_result callbacks."""
        client = MockClient(
            responses=[
                '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 2, "b": 2}}}',
                '{"type": "final", "content": "4"}',
            ],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)

        tool_calls_seen = []
        tool_results_seen = []

        await agent.arun(
            "2+2",
            on_tool_call=lambda step, tc: tool_calls_seen.append(tc.tool_name),
            on_tool_result=lambda step, tr: tool_results_seen.append(tr.output),
        )

        assert tool_calls_seen == ["add"]
        assert tool_results_seen == ["4"]


# ---------------------------------------------------------------------------
# Async tool support
# ---------------------------------------------------------------------------

class TestAsyncTools:
    """Tests for async def tools running inside the executor."""

    @pytest.mark.asyncio
    async def test_async_tool_via_aexecute(self):
        """Executor.aexecute correctly awaits an async tool."""
        registry = ToolRegistry()
        registry.register(async_greet)
        executor = Executor(registry=registry)

        tc = ToolCall(tool_name="async_greet", arguments={"name": "World"})
        result = await executor.aexecute(tc)

        assert result.error is None
        assert result.output == "Hello, World!"

    @pytest.mark.asyncio
    async def test_async_tool_via_arun(self):
        """arun handles async tools transparently."""
        client = MockClient(
            responses=[
                '{"type": "tool_call", "tool": {"tool_name": "async_greet", "arguments": {"name": "toolproxy"}}}',
                '{"type": "final", "content": "Done"}',
            ],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/test", tools=[async_greet], client=client)
        result = await agent.arun("Greet toolproxy")
        assert result.content == "Done"


# ---------------------------------------------------------------------------
# Parallel tool execution
# ---------------------------------------------------------------------------

class TestParallelExecution:
    """Tests for aexecute_many parallel dispatch."""

    @pytest.mark.asyncio
    async def test_aexecute_many_returns_all_results(self):
        """aexecute_many returns one ToolResult per ToolCall in order."""
        registry = ToolRegistry()
        registry.register(add)
        registry.register(multiply)
        executor = Executor(registry=registry)

        tool_calls = [
            ToolCall(tool_name="add", arguments={"a": 2, "b": 3}),
            ToolCall(tool_name="multiply", arguments={"a": 4, "b": 5}),
        ]
        results = await executor.aexecute_many(tool_calls)

        assert len(results) == 2
        assert results[0].output == "5"    # 2 + 3
        assert results[1].output == "20"   # 4 * 5

    @pytest.mark.asyncio
    async def test_aexecute_many_is_parallel(self):
        """
        aexecute_many executes tools concurrently.

        We create two slow async tools and verify that the total time is
        close to the max of their individual durations (parallel), not
        the sum (sequential).
        """
        DELAY = 0.05  # 50 ms each

        @tool
        async def slow_a() -> str:
            """Slow tool A."""
            await asyncio.sleep(DELAY)
            return "A"

        @tool
        async def slow_b() -> str:
            """Slow tool B."""
            await asyncio.sleep(DELAY)
            return "B"

        registry = ToolRegistry()
        registry.register(slow_a)
        registry.register(slow_b)
        executor = Executor(registry=registry)

        calls = [
            ToolCall(tool_name="slow_a", arguments={}),
            ToolCall(tool_name="slow_b", arguments={}),
        ]

        start = time.perf_counter()
        results = await executor.aexecute_many(calls)
        elapsed = time.perf_counter() - start

        assert results[0].output == "A"
        assert results[1].output == "B"
        # Should take ~DELAY (parallel), not ~2*DELAY (sequential)
        assert elapsed < DELAY * 1.8, f"Execution took {elapsed:.3f}s — may be sequential"

    @pytest.mark.asyncio
    async def test_native_arun_dispatches_parallel_tool_calls(self):
        """
        When native mode returns multiple tool calls, arun dispatches them
        in parallel and feeds all results back before the next model call.
        """
        tc1 = ToolCall(tool_name="add", arguments={"a": 1, "b": 2}, call_id="c1")
        tc2 = ToolCall(tool_name="multiply", arguments={"a": 3, "b": 4}, call_id="c2")
        client = MockClient(
            responses=[
                ModelResponse(tool_calls=[tc1, tc2]),
                ModelResponse(raw_text="Both done."),
            ],
            native_tools=True,
        )
        agent = UniversalAgent(model="mock/test", tools=[add, multiply], client=client)
        result = await agent.arun("Compute both")

        assert "Both done." in result.content
        # Both tool calls must have been processed in one step
        assert result.steps_taken == 2


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

class TestStreaming:
    """Tests for agent.stream()."""

    @pytest.mark.asyncio
    async def test_stream_emitted_final_chunk(self):
        """stream() always ends with a done=True chunk."""
        client = MockClient(
            responses=['{"type": "final", "content": "Hello!"}'],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)

        chunks: List[StreamChunk] = []
        async for chunk in agent.stream("hi"):
            chunks.append(chunk)

        assert chunks[-1].done is True

    @pytest.mark.asyncio
    async def test_stream_emits_delta_tokens(self):
        """stream() emits individual character delta chunks."""
        client = MockClient(
            responses=['{"type": "final", "content": "AB"}'],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)

        deltas = []
        async for chunk in agent.stream("hi"):
            if not chunk.done and not chunk.tool_call and not chunk.tool_result:
                deltas.append(chunk.delta)

        # MockClient astream yields character by character
        assert "".join(deltas) == "AB"

    @pytest.mark.asyncio
    async def test_stream_emits_tool_call_and_result_chunks(self):
        """stream() yields tool_call and tool_result chunks before the answer."""
        client = MockClient(
            responses=[
                '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 5, "b": 5}}}',
                '{"type": "final", "content": "10"}',
            ],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)

        tool_call_chunks = []
        tool_result_chunks = []
        async for chunk in agent.stream("5+5"):
            if chunk.tool_call:
                tool_call_chunks.append(chunk)
            if chunk.tool_result:
                tool_result_chunks.append(chunk)

        assert len(tool_call_chunks) == 1
        assert tool_call_chunks[0].tool_call.tool_name == "add"
        assert len(tool_result_chunks) == 1
        assert tool_result_chunks[0].tool_result.output == "10"

    @pytest.mark.asyncio
    async def test_stream_done_chunk_has_full_content(self):
        """The done=True chunk holds the complete final answer."""
        client = MockClient(
            responses=['{"type": "final", "content": "The answer is 42"}'],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/test", tools=[add], client=client)

        done_chunk = None
        async for chunk in agent.stream("What's 6*7?"):
            if chunk.done:
                done_chunk = chunk

        assert done_chunk is not None
        assert done_chunk.content == "The answer is 42"


# ---------------------------------------------------------------------------
# StreamChunk dataclass
# ---------------------------------------------------------------------------

class TestStreamChunk:
    """Unit tests for the StreamChunk dataclass."""

    def test_default_fields(self):
        chunk = StreamChunk()
        assert chunk.delta == ""
        assert chunk.tool_call is None
        assert chunk.tool_result is None
        assert chunk.done is False
        assert chunk.content == ""

    def test_delta_chunk(self):
        chunk = StreamChunk(delta="hello")
        assert chunk.delta == "hello"
        assert not chunk.done

    def test_done_chunk(self):
        chunk = StreamChunk(done=True, content="final answer")
        assert chunk.done
        assert chunk.content == "final answer"

    def test_tool_call_chunk(self):
        tc = ToolCall(tool_name="add", arguments={"a": 1, "b": 2})
        chunk = StreamChunk(tool_call=tc)
        assert chunk.tool_call is tc

    def test_tool_result_chunk(self):
        tr = ToolResult(tool_name="add", output="3")
        chunk = StreamChunk(tool_result=tr)
        assert chunk.tool_result is tr


# ---------------------------------------------------------------------------
# Dynamic capability probe
# ---------------------------------------------------------------------------

class TestProbeToolSupport:
    """Tests for probe_tool_support()."""

    @pytest.mark.asyncio
    async def test_probe_returns_true_when_model_uses_tool_calls(self, tmp_path, monkeypatch):
        """probe_tool_support returns True when the model responds with tool_calls."""
        monkeypatch.setenv("TOOLPROXY_CACHE_DIR", str(tmp_path))

        # Patch the cache path to the temp dir
        import toolproxy.config as cfg
        monkeypatch.setattr(cfg, "_CACHE_PATH", tmp_path / "capability_cache.json")

        tc = ToolCall(tool_name="ping", arguments={})
        client = MockClient(
            responses=[ModelResponse(tool_calls=[tc])],
            native_tools=True,
        )

        result = await probe_tool_support(client, cache_key="test-native", force=True)
        assert result is True

    @pytest.mark.asyncio
    async def test_probe_returns_false_when_model_gives_text(self, tmp_path, monkeypatch):
        """probe_tool_support returns False when model gives plain text (no tool calls)."""
        import toolproxy.config as cfg
        monkeypatch.setattr(cfg, "_CACHE_PATH", tmp_path / "capability_cache.json")

        client = MockClient(
            responses=[ModelResponse(raw_text="pong")],
            native_tools=False,
        )

        result = await probe_tool_support(client, cache_key="test-emulated", force=True)
        assert result is False

    @pytest.mark.asyncio
    async def test_probe_caches_result(self, tmp_path, monkeypatch):
        """probe_tool_support uses cached result on second call (no new model call)."""
        import toolproxy.config as cfg
        monkeypatch.setattr(cfg, "_CACHE_PATH", tmp_path / "capability_cache.json")

        tc = ToolCall(tool_name="ping", arguments={})
        client = MockClient(
            responses=[ModelResponse(tool_calls=[tc])],
            native_tools=True,
        )

        # First call — hits the model
        r1 = await probe_tool_support(client, cache_key="cached-model", force=True)
        assert r1 is True
        assert client.call_count == 1

        # Second call — uses cache (no additional model calls)
        r2 = await probe_tool_support(client, cache_key="cached-model", force=False)
        assert r2 is True
        assert client.call_count == 1  # still 1, not 2

    @pytest.mark.asyncio
    async def test_probe_returns_false_on_exception(self, tmp_path, monkeypatch):
        """probe_tool_support returns False (safe default) when the model call fails."""
        import toolproxy.config as cfg
        monkeypatch.setattr(cfg, "_CACHE_PATH", tmp_path / "capability_cache.json")

        from toolproxy.exceptions import ModelError

        class FailingClient(MockClient):
            async def agenerate(self, messages, tools=None):
                raise ModelError("Service unavailable")

        client = FailingClient()
        result = await probe_tool_support(client, cache_key="failing-model", force=True)
        assert result is False
