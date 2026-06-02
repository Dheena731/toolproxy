"""
Tests for v0.4 agent extensions:
- agent.add_tool() — dynamic tool registration
- agent.reset()    — clear memory + cache
- agent.run(max_steps=N) — per-run max_steps override
- agent.run(extra_tools=[...]) — per-run extra tools
- agent.cache property
"""
from __future__ import annotations

import pytest

from toolproxy import UniversalAgent, tool
from toolproxy.cache import InMemoryToolCache
from toolproxy.llm_client import MockClient, ModelResponse
from toolproxy.memory import ConversationBuffer
from toolproxy.schemas import Message, ToolCall


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _final(content: str) -> ModelResponse:
    return ModelResponse(raw_text=f'{{"type": "final", "content": "{content}"}}')


def _tool_call(tool_name: str, **args) -> ModelResponse:
    import json
    payload = json.dumps({"type": "tool_call", "tool": {"tool_name": tool_name, "arguments": args}})
    return ModelResponse(raw_text=payload)


def _make_agent(responses=None, tools=None, memory=None, cache=None):
    return UniversalAgent(
        model="mock/test",
        client=MockClient(responses=responses or [_final("ok")]),
        tools=tools or [],
        memory=memory,
        cache=cache,
    )


# ---------------------------------------------------------------------------
# add_tool
# ---------------------------------------------------------------------------

class TestAddTool:
    def test_add_tool_increases_registry_count(self):
        agent = _make_agent()
        initial_count = len(agent.registry)

        @tool
        def new_tool(x: int) -> str:
            """New tool."""
            return str(x)

        agent.add_tool(new_tool)
        assert len(agent.registry) == initial_count + 1
        assert "new_tool" in agent.registry

    def test_add_tool_callable_from_registry(self):
        agent = _make_agent()

        @tool
        def greet(name: str) -> str:
            """Greet someone."""
            return f"Hello, {name}!"

        agent.add_tool(greet)
        defn = agent.registry.get("greet")
        assert defn is not None
        assert defn.callable(name="World") == "Hello, World!"

    def test_add_duplicate_tool_raises(self):
        @tool
        def say_hi() -> str:
            """Say hi."""
            return "hi"

        agent = _make_agent(tools=[say_hi])
        with pytest.raises(Exception):
            agent.add_tool(say_hi)

    def test_add_tool_used_in_next_run(self):
        """Tool added dynamically should be usable in the next run."""
        @tool
        def multiply(a: int, b: int) -> str:
            """Multiply a by b."""
            return str(a * b)

        responses = [
            _tool_call("multiply", a=3, b=4),
            _final("The answer is 12"),
        ]
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
        )
        agent.add_tool(multiply)
        result = agent.run("Multiply 3 by 4")
        assert "12" in result.content


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------

class TestReset:
    def test_reset_clears_memory(self):
        memory = ConversationBuffer()
        memory.save([Message(role="user", content="hello")])
        agent = _make_agent(memory=memory)
        assert len(agent.memory) > 0
        agent.reset()
        assert len(agent.memory) == 0

    def test_reset_clears_cache(self):
        cache = InMemoryToolCache(ttl=None)
        cache.set("tool", {"x": 1}, "value")
        agent = _make_agent(cache=cache)
        assert len(cache) == 1
        agent.reset()
        assert len(cache) == 0

    def test_reset_without_memory_and_cache_is_safe(self):
        agent = _make_agent()
        agent.reset()  # should not raise

    def test_reset_preserves_tool_registry(self):
        @tool
        def my_tool() -> str:
            """My tool."""
            return "result"

        agent = _make_agent(tools=[my_tool])
        agent.reset()
        assert "my_tool" in agent.registry


# ---------------------------------------------------------------------------
# Per-run max_steps override
# ---------------------------------------------------------------------------

class TestPerRunMaxSteps:
    def test_max_steps_override_limits_steps(self):
        """Agent with max_steps=1 should stop after one loop iteration."""
        from toolproxy.exceptions import MaxStepsExceededError

        # Always returns a tool_call — will exceed steps
        responses = [
            ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "loop_tool", "arguments": {}}}'),
        ] * 10

        @tool
        def loop_tool() -> str:
            """Loop forever."""
            return "looping"

        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            tools=[loop_tool],
            max_steps=20,  # default is high
        )
        with pytest.raises(MaxStepsExceededError):
            agent.run("go", max_steps=1)

    def test_max_steps_override_restores_after_run(self):
        """After the run, the agent's max_steps should be restored."""
        agent = _make_agent(responses=[_final("ok")])
        original = agent._config.max_steps
        agent.run("test", max_steps=99)
        assert agent._loop._max_steps == original

    def test_max_steps_none_uses_default(self):
        """Passing max_steps=None should use the configured default."""
        agent = _make_agent(responses=[_final("ok")])
        original_loop_steps = agent._loop._max_steps
        agent.run("test", max_steps=None)
        assert agent._loop._max_steps == original_loop_steps


# ---------------------------------------------------------------------------
# Per-run extra_tools
# ---------------------------------------------------------------------------

class TestPerRunExtraTools:
    def test_extra_tool_available_during_run(self):
        """An extra tool should be callable during that specific run."""
        @tool
        def temp_tool(msg: str) -> str:
            """Temp tool."""
            return f"temp:{msg}"

        responses = [
            _tool_call("temp_tool", msg="test"),
            _final("done"),
        ]
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
        )
        # temp_tool is NOT registered on the agent
        assert "temp_tool" not in agent.registry

        result = agent.run("use temp", extra_tools=[temp_tool])
        assert "done" in result.content

    def test_extra_tool_removed_after_run(self):
        """After the run, extra tools should be de-registered."""
        @tool
        def ephemeral(x: int) -> str:
            """Ephemeral."""
            return str(x)

        agent = _make_agent(responses=[_final("ok")])
        agent.run("test", extra_tools=[ephemeral])
        assert "ephemeral" not in agent.registry

    def test_extra_tool_removed_even_on_exception(self):
        """Extra tools are cleaned up even if the run raises."""
        from toolproxy.exceptions import MaxStepsExceededError

        @tool
        def ephemeral2(x: int) -> str:
            """Ephemeral2."""
            return str(x)

        responses = [
            ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "ephemeral2", "arguments": {"x": 1}}}'),
        ] * 5

        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            max_steps=1,
        )
        with pytest.raises(MaxStepsExceededError):
            agent.run("test", extra_tools=[ephemeral2])

        assert "ephemeral2" not in agent.registry


# ---------------------------------------------------------------------------
# cache property
# ---------------------------------------------------------------------------

class TestCacheProperty:
    def test_cache_property_returns_none_by_default(self):
        agent = _make_agent()
        assert agent.cache is None

    def test_cache_property_returns_injected_cache(self):
        cache = InMemoryToolCache(ttl=None)
        agent = _make_agent(cache=cache)
        assert agent.cache is cache

    def test_repr_includes_cache(self):
        cache = InMemoryToolCache(ttl=None)
        agent = _make_agent(cache=cache)
        assert "InMemoryToolCache" in repr(agent)

    def test_repr_without_cache(self):
        agent = _make_agent()
        assert "Cache" not in repr(agent)


# ---------------------------------------------------------------------------
# Async arun also supports max_steps / extra_tools
# ---------------------------------------------------------------------------

class TestAsyncRunExtensions:
    @pytest.mark.asyncio
    async def test_arun_max_steps_override(self):
        from toolproxy.exceptions import MaxStepsExceededError

        responses = [
            ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "spin", "arguments": {}}}'),
        ] * 5

        @tool
        def spin() -> str:
            """Spin forever."""
            return "spinning"

        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            tools=[spin],
            max_steps=10,
        )
        with pytest.raises(MaxStepsExceededError):
            await agent.arun("go", max_steps=1)

    @pytest.mark.asyncio
    async def test_arun_extra_tools_removed_after(self):
        @tool
        def async_extra(msg: str) -> str:
            """Async extra."""
            return msg

        responses = [_final("done")]
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
        )
        await agent.arun("test", extra_tools=[async_extra])
        assert "async_extra" not in agent.registry
