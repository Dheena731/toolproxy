"""
Tests for v0.5 parallel emulated tool calls.

Verifies that the Action schema accepts tool_calls (plural) and that
the loop controller dispatches them using aexecute_many.
"""
from __future__ import annotations

import json
import pytest

from toolproxy import UniversalAgent, tool
from toolproxy.llm_client import MockClient, ModelResponse
from toolproxy.schemas import Action, ToolCall


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _final(content: str) -> ModelResponse:
    return ModelResponse(raw_text=json.dumps({"type": "final", "content": content}))


def _parallel_tool_call(tool_names_and_args: list[dict]) -> ModelResponse:
    """Return a ModelResponse with a parallel tool_calls action."""
    payload = {
        "type": "tool_calls",
        "tools": tool_names_and_args,
    }
    return ModelResponse(raw_text=json.dumps(payload))


def _single_tool_call(tool_name: str, **args) -> ModelResponse:
    payload = {
        "type": "tool_call",
        "tool": {"tool_name": tool_name, "arguments": args},
    }
    return ModelResponse(raw_text=json.dumps(payload))


# ---------------------------------------------------------------------------
# Action schema tests
# ---------------------------------------------------------------------------

class TestActionSchema:
    def test_singular_tool_call_accepted(self):
        data = {"type": "tool_call", "tool": {"tool_name": "foo", "arguments": {}}}
        action = Action.model_validate(data)
        assert action.type == "tool_call"
        assert action.tool.tool_name == "foo"

    def test_parallel_tool_calls_accepted(self):
        data = {
            "type": "tool_calls",
            "tools": [
                {"tool_name": "search", "arguments": {"q": "AI"}},
                {"tool_name": "calculate", "arguments": {"expr": "2+2"}},
            ],
        }
        action = Action.model_validate(data)
        assert action.type == "tool_calls"
        assert len(action.tools) == 2
        assert action.tools[0].tool_name == "search"
        assert action.tools[1].tool_name == "calculate"

    def test_final_action_accepted(self):
        data = {"type": "final", "content": "Hello world"}
        action = Action.model_validate(data)
        assert action.type == "final"
        assert action.content == "Hello world"

    def test_get_tool_calls_singular(self):
        action = Action(type="tool_call", tool=ToolCall(tool_name="foo", arguments={}))
        calls = action.get_tool_calls()
        assert len(calls) == 1
        assert calls[0].tool_name == "foo"

    def test_get_tool_calls_parallel(self):
        action = Action(
            type="tool_calls",
            tools=[
                ToolCall(tool_name="a", arguments={}),
                ToolCall(tool_name="b", arguments={}),
            ],
        )
        calls = action.get_tool_calls()
        assert len(calls) == 2
        assert {c.tool_name for c in calls} == {"a", "b"}

    def test_get_tool_calls_final_returns_empty(self):
        action = Action(type="final", content="done")
        assert action.get_tool_calls() == []

    def test_get_tool_calls_empty_tools_returns_empty(self):
        action = Action(type="tool_calls", tools=[])
        assert action.get_tool_calls() == []

    def test_invalid_type_rejected(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            Action.model_validate({"type": "invalid"})


# ---------------------------------------------------------------------------
# Planner parse tests
# ---------------------------------------------------------------------------

class TestPlannerParallelParsing:
    def _make_planner(self, responses, allow_parallel=True):
        from toolproxy.planner import Planner
        from toolproxy.tools import ToolRegistry

        registry = ToolRegistry()
        client = MockClient(responses=responses)
        return Planner(
            client=client,
            registry=registry,
            mode="emulated_only",
            allow_parallel_emulated=allow_parallel,
        )

    def test_parses_parallel_tool_calls(self):
        raw = json.dumps({
            "type": "tool_calls",
            "tools": [
                {"tool_name": "foo", "arguments": {"x": 1}},
                {"tool_name": "bar", "arguments": {"y": 2}},
            ],
        })
        planner = self._make_planner([ModelResponse(raw_text=raw)])
        action = planner._parse_action(raw)
        assert action.type == "tool_calls"
        assert len(action.tools) == 2

    def test_parallel_template_used_when_allowed(self):
        planner = self._make_planner([], allow_parallel=True)
        sys_msg = planner._build_system_message()
        assert "tool_calls" in sys_msg.content
        assert "FORMAT 2" in sys_msg.content

    def test_single_template_used_when_disabled(self):
        planner = self._make_planner([], allow_parallel=False)
        sys_msg = planner._build_system_message()
        # Should NOT contain FORMAT 2 (parallel)
        assert "tool_calls" not in sys_msg.content

    def test_empty_tools_list_raises_schema_error(self):
        from toolproxy.exceptions import SchemaValidationError
        raw = json.dumps({"type": "tool_calls", "tools": []})
        planner = self._make_planner([ModelResponse(raw_text=raw)])
        with pytest.raises(SchemaValidationError):
            planner._parse_action(raw)


# ---------------------------------------------------------------------------
# Agent integration — parallel emulated tools
# ---------------------------------------------------------------------------

class TestParallelEmulatedAgentRun:
    def _make_tools(self):
        call_log = []

        @tool
        def fetch_weather(city: str) -> str:
            """Fetch weather for city."""
            call_log.append(f"weather:{city}")
            return f"Sunny in {city}"

        @tool
        def get_news(topic: str) -> str:
            """Get news about topic."""
            call_log.append(f"news:{topic}")
            return f"News about {topic}"

        return fetch_weather, get_news, call_log

    def test_parallel_tools_both_called_sync(self):
        fetch_weather, get_news, call_log = self._make_tools()

        responses = [
            _parallel_tool_call([
                {"tool_name": "fetch_weather", "arguments": {"city": "Chennai"}},
                {"tool_name": "get_news", "arguments": {"topic": "AI"}},
            ]),
            _final("Chennai is sunny. AI news retrieved."),
        ]

        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            tools=[fetch_weather, get_news],
        )
        result = agent.run("Weather and news please")
        assert "sunny" in result.content.lower() or "retrieved" in result.content.lower()
        assert "weather:Chennai" in call_log
        assert "news:AI" in call_log

    @pytest.mark.asyncio
    async def test_parallel_tools_both_called_async(self):
        fetch_weather, get_news, call_log = self._make_tools()

        responses = [
            _parallel_tool_call([
                {"tool_name": "fetch_weather", "arguments": {"city": "London"}},
                {"tool_name": "get_news", "arguments": {"topic": "climate"}},
            ]),
            _final("London weather and climate news done."),
        ]

        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            tools=[fetch_weather, get_news],
        )
        result = await agent.arun("Parallel please")
        assert result.content
        assert "weather:London" in call_log
        assert "news:climate" in call_log

    def test_single_tool_call_still_works(self):
        """Backward compat: singular tool_call still works."""
        @tool
        def simple(x: str) -> str:
            """Simple."""
            return f"result:{x}"

        responses = [
            _single_tool_call("simple", x="hello"),
            _final("Done: result:hello"),
        ]
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            tools=[simple],
        )
        result = agent.run("Run simple")
        assert "Done" in result.content

    def test_allow_parallel_emulated_false_disables_format(self):
        """When allow_parallel_emulated=False, only single tool format is used."""
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=[_final("ok")]),
            allow_parallel_emulated=False,
        )
        sys_msg = agent._planner._build_system_message()
        assert "tool_calls" not in sys_msg.content
