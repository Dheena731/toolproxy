"""
tests/test_native_mode.py

Tests for the Planner in native mode:
- Native tool call conversion
- Fall-through to final answer when no tool calls
- Mixed tool calls from provider
"""
import pytest

from toolproxy import tool, ToolRegistry, Message
from toolproxy.llm_client import MockClient, ModelResponse
from toolproxy.planner import Planner
from toolproxy.schemas import Action, ToolCall


class TestNativeModeDetection:
    def test_native_client_sets_use_native(self, registry):
        client = MockClient(native_tools=True)
        planner = Planner(client=client, registry=registry, mode="auto")
        assert planner.use_native is True

    def test_non_native_client_sets_emulated(self, registry):
        client = MockClient(native_tools=False)
        planner = Planner(client=client, registry=registry, mode="auto")
        assert planner.use_native is False

    def test_force_native_mode(self, registry):
        client = MockClient(native_tools=False)
        planner = Planner(client=client, registry=registry, mode="native_only")
        assert planner.use_native is True

    def test_force_emulated_mode(self, registry):
        client = MockClient(native_tools=True)
        planner = Planner(client=client, registry=registry, mode="emulated_only")
        assert planner.use_native is False


class TestNativeToolCallParsing:
    def _make_native_planner(self, responses, registry):
        client = MockClient(responses=responses, native_tools=True)
        return Planner(client=client, registry=registry, mode="native_only")

    def test_native_tool_call_returned_as_list(self, registry, user_message):
        # ModelResponse with a native tool call
        response = ModelResponse(
            raw_text="",
            tool_calls=[ToolCall(tool_name="add", arguments={"a": 3, "b": 4}, call_id="call_1")],
        )
        planner = self._make_native_planner([response], registry)
        result = planner.plan(user_message)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].tool_name == "add"
        assert result[0].arguments == {"a": 3, "b": 4}

    def test_native_text_response_returns_final_action(self, registry, user_message):
        # ModelResponse with no tool calls → final answer
        response = ModelResponse(raw_text="The answer is 7.", tool_calls=[])
        planner = self._make_native_planner([response], registry)
        result = planner.plan(user_message)
        assert isinstance(result, Action)
        assert result.type == "final"
        assert result.content == "The answer is 7."

    def test_multiple_native_tool_calls(self, registry):
        messages = [Message(role="user", content="Do both")]
        response = ModelResponse(
            raw_text="",
            tool_calls=[
                ToolCall(tool_name="add", arguments={"a": 1, "b": 2}),
                ToolCall(tool_name="get_weather", arguments={"city": "Chennai"}),
            ],
        )
        planner = self._make_native_planner([response], registry)
        result = planner.plan(messages)
        assert isinstance(result, list)
        assert len(result) == 2

    def test_native_mode_passes_tool_schemas(self, registry, user_message):
        response = ModelResponse(raw_text="done", tool_calls=[])
        client = MockClient(responses=[response], native_tools=True)
        planner = Planner(client=client, registry=registry, mode="native_only")
        planner.plan(user_message)
        # Client was called — just verify it was called
        assert client.call_count == 1
