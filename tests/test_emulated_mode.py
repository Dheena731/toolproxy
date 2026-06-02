"""
tests/test_emulated_mode.py

Tests for the Planner in emulated mode:
- JSON extraction
- Action schema parsing
- Retry logic on malformed responses
- Tool call flow
"""
import json
import pytest

from toolproxy import tool, ToolRegistry, Message
from toolproxy.exceptions import SchemaValidationError
from toolproxy.llm_client import MockClient
from toolproxy.planner import Planner, _extract_json
from toolproxy.schemas import Action, ToolCall


# ---------------------------------------------------------------------------
# _extract_json helper
# ---------------------------------------------------------------------------

class TestExtractJson:
    def test_plain_json(self):
        raw = '{"type": "final", "content": "hello"}'
        assert _extract_json(raw) == raw

    def test_json_in_markdown_fence(self):
        raw = '```json\n{"type": "final", "content": "hello"}\n```'
        result = _extract_json(raw)
        assert '"type"' in result
        assert '"final"' in result

    def test_json_with_leading_text(self):
        raw = 'Sure, here is the result: {"type": "final", "content": "done"}'
        result = _extract_json(raw)
        assert result.startswith("{")
        assert '"final"' in result

    def test_nested_json(self):
        raw = '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 1, "b": 2}}}'
        result = _extract_json(raw)
        parsed = json.loads(result)
        assert parsed["tool"]["tool_name"] == "add"


# ---------------------------------------------------------------------------
# Planner._parse_action
# ---------------------------------------------------------------------------

class TestParseAction:
    @pytest.fixture
    def planner(self, registry):
        client = MockClient()
        return Planner(client=client, registry=registry, mode="emulated_only")

    def test_parse_final_action(self, planner):
        raw = '{"type": "final", "content": "The answer is 42."}'
        action = planner._parse_action(raw)
        assert action.type == "final"
        assert action.content == "The answer is 42."

    def test_parse_tool_call_action(self, planner):
        raw = '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 3, "b": 4}}}'
        action = planner._parse_action(raw)
        assert action.type == "tool_call"
        assert action.tool.tool_name == "add"
        assert action.tool.arguments == {"a": 3, "b": 4}

    def test_parse_invalid_json_raises(self, planner):
        with pytest.raises(SchemaValidationError, match="Invalid JSON"):
            planner._parse_action("not json at all")

    def test_parse_wrong_schema_raises(self, planner):
        with pytest.raises(SchemaValidationError):
            planner._parse_action('{"wrong": "field"}')

    def test_parse_tool_call_without_tool_field_raises(self, planner):
        raw = '{"type": "tool_call"}'
        with pytest.raises(SchemaValidationError, match="'tool' field is missing"):
            planner._parse_action(raw)

    def test_parse_empty_raises(self, planner):
        with pytest.raises(SchemaValidationError, match="empty response"):
            planner._parse_action("")


# ---------------------------------------------------------------------------
# Planner.plan in emulated mode (with MockClient)
# ---------------------------------------------------------------------------

class TestPlannerEmulatedMode:
    def _make_planner(self, responses, registry):
        client = MockClient(responses=responses)
        return Planner(client=client, registry=registry, mode="emulated_only", parse_retries=3)

    def test_plan_returns_final_action(self, registry, user_message):
        responses = ['{"type": "final", "content": "Seven!"}']
        planner = self._make_planner(responses, registry)
        result = planner.plan(user_message)
        assert isinstance(result, Action)
        assert result.type == "final"
        assert result.content == "Seven!"

    def test_plan_returns_tool_call_action(self, registry, user_message):
        responses = [
            '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 3, "b": 4}}}'
        ]
        planner = self._make_planner(responses, registry)
        result = planner.plan(user_message)
        assert isinstance(result, Action)
        assert result.type == "tool_call"
        assert result.tool.tool_name == "add"

    def test_plan_retries_on_bad_json(self, registry, user_message):
        responses = [
            "I cannot produce JSON today.",           # bad attempt 1
            "Still no JSON.",                         # bad attempt 2
            '{"type": "final", "content": "ok"}',    # good on attempt 3
        ]
        planner = self._make_planner(responses, registry)
        result = planner.plan(user_message)
        assert result.type == "final"

    def test_plan_raises_after_all_retries_fail(self, registry, user_message):
        responses = ["bad", "bad", "bad"]
        planner = self._make_planner(responses, registry)
        with pytest.raises(SchemaValidationError, match="Failed to parse"):
            planner.plan(user_message)

    def test_system_message_injected(self, registry, user_message):
        responses = ['{"type": "final", "content": "done"}']
        client = MockClient(responses=responses)
        planner = Planner(client=client, registry=registry, mode="emulated_only")
        planner.plan(user_message)
        # Check that the system message was injected
        sent_messages = client.call_history[0]
        assert sent_messages[0].role == "system"
        assert "tool_call" in sent_messages[0].content.lower() or "tool" in sent_messages[0].content.lower()

    def test_existing_system_message_merged(self, registry):
        messages = [
            Message(role="system", content="Be concise."),
            Message(role="user", content="Hello"),
        ]
        responses = ['{"type": "final", "content": "Hi"}']
        client = MockClient(responses=responses)
        planner = Planner(client=client, registry=registry, mode="emulated_only")
        planner.plan(messages)
        sent = client.call_history[0]
        assert sent[0].role == "system"
        assert "Be concise." in sent[0].content

    def test_json_in_markdown_fence_is_handled(self, registry, user_message):
        responses = ['```json\n{"type": "final", "content": "wrapped"}\n```']
        planner = self._make_planner(responses, registry)
        result = planner.plan(user_message)
        assert result.content == "wrapped"
