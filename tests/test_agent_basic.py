"""
tests/test_agent_basic.py

End-to-end tests for UniversalAgent.run() using MockClient.
Covers:
- Simple final answer (no tools needed)
- Single tool call → result → final answer
- Multiple tool calls across steps
- return_trace=True
- Callbacks
- repr / property access
"""
import pytest

from toolproxy import UniversalAgent, tool, Message
from toolproxy.llm_client import MockClient, ModelResponse
from toolproxy.schemas import ToolCall


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_agent(responses, tools=None, native_tools=False, mode="emulated_only", max_steps=10):
    client = MockClient(responses=responses, native_tools=native_tools)
    return UniversalAgent(
        model="mock/test",
        tools=tools or [],
        mode=mode,
        max_steps=max_steps,
        client=client,
    )


# ---------------------------------------------------------------------------
# Basic tests
# ---------------------------------------------------------------------------

class TestAgentRun:
    def test_immediate_final_answer(self):
        responses = ['{"type": "final", "content": "Paris is the capital of France."}']
        agent = make_agent(responses)
        result = agent.run("What is the capital of France?")
        assert result.content == "Paris is the capital of France."
        assert result.steps_taken == 1

    def test_tool_call_then_final_answer(self, add_tool):
        responses = [
            '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 3, "b": 4}}}',
            '{"type": "final", "content": "3 + 4 = 7"}',
        ]
        agent = make_agent(responses, tools=[add_tool])
        result = agent.run("What is 3 + 4?")
        assert result.content == "3 + 4 = 7"
        assert result.steps_taken == 2

    def test_string_prompt_converted_to_message(self):
        responses = ['{"type": "final", "content": "Done!"}']
        agent = make_agent(responses)
        result = agent.run("Hello")
        assert result.content == "Done!"

    def test_message_list_prompt(self):
        responses = ['{"type": "final", "content": "From messages!"}']
        agent = make_agent(responses)
        messages = [
            Message(role="system", content="Be helpful."),
            Message(role="user", content="Test"),
        ]
        result = agent.run(messages)
        assert result.content == "From messages!"


# ---------------------------------------------------------------------------
# Trace tests
# ---------------------------------------------------------------------------

class TestAgentTrace:
    def test_no_trace_by_default(self, add_tool):
        responses = [
            '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 1, "b": 2}}}',
            '{"type": "final", "content": "done"}',
        ]
        agent = make_agent(responses, tools=[add_tool])
        result = agent.run("test", return_trace=False)
        assert result.trace is None

    def test_trace_populated_with_return_trace(self, add_tool):
        responses = [
            '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 5, "b": 6}}}',
            '{"type": "final", "content": "The sum is 11"}',
        ]
        agent = make_agent(responses, tools=[add_tool])
        result = agent.run("test", return_trace=True)
        assert result.trace is not None
        assert len(result.trace.tool_calls) == 1
        assert result.trace.tool_calls[0].tool_name == "add"

    def test_trace_includes_final_step(self, add_tool):
        responses = ['{"type": "final", "content": "42"}']
        agent = make_agent(responses, tools=[add_tool])
        result = agent.run("test", return_trace=True)
        assert result.trace is not None
        assert any(e.model_output == "42" for e in result.trace.steps)


# ---------------------------------------------------------------------------
# Callback tests
# ---------------------------------------------------------------------------

class TestAgentCallbacks:
    def test_on_tool_call_callback_fired(self, add_tool):
        responses = [
            '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 2, "b": 3}}}',
            '{"type": "final", "content": "5"}',
        ]
        agent = make_agent(responses, tools=[add_tool])
        calls_seen = []
        agent.run("test", on_tool_call=lambda step, tc: calls_seen.append((step, tc.tool_name)))
        assert len(calls_seen) == 1
        assert calls_seen[0] == (1, "add")

    def test_on_tool_result_callback_fired(self, add_tool):
        responses = [
            '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 10, "b": 20}}}',
            '{"type": "final", "content": "30"}',
        ]
        agent = make_agent(responses, tools=[add_tool])
        results_seen = []
        agent.run("test", on_tool_result=lambda step, tr: results_seen.append(tr.output))
        assert results_seen == ["30"]

    def test_on_model_output_callback_fired(self):
        responses = ['{"type": "final", "content": "Hello world"}']
        agent = make_agent(responses)
        outputs = []
        agent.run("test", on_model_output=lambda step, text: outputs.append(text))
        assert "Hello world" in outputs


# ---------------------------------------------------------------------------
# Agent properties
# ---------------------------------------------------------------------------

class TestAgentProperties:
    def test_model_property(self):
        responses = ['{"type": "final", "content": "done"}']
        agent = make_agent(responses)
        assert agent.model == "mock/test"

    def test_uses_native_tools_false_for_mock(self):
        responses = ['{"type": "final", "content": "done"}']
        agent = make_agent(responses, native_tools=False)
        assert agent.uses_native_tools is False

    def test_uses_native_tools_true(self):
        response = ModelResponse(raw_text="done", tool_calls=[])
        client = MockClient(responses=[response], native_tools=True)
        agent = UniversalAgent(
            model="mock/native",
            tools=[],
            mode="native_only",
            client=client,
        )
        assert agent.uses_native_tools is True

    def test_repr_contains_model_and_mode(self, add_tool):
        responses = ['{"type": "final", "content": "done"}']
        client = MockClient(responses=responses)
        agent = UniversalAgent(
            model="mock/test",
            tools=[add_tool],
            mode="emulated_only",
            client=client,
        )
        r = repr(agent)
        assert "mock/test" in r
        assert "emulated" in r


# ---------------------------------------------------------------------------
# Native mode end-to-end
# ---------------------------------------------------------------------------

class TestAgentNativeMode:
    def test_native_tool_call_and_final(self, add_tool):
        native_tc_response = ModelResponse(
            raw_text="",
            tool_calls=[ToolCall(tool_name="add", arguments={"a": 8, "b": 2}, call_id="c1")],
        )
        final_response = ModelResponse(raw_text="The answer is 10.", tool_calls=[])

        client = MockClient(responses=[native_tc_response, final_response], native_tools=True)
        agent = UniversalAgent(
            model="mock/native",
            tools=[add_tool],
            mode="native_only",
            client=client,
        )
        result = agent.run("What is 8 + 2?")
        assert "10" in result.content
