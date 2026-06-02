"""
tests/test_error_handling.py

Tests for error conditions:
- MaxStepsExceededError
- ToolNotFoundError
- ToolExecutionError
- ExecutionPolicyError
- SchemaValidationError propagation
"""
import pytest

from toolproxy import UniversalAgent, tool, ToolRegistry, Message
from toolproxy.config import ExecutionPolicy
from toolproxy.exceptions import (
    ExecutionPolicyError,
    MaxStepsExceededError,
    SchemaValidationError,
    ToolExecutionError,
    ToolNotFoundError,
)
from toolproxy.executor import Executor
from toolproxy.llm_client import MockClient
from toolproxy.schemas import ToolCall


# ---------------------------------------------------------------------------
# Executor error handling
# ---------------------------------------------------------------------------

class TestExecutorErrors:
    @pytest.fixture
    def executor(self, registry):
        return Executor(registry=registry)

    def test_tool_not_found(self, executor):
        tc = ToolCall(tool_name="nonexistent", arguments={})
        with pytest.raises(ToolNotFoundError, match="nonexistent"):
            executor.execute(tc)

    def test_tool_argument_validation_error(self, executor):
        # add() requires int, pass string
        tc = ToolCall(tool_name="add", arguments={"a": "not_an_int", "b": 4})
        result = executor.execute(tc)
        assert not result.success
        assert "validation" in result.error.lower()

    def test_tool_runtime_error_captured(self, registry, failing_tool):
        registry.register(failing_tool)
        executor = Executor(registry=registry)
        tc = ToolCall(tool_name="always_fails", arguments={"x": 1})
        result = executor.execute(tc)
        assert not result.success
        assert "Intentional failure" in result.error

    def test_policy_allow_only_blocks_unlisted(self, registry):
        policy = ExecutionPolicy(mode="allow_only", allowed_tools=["get_weather"])
        executor = Executor(registry=registry, policy=policy)
        tc = ToolCall(tool_name="add", arguments={"a": 1, "b": 2})
        with pytest.raises(ExecutionPolicyError, match="add"):
            executor.execute(tc)

    def test_policy_allow_only_permits_listed(self, registry):
        policy = ExecutionPolicy(mode="allow_only", allowed_tools=["add"])
        executor = Executor(registry=registry, policy=policy)
        tc = ToolCall(tool_name="add", arguments={"a": 1, "b": 2})
        result = executor.execute(tc)
        assert result.success
        assert result.output == "3"

    def test_policy_confirm_before_blocks_without_callback(self, registry):
        policy = ExecutionPolicy(mode="confirm_before", confirm_tools=["add"])
        executor = Executor(registry=registry, policy=policy, confirm_callback=None)
        tc = ToolCall(tool_name="add", arguments={"a": 1, "b": 2})
        with pytest.raises(ExecutionPolicyError, match="add"):
            executor.execute(tc)

    def test_policy_confirm_before_allows_with_callback(self, registry):
        policy = ExecutionPolicy(mode="confirm_before", confirm_tools=["add"])
        executor = Executor(
            registry=registry,
            policy=policy,
            confirm_callback=lambda name, args: True,  # always allow
        )
        tc = ToolCall(tool_name="add", arguments={"a": 5, "b": 5})
        result = executor.execute(tc)
        assert result.success
        assert result.output == "10"

    def test_policy_confirm_before_blocks_with_denying_callback(self, registry):
        policy = ExecutionPolicy(mode="confirm_before", confirm_tools=["add"])
        executor = Executor(
            registry=registry,
            policy=policy,
            confirm_callback=lambda name, args: False,  # always deny
        )
        tc = ToolCall(tool_name="add", arguments={"a": 1, "b": 2})
        with pytest.raises(ExecutionPolicyError):
            executor.execute(tc)


# ---------------------------------------------------------------------------
# MaxStepsExceededError via UniversalAgent
# ---------------------------------------------------------------------------

class TestMaxStepsExceeded:
    def test_agent_raises_max_steps(self, registry):
        # Model always returns a tool_call, never a final answer
        never_ending = ['{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 1, "b": 2}}}'] * 20

        client = MockClient(responses=never_ending, native_tools=False)
        agent = UniversalAgent(
            model="mock/test",
            tools=list(registry.list_tools()),
            mode="emulated_only",
            max_steps=3,
            client=client,
        )
        with pytest.raises(MaxStepsExceededError, match="3"):
            agent.run("Keep calling tools forever")


# ---------------------------------------------------------------------------
# SchemaValidationError propagation
# ---------------------------------------------------------------------------

class TestSchemaValidationPropagation:
    def test_all_retries_exhausted_raises(self, registry, user_message):
        from toolproxy.planner import Planner

        always_bad = ["not json"] * 5
        client = MockClient(responses=always_bad)
        planner = Planner(client=client, registry=registry, mode="emulated_only", parse_retries=2)
        with pytest.raises(SchemaValidationError, match="Failed to parse"):
            planner.plan(user_message)


# ---------------------------------------------------------------------------
# ToolResult error formatting
# ---------------------------------------------------------------------------

class TestToolResultFormatting:
    def test_success_message_format(self):
        from toolproxy.schemas import ToolResult
        tr = ToolResult(tool_name="add", output="7")
        assert "add" in tr.as_message_content()
        assert "7" in tr.as_message_content()

    def test_error_message_format(self):
        from toolproxy.schemas import ToolResult
        tr = ToolResult(tool_name="add", error="Something went wrong")
        msg = tr.as_message_content()
        assert "add" in msg
        assert "Something went wrong" in msg
        assert "error" in msg.lower()
