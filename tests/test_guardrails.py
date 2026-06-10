"""
Tests for v0.6 reliability guardrails:

- repair_arguments     — fuzzy keys, scalar coercion, JSON/wrapper unwrapping
- Executor integration — repair_arguments=True turns bad calls into valid ones
- UsageTracker         — step/tool/token accounting + BudgetExceededError
- CallSignatureCounter — RepeatedToolCallError loop detection
- ToolNotFoundError    — "did you mean …?" suggestions
- AgentResponse.usage  — populated on every run
"""
from __future__ import annotations

import json
from typing import Optional

import pytest
from pydantic import BaseModel

from toolproxy import (
    BudgetExceededError,
    RepeatedToolCallError,
    UniversalAgent,
    Usage,
    repair_arguments,
    tool,
)
from toolproxy.exceptions import ToolNotFoundError
from toolproxy.guardrails import CallSignatureCounter, UsageTracker, approx_tokens
from toolproxy.llm_client import MockClient, ModelResponse


# ---------------------------------------------------------------------------
# Mock response helpers (emulated-mode JSON protocol)
# ---------------------------------------------------------------------------

def _final(content: str) -> ModelResponse:
    return ModelResponse(raw_text=json.dumps({"type": "final", "content": content}))


def _call(tool_name: str, **args) -> ModelResponse:
    return ModelResponse(
        raw_text=json.dumps(
            {"type": "tool_call", "tool": {"tool_name": tool_name, "arguments": args}}
        )
    )


# ---------------------------------------------------------------------------
# repair_arguments — unit tests
# ---------------------------------------------------------------------------

class _WeatherArgs(BaseModel):
    city: str
    days: int = 1
    metric: bool = True


class _ConfigArgs(BaseModel):
    options: dict
    tags: list


class TestRepairArguments:
    def test_noop_when_already_valid(self):
        raw = {"city": "Paris", "days": 3, "metric": True}
        assert repair_arguments(_WeatherArgs, raw) == raw

    def test_fuzzy_key_match(self):
        out = repair_arguments(_WeatherArgs, {"citi": "Paris"})
        assert out == {"city": "Paris"}

    def test_fuzzy_does_not_override_existing(self):
        # 'city' already present — don't let a fuzzy 'citi' clobber it.
        out = repair_arguments(_WeatherArgs, {"city": "Paris", "citi": "London"})
        assert out["city"] == "Paris"

    def test_string_int_coercion(self):
        out = repair_arguments(_WeatherArgs, {"city": "Paris", "days": "5"})
        assert out["days"] == 5 and isinstance(out["days"], int)

    def test_bool_word_coercion(self):
        out = repair_arguments(_WeatherArgs, {"city": "Paris", "metric": "no"})
        assert out["metric"] is False

    def test_json_string_for_dict_field(self):
        out = repair_arguments(_ConfigArgs, {"options": '{"a": 1}', "tags": '["x", "y"]'})
        assert out["options"] == {"a": 1}
        assert out["tags"] == ["x", "y"]

    def test_wrapper_unwrapping(self):
        out = repair_arguments(_WeatherArgs, {"arguments": {"city": "Paris", "days": 2}})
        assert out == {"city": "Paris", "days": 2}

    def test_non_dict_passthrough(self):
        assert repair_arguments(_WeatherArgs, ["not", "a", "dict"]) == ["not", "a", "dict"]

    def test_unrepairable_left_for_validation(self):
        # A totally unrelated key is left untouched so Pydantic flags missing 'city'.
        out = repair_arguments(_WeatherArgs, {"zzz": "value"})
        assert "zzz" in out
        with pytest.raises(Exception):
            _WeatherArgs.model_validate(out)

    def test_optional_int_field_coercion(self):
        class M(BaseModel):
            n: Optional[int] = None

        out = repair_arguments(M, {"n": "42"})
        assert out["n"] == 42


# ---------------------------------------------------------------------------
# Executor integration — repair turns a bad call into a good one
# ---------------------------------------------------------------------------

class TestExecutorRepair:
    def _agent(self, responses, **kwargs):
        @tool
        def get_weather(city: str, days: int = 1) -> str:
            """Get weather."""
            return f"{days}-day forecast for {city}: sunny"

        return UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            tools=[get_weather],
            **kwargs,
        )

    def test_repair_enabled_fixes_misspelled_key(self):
        agent = self._agent(
            [_call("get_weather", citi="Paris", days="3"), _final("Done")],
            repair_arguments=True,
        )
        result = agent.run("weather", return_trace=True)
        tr = result.trace.steps[0].tool_result
        assert tr.success, tr.error
        assert "Paris" in tr.output and "3-day" in tr.output

    def test_repair_disabled_surfaces_validation_error(self):
        agent = self._agent(
            [_call("get_weather", citi="Paris"), _final("Done")],
            repair_arguments=False,
        )
        result = agent.run("weather", return_trace=True)
        tr = result.trace.steps[0].tool_result
        assert not tr.success
        assert "validation failed" in tr.error.lower()


# ---------------------------------------------------------------------------
# UsageTracker — accounting + budgets
# ---------------------------------------------------------------------------

class TestUsageTracker:
    def test_counts_accumulate(self):
        u = UsageTracker()
        u.add_step()
        u.add_tool_call("hello world")
        u.add_model_output("some text")
        assert u.steps == 1
        assert u.tool_calls == 1
        assert u.tokens > 0

    def test_tool_call_budget_raises(self):
        u = UsageTracker(max_tool_calls=2)
        u.add_tool_call("a")
        u.add_tool_call("b")
        with pytest.raises(BudgetExceededError) as exc:
            u.add_tool_call("c")
        assert exc.value.limit_kind == "tool_calls"

    def test_token_budget_raises(self):
        u = UsageTracker(token_budget=5)  # 5 tokens ~= 20 chars
        with pytest.raises(BudgetExceededError) as exc:
            u.add_model_output("x" * 100)
        assert exc.value.limit_kind == "tokens"

    def test_approx_tokens(self):
        assert approx_tokens("") == 0
        assert approx_tokens("abcd") >= 1


class TestBudgetIntegration:
    def _agent(self, responses, **kwargs):
        @tool
        def ping(n: int) -> str:
            """Ping."""
            return f"pong {n}"

        return UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            tools=[ping],
            **kwargs,
        )

    def test_max_tool_calls_trips_budget(self):
        responses = [
            _call("ping", n=1),
            _call("ping", n=2),
            _call("ping", n=3),
            _final("done"),
        ]
        agent = self._agent(responses, max_tool_calls=2)
        with pytest.raises(BudgetExceededError):
            agent.run("spam")

    def test_usage_populated_on_normal_run(self):
        agent = self._agent([_call("ping", n=1), _final("all good")])
        result = agent.run("once")
        assert isinstance(result.usage, Usage)
        assert result.usage.tool_calls == 1
        assert result.usage.steps == 2
        assert result.usage.tokens > 0

    @pytest.mark.asyncio
    async def test_budget_enforced_async(self):
        responses = [_call("ping", n=1), _call("ping", n=2), _final("done")]
        agent = self._agent(responses, max_tool_calls=1)
        with pytest.raises(BudgetExceededError):
            await agent.arun("spam")


# ---------------------------------------------------------------------------
# CallSignatureCounter — repeated-call / loop detection
# ---------------------------------------------------------------------------

class TestCallSignatureCounter:
    def test_disabled_by_default(self):
        c = CallSignatureCounter(max_repeats=None)
        for _ in range(10):
            c.record("foo", {"x": 1})  # never raises

    def test_raises_on_repeat(self):
        c = CallSignatureCounter(max_repeats=3)
        c.record("foo", {"x": 1})
        c.record("foo", {"x": 1})
        with pytest.raises(RepeatedToolCallError) as exc:
            c.record("foo", {"x": 1})
        assert exc.value.tool_name == "foo"
        assert exc.value.count == 3

    def test_different_args_do_not_trip(self):
        c = CallSignatureCounter(max_repeats=2)
        c.record("foo", {"x": 1})
        c.record("foo", {"x": 2})  # different signature — fine
        c.record("foo", {"x": 3})


class TestLoopDetectionIntegration:
    def _agent(self, responses, **kwargs):
        @tool
        def get_weather(city: str) -> str:
            """Weather."""
            return f"Sunny in {city}"

        return UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            tools=[get_weather],
            **kwargs,
        )

    def test_repeated_identical_calls_raise(self):
        responses = [
            _call("get_weather", city="Paris"),
            _call("get_weather", city="Paris"),
            _call("get_weather", city="Paris"),
            _final("never reached"),
        ]
        agent = self._agent(responses, max_repeated_calls=2)
        with pytest.raises(RepeatedToolCallError):
            agent.run("loop please")

    def test_varied_calls_complete(self):
        responses = [
            _call("get_weather", city="Paris"),
            _call("get_weather", city="London"),
            _final("Both done"),
        ]
        agent = self._agent(responses, max_repeated_calls=2)
        result = agent.run("two cities")
        assert "done" in result.content.lower()


# ---------------------------------------------------------------------------
# ToolNotFoundError — suggestions
# ---------------------------------------------------------------------------

class TestToolSuggestions:
    def test_close_name_suggested(self):
        err = ToolNotFoundError("get_wether", available=["get_weather", "search"])
        assert err.suggestion == "get_weather"
        assert "did you mean" in str(err).lower()

    def test_no_suggestion_when_far(self):
        err = ToolNotFoundError("xyz123", available=["get_weather"])
        assert err.suggestion is None

    def test_registry_raises_with_suggestion(self):
        @tool
        def get_weather(city: str) -> str:
            """Weather."""
            return city

        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=[_final("x")]),
            tools=[get_weather],
        )
        with pytest.raises(ToolNotFoundError) as exc:
            agent.registry.get("get_weathr")
        assert exc.value.suggestion == "get_weather"
