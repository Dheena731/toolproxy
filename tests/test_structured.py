"""
Tests for StructuredOutputAgent — v0.5.

Verifies that the agent wraps UniversalAgent, appends schema hints to the
prompt, parses the model's JSON response into a Pydantic model, and retries
on failure.
"""
from __future__ import annotations

import json
import pytest

from pydantic import BaseModel
from typing import Optional

from toolproxy import UniversalAgent, tool
from toolproxy.exceptions import StructuredOutputError
from toolproxy.llm_client import MockClient, ModelResponse
from toolproxy.schemas import StructuredAgentResponse
from toolproxy.structured import StructuredOutputAgent, _try_parse, _schema_hint


# ---------------------------------------------------------------------------
# Test schemas
# ---------------------------------------------------------------------------

class WeatherReport(BaseModel):
    city: str
    temperature: float
    condition: str


class ProductInfo(BaseModel):
    name: str
    price: float
    in_stock: bool
    description: Optional[str] = None


# ---------------------------------------------------------------------------
# Utility function tests
# ---------------------------------------------------------------------------

class TestTryParse:
    def test_valid_json_parsed(self):
        content = json.dumps({"city": "Chennai", "temperature": 32.5, "condition": "Sunny"})
        result = _try_parse(content, WeatherReport)
        assert result is not None
        assert result.city == "Chennai"
        assert result.temperature == 32.5

    def test_json_in_markdown_fence_parsed(self):
        content = '```json\n{"city": "London", "temperature": 15.0, "condition": "Cloudy"}\n```'
        result = _try_parse(content, WeatherReport)
        assert result is not None
        assert result.city == "London"

    def test_json_embedded_in_text(self):
        content = 'Here is the result: {"city": "Paris", "temperature": 20.0, "condition": "Clear"} done.'
        result = _try_parse(content, WeatherReport)
        assert result is not None
        assert result.city == "Paris"

    def test_invalid_json_returns_none(self):
        result = _try_parse("This is not JSON at all.", WeatherReport)
        assert result is None

    def test_wrong_schema_returns_none(self):
        content = json.dumps({"foo": "bar", "baz": 42})
        result = _try_parse(content, WeatherReport)
        assert result is None


class TestSchemaHint:
    def test_hint_contains_schema_fields(self):
        hint = _schema_hint(WeatherReport)
        assert "city" in hint
        assert "temperature" in hint
        assert "condition" in hint

    def test_hint_is_string(self):
        assert isinstance(_schema_hint(WeatherReport), str)

    def test_hint_mentions_json(self):
        hint = _schema_hint(WeatherReport)
        assert "JSON" in hint or "json" in hint


# ---------------------------------------------------------------------------
# StructuredOutputAgent.run() tests
# ---------------------------------------------------------------------------

class TestStructuredOutputAgentRun:
    def _make_agent(self, responses):
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
        )
        return agent

    def test_successful_json_response(self):
        valid_json = json.dumps({
            "city": "Chennai",
            "temperature": 32.5,
            "condition": "Sunny",
        })
        agent = self._make_agent([ModelResponse(raw_text=json.dumps({"type": "final", "content": valid_json}))])
        s_agent = StructuredOutputAgent(agent, output_schema=WeatherReport)
        result = s_agent.run("Weather in Chennai?")
        assert isinstance(result, StructuredAgentResponse)
        assert isinstance(result.data, WeatherReport)
        assert result.data.city == "Chennai"
        assert result.data.temperature == 32.5
        assert result.steps_taken >= 0

    def test_optional_field_default(self):
        valid_json = json.dumps({
            "name": "Widget",
            "price": 9.99,
            "in_stock": True,
        })
        agent = self._make_agent([ModelResponse(raw_text=json.dumps({"type": "final", "content": valid_json}))])
        s_agent = StructuredOutputAgent(agent, output_schema=ProductInfo)
        result = s_agent.run("Tell me about Widget")
        assert result.data.name == "Widget"
        assert result.data.description is None  # default

    def test_retry_on_first_failure_then_success(self):
        """First response is invalid JSON; second is valid."""
        bad = json.dumps({"type": "final", "content": "not valid json at all"})
        good = json.dumps({"type": "final", "content": json.dumps({
            "city": "Retry City",
            "temperature": 0.0,
            "condition": "Retried",
        })})
        agent = self._make_agent([
            ModelResponse(raw_text=bad),
            ModelResponse(raw_text=good),
        ])
        s_agent = StructuredOutputAgent(agent, output_schema=WeatherReport, max_retries=1)
        result = s_agent.run("Weather?")
        assert result.data.city == "Retry City"

    def test_raises_structured_output_error_after_all_retries(self):
        """All responses are invalid JSON → raise StructuredOutputError."""
        bad_response = ModelResponse(raw_text=json.dumps({"type": "final", "content": "not json"}))
        agent = self._make_agent([bad_response, bad_response, bad_response])
        s_agent = StructuredOutputAgent(agent, output_schema=WeatherReport, max_retries=1)
        with pytest.raises(StructuredOutputError):
            s_agent.run("Weather?")

    def test_result_content_is_raw_string(self):
        raw_content = json.dumps({"city": "X", "temperature": 1.0, "condition": "Y"})
        agent = self._make_agent([
            ModelResponse(raw_text=json.dumps({"type": "final", "content": raw_content}))
        ])
        s_agent = StructuredOutputAgent(agent, output_schema=WeatherReport)
        result = s_agent.run("test")
        assert result.content == raw_content

    def test_schema_hint_appended_to_prompt(self, monkeypatch):
        """Verify the prompt passed to the underlying agent contains schema info."""
        prompts_seen = []
        original_run = UniversalAgent.run

        def capture_run(self, prompt_or_messages, **kwargs):
            if isinstance(prompt_or_messages, str):
                prompts_seen.append(prompt_or_messages)
            return original_run(self, prompt_or_messages, **kwargs)

        monkeypatch.setattr(UniversalAgent, "run", capture_run)

        valid_json = json.dumps({"city": "Z", "temperature": 5.0, "condition": "C"})
        agent = self._make_agent([
            ModelResponse(raw_text=json.dumps({"type": "final", "content": valid_json}))
        ])
        s_agent = StructuredOutputAgent(agent, output_schema=WeatherReport)
        s_agent.run("What's the weather?")

        assert prompts_seen
        assert "city" in prompts_seen[0]  # schema hint included


# ---------------------------------------------------------------------------
# StructuredOutputAgent.arun() tests
# ---------------------------------------------------------------------------

class TestStructuredOutputAgentArun:
    @pytest.mark.asyncio
    async def test_async_successful_json_response(self):
        valid_json = json.dumps({
            "city": "AsyncCity",
            "temperature": 25.0,
            "condition": "Windy",
        })
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=[
                ModelResponse(raw_text=json.dumps({"type": "final", "content": valid_json}))
            ]),
        )
        s_agent = StructuredOutputAgent(agent, output_schema=WeatherReport)
        result = await s_agent.arun("Weather async?")
        assert result.data.city == "AsyncCity"
        assert result.data.condition == "Windy"

    @pytest.mark.asyncio
    async def test_async_raises_on_permanent_failure(self):
        bad = ModelResponse(raw_text=json.dumps({"type": "final", "content": "bad"}))
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=[bad, bad]),
        )
        s_agent = StructuredOutputAgent(agent, output_schema=WeatherReport, max_retries=0)
        with pytest.raises(StructuredOutputError):
            await s_agent.arun("Weather?")


# ---------------------------------------------------------------------------
# StructuredOutputAgent repr / properties
# ---------------------------------------------------------------------------

class TestStructuredOutputAgentMisc:
    def test_repr(self):
        agent = UniversalAgent(model="mock/test", client=MockClient(responses=[]))
        s_agent = StructuredOutputAgent(agent, WeatherReport)
        r = repr(s_agent)
        assert "StructuredOutputAgent" in r
        assert "WeatherReport" in r

    def test_output_schema_property(self):
        agent = UniversalAgent(model="mock/test", client=MockClient(responses=[]))
        s_agent = StructuredOutputAgent(agent, WeatherReport)
        assert s_agent.output_schema is WeatherReport

    def test_agent_property(self):
        agent = UniversalAgent(model="mock/test", client=MockClient(responses=[]))
        s_agent = StructuredOutputAgent(agent, WeatherReport)
        assert s_agent.agent is agent
