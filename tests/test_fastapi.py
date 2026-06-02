"""
Tests for v0.4 FastAPI integration — create_agent_router.

Uses FastAPI TestClient (via httpx) to test endpoints without running a server.
Requires: pip install fastapi httpx
"""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _FASTAPI_AVAILABLE,
    reason="fastapi not installed; skipping FastAPI integration tests",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_app(agent_mock):
    """Create a FastAPI app with the agent router."""
    from toolproxy.integrations.fastapi import create_agent_router
    app = FastAPI()
    router = create_agent_router(agent_mock)
    app.include_router(router, prefix="/agent")
    return app


def _make_mock_agent(content="The answer.", steps=2):
    """Build a minimal mock that mimics UniversalAgent."""
    from toolproxy.schemas import AgentResponse, StreamChunk
    from toolproxy.tools import ToolRegistry, tool

    agent = MagicMock()
    agent.model = "mock/test"
    agent.uses_native_tools = False

    response = AgentResponse(content=content, steps_taken=steps)
    agent.arun = AsyncMock(return_value=response)

    # registry
    @tool
    def sample_tool(q: str) -> str:
        """Sample tool."""
        return q

    registry = ToolRegistry()
    registry.register(sample_tool)
    agent.registry = registry

    # stream
    async def _stream(prompt):
        yield StreamChunk(delta="The ")
        yield StreamChunk(delta="answer.")
        yield StreamChunk(done=True, content="The answer.")

    agent.stream = _stream
    agent.reset = MagicMock()
    return agent



# ---------------------------------------------------------------------------
# GET /agent/info
# ---------------------------------------------------------------------------

class TestAgentInfoEndpoint:
    def test_info_returns_model_and_mode(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        resp = client.get("/agent/info")
        assert resp.status_code == 200
        data = resp.json()
        assert data["model"] == "mock/test"
        assert data["mode"] == "emulated"
        assert data["uses_native_tools"] is False
        assert isinstance(data["tool_count"], int)


# ---------------------------------------------------------------------------
# GET /agent/tools
# ---------------------------------------------------------------------------

class TestToolsEndpoint:
    def test_tools_lists_registered_tools(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        resp = client.get("/agent/tools")
        assert resp.status_code == 200
        tools = resp.json()
        assert isinstance(tools, list)
        assert any(t["name"] == "sample_tool" for t in tools)

    def test_tools_includes_description(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        tools = client.get("/agent/tools").json()
        sample = next(t for t in tools if t["name"] == "sample_tool")
        assert "Sample tool" in sample["description"]


# ---------------------------------------------------------------------------
# POST /agent/run
# ---------------------------------------------------------------------------

class TestRunEndpoint:
    def test_run_returns_content(self):
        agent = _make_mock_agent(content="42 is the answer.")
        client = TestClient(_make_app(agent))
        resp = client.post("/agent/run", json={"prompt": "What is 6*7?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["content"] == "42 is the answer."
        assert "steps_taken" in data

    def test_run_passes_prompt_to_arun(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        client.post("/agent/run", json={"prompt": "Hello, agent!"})
        agent.arun.assert_called_once()
        call_args = agent.arun.call_args
        assert call_args[0][0] == "Hello, agent!" or call_args[1].get("prompt") == "Hello, agent!" or "Hello" in str(call_args)

    def test_run_with_custom_max_steps(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        resp = client.post("/agent/run", json={"prompt": "test", "max_steps": 5})
        assert resp.status_code == 200

    def test_run_with_return_trace(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        resp = client.post("/agent/run", json={"prompt": "test", "return_trace": True})
        assert resp.status_code == 200

    def test_run_missing_prompt_returns_422(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        resp = client.post("/agent/run", json={})
        assert resp.status_code == 422  # validation error


# ---------------------------------------------------------------------------
# POST /agent/reset
# ---------------------------------------------------------------------------

class TestResetEndpoint:
    def test_reset_calls_agent_reset(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        resp = client.post("/agent/reset")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        agent.reset.assert_called_once()


# ---------------------------------------------------------------------------
# POST /agent/stream
# ---------------------------------------------------------------------------

class TestStreamEndpoint:
    def test_stream_returns_sse_content_type(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        resp = client.post(
            "/agent/stream",
            json={"prompt": "stream test"},
            headers={"Accept": "text/event-stream"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")

    def test_stream_emits_done_event(self):
        agent = _make_mock_agent()
        client = TestClient(_make_app(agent))
        resp = client.post("/agent/stream", json={"prompt": "hello"})
        body = resp.text
        # Body should contain SSE data lines
        assert "data:" in body
        # Should contain a done event
        lines = [l for l in body.splitlines() if l.startswith("data:")]
        events = [json.loads(l[5:]) for l in lines]
        done_events = [e for e in events if e.get("type") == "done"]
        assert len(done_events) == 1
        assert done_events[0]["content"] == "The answer."


# ---------------------------------------------------------------------------
# API key security
# ---------------------------------------------------------------------------

class TestApiKeySecurity:
    def _make_secured_app(self, api_key="secret"):
        from toolproxy.integrations.fastapi import create_agent_router
        agent = _make_mock_agent()
        app = FastAPI()
        router = create_agent_router(agent, api_key=api_key)
        app.include_router(router, prefix="/agent")
        return app

    def test_no_api_key_returns_401(self):
        client = TestClient(self._make_secured_app())
        resp = client.get("/agent/info")
        assert resp.status_code == 401

    def test_wrong_api_key_returns_401(self):
        client = TestClient(self._make_secured_app())
        resp = client.get("/agent/info", headers={"X-API-Key": "wrong"})
        assert resp.status_code == 401

    def test_correct_api_key_returns_200(self):
        client = TestClient(self._make_secured_app(api_key="mysecret"))
        resp = client.get("/agent/info", headers={"X-API-Key": "mysecret"})
        assert resp.status_code == 200

    def test_no_api_key_configured_allows_all(self):
        """Without api_key argument, no auth is required."""
        agent = _make_mock_agent()
        from toolproxy.integrations.fastapi import create_agent_router
        app = FastAPI()
        router = create_agent_router(agent)  # no api_key
        app.include_router(router, prefix="/agent")
        client = TestClient(app)
        resp = client.get("/agent/info")
        assert resp.status_code == 200
