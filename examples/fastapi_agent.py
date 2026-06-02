"""
FastAPI Agent Server — toolproxy v0.4

Shows how to expose a UniversalAgent as an HTTP API using
the built-in FastAPI integration.

Install dependencies:
    pip install toolproxy[fastapi] uvicorn

Run:
    python examples/fastapi_agent.py

Then test with curl or a browser:

    # Single-shot run
    curl -X POST http://localhost:8000/agent/run \\
         -H "Content-Type: application/json" \\
         -d '{"prompt": "What is the weather in Chennai?"}'

    # List tools
    curl http://localhost:8000/agent/tools

    # Agent info
    curl http://localhost:8000/agent/info

    # Stream (SSE)
    curl -N -X POST http://localhost:8000/agent/stream \\
         -H "Content-Type: application/json" \\
         -d '{"prompt": "Tell me something interesting"}'

    # Reset memory
    curl -X POST http://localhost:8000/agent/reset
"""
from __future__ import annotations

try:
    import uvicorn
    from fastapi import FastAPI
except ImportError:
    print("Please install FastAPI: pip install toolproxy[fastapi] uvicorn")
    raise SystemExit(1)

from toolproxy import UniversalAgent, tool
from toolproxy.cache import InMemoryToolCache
from toolproxy.integrations.fastapi import create_agent_router
from toolproxy.llm_client import MockClient, ModelResponse
from toolproxy.memory import ConversationBuffer


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    weather_data = {
        "chennai": "Sunny, 34°C",
        "london": "Cloudy, 15°C",
        "new york": "Partly cloudy, 22°C",
    }
    return weather_data.get(city.lower(), f"Weather data unavailable for {city}")


@tool
def calculate(expression: str) -> str:
    """Evaluate a simple mathematical expression safely."""
    try:
        # Only allow safe mathematical operations
        allowed = set("0123456789+-*/()., ")
        if not all(c in allowed for c in expression):
            return "Error: Only basic arithmetic is supported."
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Calculation error: {exc}"


# ---------------------------------------------------------------------------
# Mock LLM for demo (replace with a real model string for production)
# ---------------------------------------------------------------------------

def _make_mock_client():
    """Returns a MockClient with demo responses."""
    return MockClient(
        responses=[
            ModelResponse(
                raw_text='{"type": "tool_call", "tool": {"tool_name": "get_weather", "arguments": {"city": "Chennai"}}}'
            ),
            ModelResponse(
                raw_text='{"type": "final", "content": "The weather in Chennai is Sunny, 34°C."}'
            ),
        ]
        * 10  # repeat for multiple requests
    )


# ---------------------------------------------------------------------------
# Build the app
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    agent = UniversalAgent(
        # Replace with a real model for production:
        # model="openrouter/mistralai/mistral-7b-instruct",
        model="mock/test",
        client=_make_mock_client(),
        tools=[get_weather, calculate],
        memory=ConversationBuffer(),
        cache=InMemoryToolCache(ttl=300),
    )

    app = FastAPI(
        title="toolproxy Agent API",
        description="Universal tool-calling agent exposed as an HTTP service.",
        version="0.4.0",
    )

    # Mount the agent router at /agent
    app.include_router(
        create_agent_router(agent),
        prefix="/agent",
        tags=["Agent"],
    )

    @app.get("/", tags=["Health"])
    async def health():
        return {"status": "ok", "version": "0.4.0"}

    return app


app = create_app()


if __name__ == "__main__":
    print("Starting toolproxy FastAPI demo on http://localhost:8000")
    print("API docs: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
