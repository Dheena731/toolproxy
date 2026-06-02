"""
FastAPI integration for toolproxy (v0.4).

Turns a ``UniversalAgent`` into an HTTP chat service with a single call:

    from fastapi import FastAPI
    from toolproxy import UniversalAgent, tool
    from toolproxy.integrations.fastapi import create_agent_router

    @tool
    def get_weather(city: str) -> str:
        return f"Sunny, 25°C in {city}"

    agent = UniversalAgent(model="openrouter/mistral-7b", tools=[get_weather])

    app = FastAPI()
    app.include_router(create_agent_router(agent), prefix="/agent")

Endpoints created:
    POST /agent/run       — single-shot: {"prompt": "..."} → {"content": "..."}
    POST /agent/stream    — SSE streaming (text/event-stream)
    POST /agent/reset     — clear agent memory + cache
    GET  /agent/tools     — list registered tool names + descriptions
    GET  /agent/info      — model name, mode, tool count

Optional API-key security:
    create_agent_router(agent, api_key="secret")
    # Sets X-API-Key header requirement on all routes.

Extra dependencies (install with ``pip install toolproxy[fastapi]``):
    fastapi>=0.110
    sse-starlette>=1.6

"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    from fastapi import APIRouter, Depends, Header, HTTPException, Request
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel as _PydanticModel
except ImportError as _err:
    raise ImportError(
        "FastAPI integration requires 'fastapi'. "
        "Install it with: pip install toolproxy[fastapi]"
    ) from _err


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class RunRequest(_PydanticModel):
    """Request body for POST /run."""
    prompt: str
    max_steps: Optional[int] = None
    return_trace: bool = False


class RunResponse(_PydanticModel):
    """Response body for POST /run."""
    content: str
    steps_taken: int
    trace: Optional[Any] = None


class ToolInfo(_PydanticModel):
    """Info about a single registered tool."""
    name: str
    description: str


class AgentInfo(_PydanticModel):
    """High-level agent metadata."""
    model: str
    mode: str
    tool_count: int
    uses_native_tools: bool


class ResetResponse(_PydanticModel):
    """Response body for POST /reset."""
    ok: bool
    message: str


# ---------------------------------------------------------------------------
# Router factory
# ---------------------------------------------------------------------------

def create_agent_router(
    agent: Any,
    api_key: Optional[str] = None,
    prefix: str = "",
) -> APIRouter:
    """
    Create and return a FastAPI ``APIRouter`` that wraps *agent*.

    Parameters
    ----------
    agent:
        A ``UniversalAgent`` instance.
    api_key:
        If provided, all endpoints require an ``X-API-Key`` header matching
        this value. Requests with a wrong/missing key receive HTTP 401.
    prefix:
        Optional URL prefix applied inside the router (in addition to the
        prefix given to ``app.include_router``).

    Returns
    -------
    APIRouter
        Mount with ``app.include_router(router, prefix="/agent")``.
    """

    router = APIRouter(prefix=prefix)

    # ------------------------------------------------------------------
    # Optional API key dependency
    # ------------------------------------------------------------------

    def _check_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        if api_key is not None and x_api_key != api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    _dependencies = [Depends(_check_api_key)] if api_key is not None else []

    # ------------------------------------------------------------------
    # POST /run
    # ------------------------------------------------------------------

    @router.post(
        "/run",
        response_model=RunResponse,
        summary="Run the agent on a prompt",
        dependencies=_dependencies,
    )
    async def run_agent(body: RunRequest) -> RunResponse:
        """
        Run the agent synchronously and return a full response.

        The agent will call tools as needed and return once it has a
        final answer or the step limit is reached.
        """
        response = await agent.arun(
            body.prompt,
            return_trace=body.return_trace,
            max_steps=body.max_steps,
        )
        trace_data = None
        if body.return_trace and response.trace:
            trace_data = response.trace.model_dump()
        return RunResponse(
            content=response.content,
            steps_taken=response.steps_taken,
            trace=trace_data,
        )

    # ------------------------------------------------------------------
    # POST /stream  (Server-Sent Events)
    # ------------------------------------------------------------------

    @router.post(
        "/stream",
        summary="Stream the agent's execution as SSE",
        dependencies=_dependencies,
    )
    async def stream_agent(body: RunRequest) -> StreamingResponse:
        """
        Stream the agent's execution as Server-Sent Events.

        Each event is a JSON object:
        - ``{"type": "delta", "text": "..."}``   — a text token from the final answer
        - ``{"type": "tool_call", "tool": "...", "args": {...}}``  — tool invoked
        - ``{"type": "tool_result", "tool": "...", "output": "..."}``  — result
        - ``{"type": "done", "content": "..."}``  — final answer complete

        Client example (JavaScript)::

            const es = new EventSource('/agent/stream', {method: 'POST', body: JSON.stringify({prompt: "hello"})});
            es.onmessage = e => console.log(JSON.parse(e.data));
        """
        import json as _json

        async def _generate():
            async for chunk in agent.stream(body.prompt):
                if chunk.done:
                    data = _json.dumps({"type": "done", "content": chunk.content})
                elif chunk.tool_call:
                    data = _json.dumps({
                        "type": "tool_call",
                        "tool": chunk.tool_call.tool_name,
                        "args": chunk.tool_call.arguments,
                    })
                elif chunk.tool_result:
                    data = _json.dumps({
                        "type": "tool_result",
                        "tool": chunk.tool_result.tool_name,
                        "output": chunk.tool_result.output,
                        "error": chunk.tool_result.error,
                    })
                else:
                    data = _json.dumps({"type": "delta", "text": chunk.delta})
                yield f"data: {data}\n\n"

        return StreamingResponse(
            _generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # POST /reset
    # ------------------------------------------------------------------

    @router.post(
        "/reset",
        response_model=ResetResponse,
        summary="Clear agent memory and cache",
        dependencies=_dependencies,
    )
    async def reset_agent() -> ResetResponse:
        """Reset the agent: clears conversation memory and the tool result cache."""
        agent.reset()
        return ResetResponse(ok=True, message="Agent memory and cache cleared.")

    # ------------------------------------------------------------------
    # GET /tools
    # ------------------------------------------------------------------

    @router.get(
        "/tools",
        response_model=List[ToolInfo],
        summary="List registered tools",
        dependencies=_dependencies,
    )
    async def list_tools() -> List[ToolInfo]:
        """Return the list of tools available to this agent."""
        return [
            ToolInfo(name=td.name, description=td.description)
            for td in agent.registry.list_tools()
        ]

    # ------------------------------------------------------------------
    # GET /info
    # ------------------------------------------------------------------

    @router.get(
        "/info",
        response_model=AgentInfo,
        summary="Agent metadata",
        dependencies=_dependencies,
    )
    async def agent_info() -> AgentInfo:
        """Return high-level information about this agent."""
        return AgentInfo(
            model=agent.model,
            mode="native" if agent.uses_native_tools else "emulated",
            tool_count=len(agent.registry),
            uses_native_tools=agent.uses_native_tools,
        )

    return router
