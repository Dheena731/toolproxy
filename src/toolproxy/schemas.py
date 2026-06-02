"""
Pydantic schemas shared across toolproxy components.

Covers:
- Conversation messages
- Tool calls (native and emulated)
- Agent Action (emulated mode output schema)
- Tool results
- Trace and final response
- StreamChunk (streaming events)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Conversation message types
# ---------------------------------------------------------------------------

class Message(BaseModel):
    """A single conversation message."""

    role: Literal["system", "user", "assistant", "tool"] = "user"
    content: str
    # For tool role messages
    tool_name: Optional[str] = None
    tool_call_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Tool-call representations
# ---------------------------------------------------------------------------

class ToolCall(BaseModel):
    """
    Represents a request to invoke a single tool.

    Used both in emulated mode (parsed from model JSON output) and
    native mode (converted from provider-specific format).
    """

    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    # Provider-supplied ID, present only in native mode
    call_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Emulated-mode Action schema
# This is the JSON schema the LLM must emit in emulated mode.
# ---------------------------------------------------------------------------

class Action(BaseModel):
    """
    The structured output the LLM must emit in emulated mode.

    type="tool_call"  → the model wants to call a tool.
    type="final"      → the model is ready to give a final answer.
    """

    type: Literal["tool_call", "final"]
    tool: Optional[ToolCall] = None
    content: Optional[str] = None

    model_config = ConfigDict(extra="ignore")


# ---------------------------------------------------------------------------
# Tool result
# ---------------------------------------------------------------------------

class ToolResult(BaseModel):
    """The outcome of executing a single tool call."""

    tool_name: str
    call_id: Optional[str] = None
    output: Optional[str] = None
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None

    def as_message_content(self) -> str:
        """Serialize the result for injection back into the conversation."""
        if self.success:
            return f"[Tool '{self.tool_name}' result]: {self.output}"
        return f"[Tool '{self.tool_name}' error]: {self.error}"


# ---------------------------------------------------------------------------
# Trace (debug info)
# ---------------------------------------------------------------------------

class TraceEntry(BaseModel):
    """One step in the agent trace."""

    step: int
    tool_call: Optional[ToolCall] = None
    tool_result: Optional[ToolResult] = None
    model_output: Optional[str] = None


class AgentTrace(BaseModel):
    """Full trace of an agent run."""

    steps: List[TraceEntry] = Field(default_factory=list)

    @property
    def tool_calls(self) -> List[ToolCall]:
        return [e.tool_call for e in self.steps if e.tool_call is not None]


# ---------------------------------------------------------------------------
# Final agent response
# ---------------------------------------------------------------------------

class AgentResponse(BaseModel):
    """The final response returned by UniversalAgent.run()."""

    content: str
    trace: Optional[AgentTrace] = None
    steps_taken: int = 0


# ---------------------------------------------------------------------------
# Streaming chunk  (emitted by agent.stream() / agent.astream())
# ---------------------------------------------------------------------------

@dataclass
class StreamChunk:
    """
    A single event emitted during a streaming agent run.

    Exactly one of the following will be set per chunk:

    delta       — a text token fragment from the model's final answer.
    tool_call   — the agent is about to call a tool (full ToolCall object).
    tool_result — result of a tool call just completed.
    done        — True on the final chunk; ``content`` holds the full answer.
    """

    delta: str = ""
    tool_call: Optional[ToolCall] = None
    tool_result: Optional[ToolResult] = None
    done: bool = False
    content: str = ""   # populated only on the final (done=True) chunk

    def __repr__(self) -> str:  # pragma: no cover
        if self.done:
            return f"StreamChunk(done=True, content={self.content!r})"
        if self.tool_call:
            return f"StreamChunk(tool_call={self.tool_call.tool_name!r})"
        if self.tool_result:
            return f"StreamChunk(tool_result={self.tool_result.tool_name!r})"
        return f"StreamChunk(delta={self.delta!r})"

