"""
Pydantic schemas shared across toolproxy components.

Covers:
- Conversation messages
- Tool calls (native and emulated)
- Agent Action (emulated mode output schema, v0.5: supports parallel tool_calls)
- Tool results
- Trace and final response
- StreamChunk (streaming events)
- StructuredAgentResponse (v0.5: typed Pydantic model output)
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

    type="tool_call"   → the model wants to call a single tool (backward-compat).
    type="tool_calls"  → the model wants to call multiple tools in parallel (v0.5).
    type="final"       → the model is ready to give a final answer.
    """

    type: Literal["tool_call", "tool_calls", "final"]
    tool: Optional[ToolCall] = None
    # v0.5: parallel emulated tool calls
    tools: Optional[List[ToolCall]] = None
    content: Optional[str] = None

    model_config = ConfigDict(extra="ignore")

    def get_tool_calls(self) -> List[ToolCall]:
        """Return the list of tool calls regardless of singular/plural type."""
        if self.type == "tool_calls" and self.tools:
            return list(self.tools)
        if self.type == "tool_call" and self.tool is not None:
            return [self.tool]
        return []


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
# Usage accounting (v0.6)
# ---------------------------------------------------------------------------

class Usage(BaseModel):
    """
    Per-run resource accounting attached to an AgentResponse (v0.6).

    - ``steps``      — agent loop iterations executed.
    - ``tool_calls`` — number of tool executions dispatched.
    - ``tokens``     — approximate tokens consumed (model output + tool
      results), estimated with a chars/4 heuristic.
    """

    steps: int = 0
    tool_calls: int = 0
    tokens: int = 0


# ---------------------------------------------------------------------------
# Final agent response
# ---------------------------------------------------------------------------

class AgentResponse(BaseModel):
    """The final response returned by UniversalAgent.run()."""

    content: str
    trace: Optional[AgentTrace] = None
    steps_taken: int = 0
    # v0.6 — per-run resource accounting (None when not tracked)
    usage: Optional[Usage] = None


# ---------------------------------------------------------------------------
# Structured agent response (v0.5)
# ---------------------------------------------------------------------------

class StructuredAgentResponse(BaseModel):
    """
    Returned by StructuredOutputAgent.run() / arun().

    Contains both the parsed Pydantic model instance and the raw string.
    """

    data: Any  # The validated Pydantic model instance
    content: str  # Raw string from the model
    steps_taken: int = 0
    trace: Optional[AgentTrace] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)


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

