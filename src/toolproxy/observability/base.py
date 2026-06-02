"""
Base tracer interface for toolproxy observability.

All tracers must implement ``BaseTracer``. The interface is intentionally
minimal so custom implementations are trivial to write.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..schemas import AgentResponse, ToolCall, ToolResult


class BaseTracer(ABC):
    """
    Abstract base class for all toolproxy tracers.

    Lifecycle of a single agent run::

        on_run_start(prompt, model)
            on_tool_call(step, tool_call)       ← zero or more times
            on_tool_result(step, tool_result)   ← one per tool_call
        on_run_end(response)

    Implementations should be thread-safe if the agent is used concurrently.
    """

    @abstractmethod
    def on_run_start(self, prompt: str, model: str) -> None:
        """Called once when an agent run begins."""

    @abstractmethod
    def on_tool_call(self, step: int, tool_call: ToolCall) -> None:
        """Called each time the agent is about to execute a tool."""

    @abstractmethod
    def on_tool_result(self, step: int, tool_result: ToolResult) -> None:
        """Called each time a tool execution completes (success or error)."""

    @abstractmethod
    def on_run_end(self, response: AgentResponse) -> None:
        """Called once when an agent run completes (or raises)."""

    # ------------------------------------------------------------------
    # Optional hooks (no-op by default, subclasses may override)
    # ------------------------------------------------------------------

    def on_step_start(self, step: int) -> None:
        """Called at the beginning of each loop iteration."""

    def on_model_output(self, step: int, text: str) -> None:
        """Called when the model produces a text output (non-tool response)."""
