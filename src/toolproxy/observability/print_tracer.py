"""
PrintTracer — prints agent run events to stdout (or any stream).

Great for debugging and development. No external dependencies.

Usage::

    from toolproxy.observability import PrintTracer

    agent = UniversalAgent(
        model="openrouter/mistral-7b",
        tools=[...],
        tracer=PrintTracer(),          # prints to stdout
    )

    # Or write to a custom stream:
    import sys
    tracer = PrintTracer(stream=sys.stderr, color=False)
"""
from __future__ import annotations

import sys
import time
from io import TextIOBase
from typing import IO, Optional

from .base import BaseTracer
from ..schemas import AgentResponse, ToolCall, ToolResult

# ANSI colour codes — disabled automatically on non-TTY
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_CYAN = "\033[36m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


class PrintTracer(BaseTracer):
    """
    Prints a coloured human-readable trace to a stream.

    Parameters
    ----------
    stream:
        Output stream (default ``sys.stdout``).
    color:
        If ``True`` (default), emit ANSI colour codes when the stream is a TTY.
        Pass ``False`` to force plain text output.
    prefix:
        Optional string prepended to every line (e.g. ``"[agent] "``).
    """

    def __init__(
        self,
        stream: Optional[IO[str]] = None,
        color: bool = True,
        prefix: str = "",
    ) -> None:
        self._stream = stream or sys.stdout
        self._use_color = color and getattr(self._stream, "isatty", lambda: False)()
        self._prefix = prefix
        self._run_start: float = 0.0

    # ------------------------------------------------------------------
    # Colour helpers
    # ------------------------------------------------------------------

    def _c(self, code: str, text: str) -> str:
        if self._use_color:
            return f"{code}{text}{_RESET}"
        return text

    def _print(self, *parts: str) -> None:
        line = self._prefix + " ".join(parts)
        print(line, file=self._stream)

    # ------------------------------------------------------------------
    # BaseTracer implementation
    # ------------------------------------------------------------------

    def on_run_start(self, prompt: str, model: str) -> None:
        self._run_start = time.monotonic()
        self._print(
            self._c(_BOLD, "▶ RUN START"),
            self._c(_CYAN, f"model={model!r}"),
            f"prompt={prompt[:80]!r}{'…' if len(prompt) > 80 else ''}",
        )

    def on_step_start(self, step: int) -> None:
        self._print(self._c(_CYAN, f"  step {step}"))

    def on_tool_call(self, step: int, tool_call: ToolCall) -> None:
        self._print(
            f"  [{step}]",
            self._c(_YELLOW, f"→ TOOL CALL"),
            self._c(_BOLD, tool_call.tool_name),
            f"args={tool_call.arguments}",
        )

    def on_tool_result(self, step: int, tool_result: ToolResult) -> None:
        if tool_result.success:
            status = self._c(_GREEN, "✓ RESULT")
            detail = f"output={tool_result.output!r}"
        else:
            status = self._c(_RED, "✗ ERROR")
            detail = f"error={tool_result.error!r}"
        self._print(f"  [{step}]", status, self._c(_BOLD, tool_result.tool_name), detail)

    def on_model_output(self, step: int, text: str) -> None:
        preview = text[:120]
        self._print(f"  [{step}]", self._c(_CYAN, "MODEL"), preview)

    def on_run_end(self, response: AgentResponse) -> None:
        elapsed = time.monotonic() - self._run_start
        self._print(
            self._c(_BOLD, "■ RUN END"),
            f"steps={response.steps_taken}",
            f"elapsed={elapsed:.2f}s",
            f"content={response.content[:100]!r}{'…' if len(response.content) > 100 else ''}",
        )
