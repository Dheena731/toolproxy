"""
FileTracer — writes a structured JSON trace of every agent run.

No external dependencies required. Output is an append-only JSON-lines
file (one JSON object per run) or a single JSON file (last run only),
configurable via ``mode``.

Usage::

    from toolproxy.observability import FileTracer

    agent = UniversalAgent(
        model="openrouter/mistral-7b",
        tools=[...],
        tracer=FileTracer("runs.jsonl", mode="append"),
    )
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from .base import BaseTracer
from ..schemas import AgentResponse, ToolCall, ToolResult


class FileTracer(BaseTracer):
    """
    Writes agent run traces to a JSON or JSON-Lines file.

    Parameters
    ----------
    path:
        File path to write traces to. Parent directory is created automatically.
    mode:
        - ``"overwrite"`` (default) — always write a single JSON object
          (the last run) to the file.
        - ``"append"`` — append one JSON object per run as JSON-Lines.
    indent:
        JSON indentation level (``None`` for compact JSON-Lines output).
    """

    def __init__(
        self,
        path: str | os.PathLike,
        mode: Literal["overwrite", "append"] = "overwrite",
        indent: Optional[int] = 2,
    ) -> None:
        self._path = Path(path)
        self._mode = mode
        self._indent = indent
        self._current: Dict[str, Any] = {}
        self._events: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # BaseTracer implementation
    # ------------------------------------------------------------------

    def on_run_start(self, prompt: str, model: str) -> None:
        self._current = {
            "run_id": f"run_{int(time.time() * 1000)}",
            "model": model,
            "prompt": prompt,
            "started_at": datetime.now(tz=timezone.utc).isoformat(),
            "events": [],
        }
        self._events = self._current["events"]

    def on_step_start(self, step: int) -> None:
        pass  # FileTracer tracks at event level, not step level

    def on_tool_call(self, step: int, tool_call: ToolCall) -> None:
        self._events.append(
            {
                "type": "tool_call",
                "step": step,
                "tool_name": tool_call.tool_name,
                "arguments": tool_call.arguments,
                "call_id": tool_call.call_id,
                "ts": datetime.now(tz=timezone.utc).isoformat(),
            }
        )

    def on_tool_result(self, step: int, tool_result: ToolResult) -> None:
        self._events.append(
            {
                "type": "tool_result",
                "step": step,
                "tool_name": tool_result.tool_name,
                "output": tool_result.output,
                "error": tool_result.error,
                "success": tool_result.success,
                "ts": datetime.now(tz=timezone.utc).isoformat(),
            }
        )

    def on_model_output(self, step: int, text: str) -> None:
        self._events.append(
            {
                "type": "model_output",
                "step": step,
                "text": text,
                "ts": datetime.now(tz=timezone.utc).isoformat(),
            }
        )

    def on_run_end(self, response: AgentResponse) -> None:
        self._current["finished_at"] = datetime.now(tz=timezone.utc).isoformat()
        self._current["steps_taken"] = response.steps_taken
        self._current["content"] = response.content

        self._path.parent.mkdir(parents=True, exist_ok=True)

        if self._mode == "append":
            # JSON-Lines: one compact JSON object per line
            line = json.dumps(self._current, separators=(",", ":"))
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        else:
            # Overwrite with pretty-printed JSON
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._current, f, indent=self._indent)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def read_runs(self) -> List[Dict[str, Any]]:
        """
        Read all recorded runs from the trace file.

        Returns a list of run dicts. Works for both ``overwrite`` (returns
        the single run as a one-element list) and ``append`` (JSON-Lines).
        """
        if not self._path.exists():
            return []
        text = self._path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        if self._mode == "append":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        return [json.loads(text)]
