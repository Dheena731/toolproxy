"""
Tests for Phase 2 Observability — FileTracer, PrintTracer, OTel stub.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from toolproxy import (
    UniversalAgent,
    MockClient,
    ModelResponse,
    ToolCall,
    ToolResult,
    AgentResponse,
    tool,
)
from toolproxy.observability import FileTracer, PrintTracer, OpenTelemetryTracer
from toolproxy.observability.base import BaseTracer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


class RecordingTracer(BaseTracer):
    """Test tracer that records every event."""

    def __init__(self):
        self.run_starts = []
        self.tool_calls = []
        self.tool_results = []
        self.run_ends = []
        self.model_outputs = []

    def on_run_start(self, prompt, model):
        self.run_starts.append({"prompt": prompt, "model": model})

    def on_tool_call(self, step, tool_call):
        self.tool_calls.append({"step": step, "name": tool_call.tool_name})

    def on_tool_result(self, step, tool_result):
        self.tool_results.append({"step": step, "output": tool_result.output})

    def on_run_end(self, response):
        self.run_ends.append({"content": response.content})

    def on_model_output(self, step, text):
        self.model_outputs.append({"step": step, "text": text})


# ---------------------------------------------------------------------------
# BaseTracer integration with agent
# ---------------------------------------------------------------------------

class TestTracerIntegration:
    def test_tracer_fires_run_start_and_end(self):
        """Tracer on_run_start and on_run_end are called exactly once per run."""
        tracer = RecordingTracer()
        client = MockClient(
            responses=['{"type": "final", "content": "done"}'],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/m", tools=[add], client=client, tracer=tracer)
        agent.run("hello")

        assert len(tracer.run_starts) == 1
        assert len(tracer.run_ends) == 1
        assert tracer.run_ends[0]["content"] == "done"

    def test_tracer_fires_tool_call_and_result(self):
        """Tracer records tool call and result events."""
        tracer = RecordingTracer()
        client = MockClient(
            responses=[
                '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 1, "b": 2}}}',
                '{"type": "final", "content": "3"}',
            ],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/m", tools=[add], client=client, tracer=tracer)
        agent.run("add 1+2")

        assert len(tracer.tool_calls) == 1
        assert tracer.tool_calls[0]["name"] == "add"
        assert len(tracer.tool_results) == 1
        assert tracer.tool_results[0]["output"] == "3"

    def test_tracer_passes_model_name(self):
        """Tracer receives the agent model name on run_start."""
        tracer = RecordingTracer()
        client = MockClient(
            responses=['{"type": "final", "content": "ok"}'],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/my-model", tools=[], client=client, tracer=tracer)
        agent.run("test")

        assert tracer.run_starts[0]["model"] == "mock/my-model"

    def test_broken_tracer_does_not_crash_agent(self):
        """A tracer that raises errors must not propagate to the agent."""

        class BrokenTracer(BaseTracer):
            def on_run_start(self, p, m):
                raise RuntimeError("tracer broke")
            def on_tool_call(self, s, tc):
                raise RuntimeError("tracer broke")
            def on_tool_result(self, s, tr):
                raise RuntimeError("tracer broke")
            def on_run_end(self, r):
                raise RuntimeError("tracer broke")

        client = MockClient(
            responses=['{"type": "final", "content": "ok"}'],
            native_tools=False,
        )
        agent = UniversalAgent(
            model="mock/m", tools=[], client=client, tracer=BrokenTracer()
        )
        # Must not raise
        result = agent.run("hello")
        assert result.content == "ok"

    @pytest.mark.asyncio
    async def test_tracer_works_with_arun(self):
        """Tracer hooks fire during async arun."""
        tracer = RecordingTracer()
        client = MockClient(
            responses=['{"type": "final", "content": "async done"}'],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/m", tools=[], client=client, tracer=tracer)
        await agent.arun("hello async")

        assert len(tracer.run_starts) == 1
        assert len(tracer.run_ends) == 1
        assert tracer.run_ends[0]["content"] == "async done"


# ---------------------------------------------------------------------------
# FileTracer
# ---------------------------------------------------------------------------

class TestFileTracer:
    def test_overwrite_mode_creates_json_file(self, tmp_path):
        """FileTracer(mode='overwrite') creates a well-formed JSON file."""
        trace_file = tmp_path / "trace.json"
        tracer = FileTracer(trace_file, mode="overwrite")

        client = MockClient(
            responses=['{"type": "final", "content": "result"}'],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/m", tools=[], client=client, tracer=tracer)
        agent.run("test prompt")

        assert trace_file.exists()
        data = json.loads(trace_file.read_text())
        assert data["content"] == "result"
        assert data["model"] == "mock/m"
        assert "started_at" in data
        assert "finished_at" in data

    def test_append_mode_writes_jsonlines(self, tmp_path):
        """FileTracer(mode='append') appends one JSON object per run."""
        trace_file = tmp_path / "runs.jsonl"
        tracer = FileTracer(trace_file, mode="append", indent=None)

        for i in range(3):
            tracer2 = FileTracer(trace_file, mode="append", indent=None)
            client = MockClient(
                responses=[f'{{"type": "final", "content": "run {i}"}}'],
                native_tools=False,
            )
            agent = UniversalAgent(model="mock/m", tools=[], client=client, tracer=tracer2)
            agent.run(f"prompt {i}")

        runs = tracer.read_runs()
        assert len(runs) == 3
        contents = [r["content"] for r in runs]
        assert "run 0" in contents
        assert "run 2" in contents

    def test_file_tracer_records_tool_events(self, tmp_path):
        """FileTracer captures tool_call and tool_result events in the trace."""
        trace_file = tmp_path / "trace.json"
        tracer = FileTracer(trace_file, mode="overwrite")

        client = MockClient(
            responses=[
                '{"type": "tool_call", "tool": {"tool_name": "add", "arguments": {"a": 5, "b": 5}}}',
                '{"type": "final", "content": "10"}',
            ],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/m", tools=[add], client=client, tracer=tracer)
        agent.run("5+5")

        data = json.loads(trace_file.read_text())
        event_types = [e["type"] for e in data["events"]]
        assert "tool_call" in event_types
        assert "tool_result" in event_types

    def test_read_runs_returns_empty_list_for_missing_file(self, tmp_path):
        """read_runs() returns [] when the trace file doesn't exist."""
        tracer = FileTracer(tmp_path / "nonexistent.json", mode="overwrite")
        assert tracer.read_runs() == []


# ---------------------------------------------------------------------------
# PrintTracer
# ---------------------------------------------------------------------------

class TestPrintTracer:
    def test_print_tracer_writes_to_stream(self):
        """PrintTracer writes run events to the provided stream."""
        buf = io.StringIO()
        tracer = PrintTracer(stream=buf, color=False)

        tracer.on_run_start("hello", "mock/m")
        tracer.on_tool_call(1, ToolCall(tool_name="add", arguments={"a": 1}))
        tracer.on_tool_result(1, ToolResult(tool_name="add", output="2"))
        tracer.on_run_end(AgentResponse(content="done", steps_taken=1))

        output = buf.getvalue()
        assert "RUN START" in output
        assert "TOOL CALL" in output
        assert "add" in output
        assert "RUN END" in output

    def test_print_tracer_prefix(self):
        """PrintTracer prepends the prefix to every line."""
        buf = io.StringIO()
        tracer = PrintTracer(stream=buf, color=False, prefix="[agent] ")
        tracer.on_run_start("p", "m")
        assert buf.getvalue().startswith("[agent] ")


# ---------------------------------------------------------------------------
# OpenTelemetryTracer
# ---------------------------------------------------------------------------

class TestOpenTelemetryTracer:
    def test_import_error_without_otel(self, monkeypatch):
        """OpenTelemetryTracer raises ImportError if opentelemetry is not installed."""
        import toolproxy.observability.otel as otel_mod
        monkeypatch.setattr(otel_mod, "_OTEL_AVAILABLE", False)

        with pytest.raises(ImportError, match="opentelemetry"):
            OpenTelemetryTracer()

    def test_otel_tracer_with_mock_spans(self):
        """OpenTelemetryTracer calls span methods correctly (mocked OTel)."""
        import toolproxy.observability.otel as otel_mod

        # Only run this test if otel is available
        if not otel_mod._OTEL_AVAILABLE:
            pytest.skip("opentelemetry-sdk not installed")

        from unittest.mock import MagicMock, patch

        mock_span = MagicMock()
        mock_tracer = MagicMock()
        mock_tracer.start_span.return_value = mock_span

        tracer = OpenTelemetryTracer(tracer=mock_tracer)
        tracer.on_run_start("hello", "gpt-4o")
        tracer.on_tool_call(1, ToolCall(tool_name="add", arguments={"a": 1}))
        tracer.on_tool_result(1, ToolResult(tool_name="add", output="2", call_id=None))
        tracer.on_run_end(AgentResponse(content="done", steps_taken=1))

        mock_tracer.start_span.assert_called()
        mock_span.set_attribute.assert_called()
        mock_span.end.assert_called()
