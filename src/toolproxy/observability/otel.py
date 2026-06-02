"""
OpenTelemetry tracer for toolproxy.

Emits OpenTelemetry spans for each agent run, tool call, and tool result.

Requires the ``opentelemetry-sdk`` package::

    pip install "toolproxy[otel]"
    # or
    pip install opentelemetry-sdk opentelemetry-api

Usage::

    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
    from toolproxy.observability import OpenTelemetryTracer

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)

    agent = UniversalAgent(
        model="openrouter/mistral-7b",
        tools=[...],
        tracer=OpenTelemetryTracer(),
    )
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from .base import BaseTracer
from ..schemas import AgentResponse, ToolCall, ToolResult

_OTEL_AVAILABLE = False
try:
    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import Span, Tracer
    _OTEL_AVAILABLE = True
except ImportError:
    pass


class OpenTelemetryTracer(BaseTracer):
    """
    Emits OpenTelemetry spans for toolproxy agent runs.

    If ``opentelemetry-sdk`` is not installed, initialisation raises
    ``ImportError`` with a clear install message.

    Span hierarchy::

        toolproxy.agent.run          ← root span (entire run)
          toolproxy.tool.call        ← child span per tool call
    """

    def __init__(
        self,
        tracer_name: str = "toolproxy",
        tracer: Optional[Any] = None,
    ) -> None:
        if not _OTEL_AVAILABLE:
            raise ImportError(
                "OpenTelemetry SDK is required for OpenTelemetryTracer.\n"
                "Install it with: pip install 'toolproxy[otel]'\n"
                "or: pip install opentelemetry-sdk opentelemetry-api"
            )
        self._tracer: Any = tracer or otel_trace.get_tracer(tracer_name)
        self._run_span: Optional[Any] = None
        self._tool_spans: Dict[str, Any] = {}

    def on_run_start(self, prompt: str, model: str) -> None:
        self._run_span = self._tracer.start_span("toolproxy.agent.run")
        self._run_span.set_attribute("model", model)
        self._run_span.set_attribute("prompt", prompt[:500])

    def on_tool_call(self, step: int, tool_call: ToolCall) -> None:
        span_key = f"{step}:{tool_call.call_id or tool_call.tool_name}"
        span = self._tracer.start_span("toolproxy.tool.call")
        span.set_attribute("tool.name", tool_call.tool_name)
        span.set_attribute("tool.step", step)
        span.set_attribute("tool.arguments", str(tool_call.arguments))
        self._tool_spans[span_key] = span

    def on_tool_result(self, step: int, tool_result: ToolResult) -> None:
        span_key = f"{step}:{tool_result.call_id or tool_result.tool_name}"
        span = self._tool_spans.pop(span_key, None)
        if span is None:
            return
        span.set_attribute("tool.success", tool_result.success)
        if tool_result.output:
            span.set_attribute("tool.output", tool_result.output[:500])
        if tool_result.error:
            span.set_attribute("tool.error", tool_result.error)
            span.set_status(otel_trace.StatusCode.ERROR, tool_result.error)
        span.end()

    def on_model_output(self, step: int, text: str) -> None:
        if self._run_span:
            self._run_span.add_event(
                "model_output",
                {"step": step, "text": text[:500]},
            )

    def on_run_end(self, response: AgentResponse) -> None:
        # Close any lingering tool spans
        for span in self._tool_spans.values():
            span.end()
        self._tool_spans.clear()

        if self._run_span:
            self._run_span.set_attribute("steps_taken", response.steps_taken)
            self._run_span.set_attribute("response", response.content[:500])
            self._run_span.end()
            self._run_span = None
