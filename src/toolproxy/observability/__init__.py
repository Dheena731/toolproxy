"""
toolproxy.observability — pluggable tracing for agent runs.

Built-in tracers:
    FileTracer    — writes a structured JSON log to a file.
    PrintTracer   — prints events to stdout (great for debugging).
    OpenTelemetryTracer — emits OpenTelemetry spans (requires opentelemetry-sdk).

Usage::

    from toolproxy.observability import FileTracer

    agent = UniversalAgent(
        model="openrouter/mistral-7b",
        tools=[...],
        tracer=FileTracer("run_trace.json"),
    )
"""
from .base import BaseTracer
from .file import FileTracer
from .print_tracer import PrintTracer
from .otel import OpenTelemetryTracer

__all__ = ["BaseTracer", "FileTracer", "PrintTracer", "OpenTelemetryTracer"]
