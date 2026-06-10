"""
toolproxy — Universal Tool-Calling Wrapper for Non-Tool-Native LLMs.

Public API:
    UniversalAgent  — main agent class
    tool            — decorator to mark callables as tools
    ToolRegistry    — registry for managing tools
    AgentResponse   — returned by UniversalAgent.run() / arun()
    AgentTrace      — full debug trace
    Message         — conversation message
    ToolCall        — a single tool invocation
    ToolResult      — outcome of a tool execution
    Action          — emulated-mode structured output
    StreamChunk     — (v0.2) streaming event from agent.stream()

Memory (v0.3):
    BaseMemory, ConversationBuffer, SlidingWindowMemory, TokenWindowMemory

Memory persistent (v0.4):
    JsonFileMemory

Memory persistent + queryable (v0.5):
    SqliteMemory

Observability (v0.3):
    BaseTracer, FileTracer, PrintTracer, OpenTelemetryTracer

Adapters (v0.3):
    AnthropicClient, GeminiClient, AzureOpenAIClient, GroqClient, CohereClient

MCP (v0.3):
    MCPToolset, MCPClient, MCPToolInfo

Caching (v0.4):
    ToolCache, InMemoryToolCache, FileToolCache

Retry (v0.4):
    RetryConfig, with_retry, awith_retry, HTTP_RETRY_CONFIG

Structured output (v0.5):
    StructuredOutputAgent, StructuredAgentResponse

Utilities:
    probe_tool_support — (v0.2) async helper to detect native tool support

Exceptions:
    UniversalAgentError
    ToolNotFoundError
    ToolExecutionError
    MaxStepsExceededError
    SchemaValidationError
    ModelError
    ExecutionPolicyError
    ToolTimeoutError      — (v0.5)
    StructuredOutputError — (v0.5)
"""
from .agent import UniversalAgent
from .config import AgentConfig, ExecutionPolicy, probe_tool_support
from .exceptions import (
    BudgetExceededError,
    ExecutionPolicyError,
    MaxStepsExceededError,
    ModelError,
    RepeatedToolCallError,
    SchemaValidationError,
    StructuredOutputError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolTimeoutError,
    UniversalAgentError,
)
from .llm_client import (
    LLMClient,
    MockClient,
    ModelResponse,
    OllamaClient,
    OpenAIClient,
    OpenRouterClient,
    get_client,
)
from .schemas import (
    Action,
    AgentResponse,
    AgentTrace,
    Message,
    StreamChunk,
    StructuredAgentResponse,
    ToolCall,
    ToolResult,
    TraceEntry,
    Usage,
)
from .tools import ToolDefinition, ToolRegistry, tool

# v0.3 — Memory
from .memory import BaseMemory, ConversationBuffer, SlidingWindowMemory, TokenWindowMemory

# v0.3 — Observability
from .observability import BaseTracer, FileTracer, PrintTracer, OpenTelemetryTracer

# v0.3 — Adapters (lazy imports — no hard deps until used)
from .adapters import (
    AnthropicClient,
    GeminiClient,
    AzureOpenAIClient,
    GroqClient,
    CohereClient,
)

# v0.3 — MCP
from .mcp import MCPClient, MCPToolInfo, MCPToolset

# v0.4 — Caching
from .cache import FileToolCache, InMemoryToolCache, ToolCache

# v0.4 — Retry
from .retry import HTTP_RETRY_CONFIG, RetryConfig, awith_retry, with_retry

# v0.4 — Persistent memory
from .memory import JsonFileMemory

# v0.5 — SQLite memory
from .memory import SqliteMemory

# v0.5 — Structured output
from .structured import StructuredOutputAgent

# v0.6 — Reliability guardrails
from .guardrails import CallSignatureCounter, UsageTracker, approx_tokens, repair_arguments

__all__ = [
    # Main API
    "UniversalAgent",
    "tool",
    "ToolRegistry",
    "ToolDefinition",
    # Config
    "AgentConfig",
    "ExecutionPolicy",
    "probe_tool_support",
    # Schemas
    "Action",
    "AgentResponse",
    "AgentTrace",
    "Message",
    "StreamChunk",
    "ToolCall",
    "ToolResult",
    "TraceEntry",
    "Usage",
    # Core clients
    "LLMClient",
    "ModelResponse",
    "OpenRouterClient",
    "OpenAIClient",
    "OllamaClient",
    "MockClient",
    "get_client",
    # v0.3 Adapters
    "AnthropicClient",
    "GeminiClient",
    "AzureOpenAIClient",
    "GroqClient",
    "CohereClient",
    # v0.3 Memory
    "BaseMemory",
    "ConversationBuffer",
    "SlidingWindowMemory",
    "TokenWindowMemory",
    # v0.3 Observability
    "BaseTracer",
    "FileTracer",
    "PrintTracer",
    "OpenTelemetryTracer",
    # v0.3 MCP
    "MCPClient",
    "MCPToolInfo",
    "MCPToolset",
    # v0.4 Caching
    "ToolCache",
    "InMemoryToolCache",
    "FileToolCache",
    # v0.4 Retry
    "RetryConfig",
    "with_retry",
    "awith_retry",
    "HTTP_RETRY_CONFIG",
    # v0.4 Persistent Memory
    "JsonFileMemory",
    # v0.5 SQLite Memory
    "SqliteMemory",
    # v0.5 Structured Output
    "StructuredOutputAgent",
    "StructuredAgentResponse",
    # v0.6 Reliability guardrails
    "repair_arguments",
    "UsageTracker",
    "CallSignatureCounter",
    "approx_tokens",
    # Exceptions
    "UniversalAgentError",
    "ToolNotFoundError",
    "ToolExecutionError",
    "MaxStepsExceededError",
    "SchemaValidationError",
    "ModelError",
    "ExecutionPolicyError",
    "ToolTimeoutError",
    "StructuredOutputError",
    "BudgetExceededError",
    "RepeatedToolCallError",
]

__version__ = "0.6.0"
