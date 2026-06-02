# toolproxy

[![PyPI version](https://badge.fury.io/py/toolproxy.svg)](https://pypi.org/project/toolproxy/)
[![Python Versions](https://img.shields.io/pypi/pyversions/toolproxy.svg)](https://pypi.org/project/toolproxy/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-274%20passing-brightgreen)](https://github.com/your-org/toolproxy)

**Universal Tool-Calling Wrapper for Non-Tool-Native LLMs**

A provider-agnostic Python library that adds reliable tool/function calling to *any* LLM — even models with no native tool-calling support. One API, every model, sync and async.

```python
from toolproxy import UniversalAgent, tool

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"Sunny, 25°C in {city}"

agent = UniversalAgent(model="openrouter/mistralai/mistral-7b-instruct", tools=[get_weather])
result = agent.run("What's the weather in Chennai?")
print(result.content)  # → "The weather in Chennai is Sunny, 25°C."
```

---

## Why toolproxy?

| Problem | toolproxy's Solution |
|---|---|
| My model doesn't support function calling | **Emulated mode** — injects a structured JSON protocol into the system prompt |
| I want native tool calls when available | **Auto-detection** — switches transparently based on model capability |
| Switching providers breaks my code | **Single unified API** — same `agent.run()` for every model |
| Tool calls hit the same API repeatedly | **Result caching** — skip redundant calls, configurable TTL |
| Network blips crash my agent | **Retry with backoff** — automatic recovery from transient failures |
| I lose context between sessions | **Persistent memory** — JSON file-backed history that survives restarts |
| I want to serve my agent as an HTTP API | **FastAPI integration** — one line to expose run/stream/reset endpoints |

---

## Installation

```bash
# Core (no optional deps)
pip install toolproxy

# With FastAPI integration
pip install "toolproxy[fastapi]"

# With Anthropic adapter
pip install "toolproxy[anthropic]"

# Everything
pip install "toolproxy[full]"
```

**Requires Python 3.10+**

---

## Table of Contents

- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [Supported Models & Adapters](#supported-models--adapters)
- [Core API](#core-api)
  - [The `@tool` Decorator](#the-tool-decorator)
  - [UniversalAgent](#universalagent)
  - [run() and arun()](#run-and-arun)
  - [Streaming](#streaming)
- [v0.4 Features](#v04-features)
  - [Tool Result Caching](#tool-result-caching)
  - [Retry with Backoff](#retry-with-backoff)
  - [Persistent File Memory](#persistent-file-memory)
  - [Agent Extensions](#agent-extensions)
  - [FastAPI Integration](#fastapi-integration)
- [Memory](#memory)
- [Observability & Tracing](#observability--tracing)
- [Execution Policies](#execution-policies)
- [MCP Support](#mcp-support)
- [Async & Parallel Tools](#async--parallel-tools)
- [Environment Variables](#environment-variables)
- [Running Tests](#running-tests)
- [Publishing to PyPI](#publishing-to-pypi)

---

## Quick Start

```python
from toolproxy import UniversalAgent, tool

@tool
def search_web(query: str) -> str:
    """Search the web for recent information."""
    return f"Top result for '{query}': ..."

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression."""
    return str(eval(expression))

agent = UniversalAgent(
    model="openrouter/mistralai/mistral-7b-instruct",
    tools=[search_web, calculate],
)

result = agent.run("What is 15% of 240, and who invented Python?")
print(result.content)
print(f"Steps taken: {result.steps_taken}")
```

---

## How It Works

```
UniversalAgent.run(prompt)
    │
    ├── Planner  ──  auto-detects native vs emulated mode
    │       ├── Native   → provider tool-call API (OpenAI format)
    │       └── Emulated → structured JSON schema injected into system prompt
    │
    ├── Executor  ──  validates args, runs tool, captures errors
    │       └── (optional) ToolCache  →  skip if cached result exists
    │
    └── LoopController  ──  repeats until "final" answer or max_steps
            └── (optional) BaseTracer  →  observability hooks
```

**Emulated mode protocol** — when native tools aren't available, the model is prompted to output exactly one of:

```json
{"type": "tool_call", "tool": {"tool_name": "get_weather", "arguments": {"city": "Chennai"}}}
{"type": "final", "content": "The weather in Chennai is Sunny, 25°C."}
```

Malformed responses are automatically retried (up to `parse_retries` times, default 3) with a corrective error message.

---

## Supported Models & Adapters

| Model Prefix | Backend | Native Tools |
|---|---|---|
| `openrouter/...` | OpenRouter API | ✅ (model-dependent) |
| `ollama/...` | Local Ollama server | ❌ (emulated) |
| `anthropic/...` | Anthropic API | ✅ |
| `gemini/...` | Google Gemini | ✅ |
| `groq/...` | Groq Cloud | ✅ |
| `cohere/...` | Cohere API | ✅ |
| `azure/...` | Azure OpenAI | ✅ |
| *(no prefix)* | OpenAI | ✅ |
| `mock/...` | MockClient — no API key, for testing | configurable |

---

## Core API

### The `@tool` Decorator

Mark any Python function as a tool. Type hints generate the argument schema automatically:

```python
from toolproxy import tool

@tool
def get_stock_price(ticker: str, currency: str = "USD") -> str:
    """Get the current stock price for a ticker symbol."""
    return f"{ticker}: $182.50 {currency}"

# Async tools work too
@tool
async def fetch_data(url: str) -> str:
    """Fetch data from a URL asynchronously."""
    async with httpx.AsyncClient() as client:
        resp = await client.get(url)
        return resp.text
```

For explicit schemas:

```python
from pydantic import BaseModel
from toolproxy import tool

class SearchArgs(BaseModel):
    query: str
    max_results: int = 5

@tool(name="web_search", description="Search the web", args_schema=SearchArgs)
def web_search(query: str, max_results: int = 5) -> str:
    ...
```

### UniversalAgent

```python
from toolproxy import UniversalAgent
from toolproxy.cache import InMemoryToolCache
from toolproxy.memory import ConversationBuffer
from toolproxy.observability import PrintTracer

agent = UniversalAgent(
    model="openrouter/mistralai/mistral-7b-instruct",
    tools=[get_weather, search_web],

    # Mode: "auto" (default), "native_only", "emulated_only"
    mode="auto",

    # Max agent loop iterations
    max_steps=10,

    # API key (or set OPENROUTER_API_KEY env var)
    api_key="sk-...",

    # Custom base URL for OpenAI-compatible endpoints
    base_url="https://my-proxy.example.com/v1",

    # Multi-turn memory (v0.3+)
    memory=ConversationBuffer(),

    # Observability (v0.3+)
    tracer=PrintTracer(),

    # Tool result cache (v0.4+)
    cache=InMemoryToolCache(ttl=300),
)
```

### `run()` and `arun()`

```python
# Synchronous
result = agent.run("What is the weather in Chennai?")

# Asynchronous
result = await agent.arun("What is the weather in Chennai?")

# With options
result = agent.run(
    "Tell me about today's AI news",
    return_trace=True,           # include full tool-call trace
    max_steps=5,                 # override for this run only (v0.4)
    extra_tools=[my_new_tool],   # ad-hoc tools for this run only (v0.4)
    on_tool_call=lambda step, tc: print(f"→ Calling {tc.tool_name}"),
    on_tool_result=lambda step, tr: print(f"← Result: {tr.output}"),
    on_model_output=lambda step, text: print(f"Model: {text}"),
)

print(result.content)       # final answer
print(result.steps_taken)   # number of loop iterations
print(result.trace)         # AgentTrace (if return_trace=True)
```

### Streaming

```python
# Sync streaming
for chunk in agent.stream("Tell me about the solar system"):
    if chunk.tool_call:
        print(f"Calling: {chunk.tool_call.tool_name}")
    elif chunk.tool_result:
        print(f"Result: {chunk.tool_result.output}")
    elif chunk.delta:
        print(chunk.delta, end="", flush=True)
    elif chunk.done:
        print()  # final newline

# Async streaming
async for chunk in agent.astream("Tell me about the solar system"):
    ...
```

---

## v0.4 Features

### Tool Result Caching

Avoid redundant tool calls when the same tool is invoked with identical arguments:

```python
from toolproxy.cache import InMemoryToolCache, FileToolCache

# In-memory: fast, TTL-based, lost on restart
agent = UniversalAgent(
    model="...",
    tools=[search_web],
    cache=InMemoryToolCache(
        ttl=300,        # seconds (None = no expiry)
        max_size=512,   # max entries (LRU eviction)
    ),
)

# File-backed: survives process restarts
agent = UniversalAgent(
    model="...",
    tools=[search_web],
    cache=FileToolCache("tool_cache.json", ttl=3600),
)

# Check cache stats
stats = agent.cache.stats()
# → {"hits": 12, "misses": 3, "size": 8}

# Invalidate a specific entry
agent.cache.invalidate("search_web", {"query": "old topic"})

# Clear all cached results
agent.cache.clear()
```

**How caching works:** The `(tool_name, arguments)` pair is hashed with SHA-256. On a hit, the tool is skipped entirely and the cached string is returned as the tool result. Only successful results are cached — errors are never stored.

---

### Retry with Backoff

Automatically recover from transient failures (network drops, HTTP 429/500/503):

```python
from toolproxy.retry import RetryConfig, with_retry, awith_retry, HTTP_RETRY_CONFIG

# Custom config
config = RetryConfig(
    max_attempts=4,
    initial_delay=1.0,    # seconds before first retry
    backoff_factor=2.0,   # doubles on each retry: 1s, 2s, 4s
    max_delay=30.0,       # capped at 30 seconds
    jitter=True,          # adds ≤10% random jitter
    retryable_exceptions=(ConnectionError, TimeoutError),
)

# Wrap any callable
result = with_retry(lambda: expensive_api_call(), config=config)

# Async version
result = await awith_retry(lambda: async_api_call(), config=config)

# Pre-built config for HTTP model calls
from toolproxy.retry import HTTP_RETRY_CONFIG
result = with_retry(lambda: client.generate(messages), config=HTTP_RETRY_CONFIG)
```

---

### Persistent File Memory

Keep conversation history across process restarts:

```python
from toolproxy.memory import JsonFileMemory

agent = UniversalAgent(
    model="openrouter/mistralai/mistral-7b-instruct",
    tools=[...],
    memory=JsonFileMemory(
        "chat_history.json",
        max_messages=50,        # keep last 50 non-system messages
        preserve_system=True,   # system messages are never trimmed
    ),
)

# Turn 1 (run 1)
agent.run("My name is Alice.")

# Turn 2 (run 2, after restart) — Alice is still remembered
agent.run("What's my name?")
# → "Your name is Alice."
```

Writes are atomic (`.tmp` → rename), so history is never corrupted by a crash.

---

### Agent Extensions

Dynamically modify agents without rebuilding them:

```python
# Add a tool after construction
@tool
def translate(text: str, language: str) -> str:
    """Translate text to a language."""
    ...

agent.add_tool(translate)

# Full reset: clear memory + cache
agent.reset()

# Per-run max_steps override (restores after run)
result = agent.run("complex task", max_steps=25)

# Per-run extra tools (removed after run, even on error)
result = agent.run(
    "use the special tool",
    extra_tools=[one_off_tool],
)

# Check if a tool is registered
"translate" in agent.registry  # → True
len(agent.registry)             # → 3

# Access cache stats
agent.cache.stats()
```

---

### FastAPI Integration

Expose your agent as a production-ready HTTP service:

```python
from fastapi import FastAPI
from toolproxy import UniversalAgent, tool
from toolproxy.integrations.fastapi import create_agent_router

@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Results for {query}..."

agent = UniversalAgent(
    model="openrouter/mistralai/mistral-7b-instruct",
    tools=[search],
)

app = FastAPI(title="My Agent API")
app.include_router(
    create_agent_router(
        agent,
        api_key="my-secret-key",  # optional X-API-Key header auth
    ),
    prefix="/agent",
)
```

**Endpoints created:**

| Method | Path | Description |
|---|---|---|
| `POST` | `/agent/run` | Single-shot: `{"prompt": "..."}` → `{"content": "...", "steps_taken": N}` |
| `POST` | `/agent/stream` | SSE stream: tool events + text deltas + done event |
| `POST` | `/agent/reset` | Clear memory and cache |
| `GET` | `/agent/tools` | List registered tools with descriptions |
| `GET` | `/agent/info` | Model, mode, tool count, native support flag |

**SSE stream events:**
```json
{"type": "tool_call",   "tool": "search", "args": {"query": "AI"}}
{"type": "tool_result", "tool": "search", "output": "AI is ..."}
{"type": "delta",       "text": "Based on "}
{"type": "delta",       "text": "the search..."}
{"type": "done",        "content": "Based on the search, AI is ..."}
```

Test with curl:
```bash
curl -X POST http://localhost:8000/agent/run \
     -H "Content-Type: application/json" \
     -H "X-API-Key: my-secret-key" \
     -d '{"prompt": "What is the weather in Chennai?"}'
```

---

## Memory

Keep context across multiple `agent.run()` calls:

```python
from toolproxy.memory import (
    ConversationBuffer,    # unlimited history
    SlidingWindowMemory,   # last N messages
    TokenWindowMemory,     # fits within token budget
    JsonFileMemory,        # persistent across restarts (v0.4)
)

# Unlimited
memory = ConversationBuffer()

# Last 20 messages (keeps system messages)
memory = SlidingWindowMemory(max_messages=20)

# Within 4096 tokens (uses char/4 approximation)
memory = TokenWindowMemory(max_tokens=4096)

# Persistent JSON file
memory = JsonFileMemory("history.json", max_messages=50)

agent = UniversalAgent(model="...", tools=[...], memory=memory)

agent.run("My name is Alice.")
agent.run("What's my name?")   # remembers: "Your name is Alice."

agent.clear_memory()           # wipe history without rebuilding agent
```

---

## Observability & Tracing

```python
from toolproxy.observability import FileTracer, PrintTracer, OpenTelemetryTracer

# Print to console
agent = UniversalAgent(..., tracer=PrintTracer(prefix="[agent]"))

# Write structured JSON to a file
agent = UniversalAgent(..., tracer=FileTracer("runs.jsonl", mode="append"))

# Emit OpenTelemetry spans
from opentelemetry import trace
tracer_provider = trace.get_tracer_provider()
agent = UniversalAgent(..., tracer=OpenTelemetryTracer(tracer_provider))

# Read recorded runs from a FileTracer
tracer = FileTracer("runs.jsonl", mode="append")
runs = tracer.read_runs()
for run in runs:
    print(run["prompt"], run["steps"])
```

---

## Execution Policies

Control which tools the model is allowed to call:

```python
from toolproxy.config import ExecutionPolicy

# Allow all tools (default)
policy = ExecutionPolicy(mode="allow_all")

# Whitelist specific tools
policy = ExecutionPolicy(mode="allow_only", allowed_tools=["get_weather"])

# Require confirmation before dangerous tools
policy = ExecutionPolicy(
    mode="confirm_before",
    confirm_tools=["delete_file", "send_email"],
)

agent = UniversalAgent(
    model="...",
    tools=[...],
    execution_policy=policy,
    confirm_callback=lambda tool_name, args: input(f"Allow {tool_name}({args})? [y/N] ") == "y",
)
```

---

## MCP Support

Connect to any [Model Context Protocol](https://modelcontextprotocol.io) server and use its tools:

```python
import asyncio
from toolproxy import UniversalAgent
from toolproxy.mcp import MCPToolset

async def main():
    # Discover tools from an MCP server
    toolset = await MCPToolset.from_server("http://localhost:3000")
    print(f"Discovered {len(toolset)} tools: {[t.name for t in toolset.tools]}")

    agent = UniversalAgent(
        model="openrouter/mistralai/mistral-7b-instruct",
    )
    toolset.register_into(agent.registry)

    result = await agent.arun("Use the MCP tools to answer my question.")
    print(result.content)

asyncio.run(main())
```

---

## Async & Parallel Tools

toolproxy fully supports async — including parallel tool dispatch:

```python
import asyncio
from toolproxy import UniversalAgent, tool

@tool
async def fetch_page(url: str) -> str:
    """Fetch a webpage asynchronously."""
    async with httpx.AsyncClient() as c:
        return (await c.get(url)).text

agent = UniversalAgent(
    model="openrouter/mistralai/mistral-7b-instruct",
    tools=[fetch_page],
)

# When the model requests multiple tools at once (native mode),
# they are dispatched concurrently via asyncio.gather
result = await agent.arun("Fetch the homepages of openai.com and anthropic.com")
```

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `OPENROUTER_API_KEY` | API key for OpenRouter | — |
| `OPENAI_API_KEY` | API key for OpenAI | — |
| `ANTHROPIC_API_KEY` | API key for Anthropic | — |
| `GEMINI_API_KEY` | API key for Google Gemini | — |
| `GROQ_API_KEY` | API key for Groq | — |
| `COHERE_API_KEY` | API key for Cohere | — |
| `AZURE_OPENAI_API_KEY` | API key for Azure OpenAI | — |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL | — |
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | Ollama model name | `llama3` |

---

## Project Structure

```
src/toolproxy/
  __init__.py          # Public API — all exports
  agent.py             # UniversalAgent
  llm_client.py        # LLMClient + provider adapters
  tools.py             # @tool decorator + ToolRegistry
  schemas.py           # Pydantic schemas (Message, ToolCall, …)
  planner.py           # Prompt building + response parsing
  executor.py          # Tool execution + policy enforcement + cache
  loop.py              # LoopController (orchestration)
  cache.py             # InMemoryToolCache, FileToolCache      [v0.4]
  retry.py             # RetryConfig, with_retry, awith_retry  [v0.4]
  memory.py            # ConversationBuffer, SlidingWindow, TokenWindow, JsonFileMemory
  config.py            # AgentConfig, ExecutionPolicy, capability map
  exceptions.py        # Typed exception hierarchy
  mcp.py               # MCPClient, MCPToolset                 [v0.3]
  observability/       # BaseTracer, FileTracer, PrintTracer, OTelTracer
  integrations/
    fastapi.py         # create_agent_router()                 [v0.4]

examples/
  basic_chat.py
  openrouter_tools.py
  local_ollama.py
  caching_demo.py      # [v0.4]
  persistent_memory.py # [v0.4]
  fastapi_agent.py     # [v0.4]

tests/
  test_agent_basic.py
  test_emulated_mode.py
  test_native_mode.py
  test_error_handling.py
  test_tool_registry.py
  test_memory.py
  test_observability.py
  test_mcp.py
  test_executor.py
  test_streaming.py
  test_cache.py        # [v0.4]
  test_retry.py        # [v0.4]
  test_file_memory.py  # [v0.4]
  test_agent_extensions.py # [v0.4]
  test_fastapi.py      # [v0.4]
```

---

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run a specific test file
pytest tests/test_cache.py -v

# Run with coverage
pytest tests/ --cov=toolproxy --cov-report=term-missing
```

All tests use `MockClient` — **no API keys required**.

---

## Optional Dependencies

| Extra | Installs | Enables |
|---|---|---|
| `pip install toolproxy[anthropic]` | `anthropic` | Anthropic Claude adapter |
| `pip install toolproxy[fastapi]` | `fastapi`, `httpx` | FastAPI router integration |
| `pip install toolproxy[otel]` | `opentelemetry-sdk` | OpenTelemetry tracing |
| `pip install toolproxy[full]` | All of the above | Everything |

---

## Publishing to PyPI

```bash
# 1. Install build tools
pip install build twine

# 2. Build wheel + sdist
python -m build

# 3. Verify the distribution
twine check dist/*

# 4. Upload to TestPyPI first (recommended)
twine upload --repository testpypi dist/*

# 5. Upload to PyPI
twine upload dist/*
```

---

## Changelog

### v0.4.0
- 🆕 **Tool result caching** — `InMemoryToolCache`, `FileToolCache` with TTL and LRU eviction
- 🆕 **Retry with exponential backoff** — `RetryConfig`, `with_retry`, `awith_retry`, `HTTP_RETRY_CONFIG`
- 🆕 **Persistent memory** — `JsonFileMemory` with atomic writes and trimming
- 🆕 **Agent extensions** — `add_tool()`, `reset()`, per-run `max_steps` and `extra_tools`
- 🆕 **FastAPI integration** — `create_agent_router()` with SSE streaming and API key auth
- 📈 Test suite: 172 → 274 passing tests

### v0.3.0
- Multi-turn conversation memory (`ConversationBuffer`, `SlidingWindowMemory`, `TokenWindowMemory`)
- Structured observability (`FileTracer`, `PrintTracer`, `OpenTelemetryTracer`)
- Model Context Protocol (MCP) client and toolset integration
- New adapters: Anthropic, Gemini, Groq, Cohere, Azure OpenAI
- Async streaming (`agent.stream()`, `agent.astream()`)

### v0.2.0
- Async support (`arun()`, async tool execution with `asyncio.gather`)
- Execution policies (`allow_all`, `allow_only`, `confirm_before`)
- Streaming events (`StreamChunk`)
- `probe_tool_support()` async utility

### v0.1.0
- Initial release: `UniversalAgent`, `@tool`, emulated + native modes
- OpenRouter, OpenAI, Ollama backends
- `ConversationBuffer` memory, `AgentTrace`

---

## License

MIT — see [LICENSE](LICENSE).
