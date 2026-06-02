# Universal Tool-Calling Wrapper for Non-Tool-Native LLMs

## 1. Problem Statement

Many LLM providers (including OpenRouter) expose models that **do not support native tool/function calling**, or support it only partially/unreliably (e.g., free tiers, older checkpoints, or models proxied through generic completion APIs). Developers who want to build agents or assistants with tools (search, DB, code execution, etc.) currently need to:[^1][^2][^3]

- Either choose only models with first-class tool calling.
- Or implement ad-hoc prompt engineering and brittle parsing to coerce models into emitting tool calls.

This creates several problems:

- **Capability lock-in**: users are forced to pick specific tool-capable models instead of choosing the best model for their use case (domain, price, latency).
- **Inconsistent behavior** across providers and models; agent frameworks may work for one model and silently fail for another.[^4][^1]
- **Reimplementation overhead**: every app re-creates the same planning/execution loop and schema validation.

We want a reusable, provider-agnostic solution that lets developers say:

> “Give me any model (OpenRouter, local, cloud). If it speaks tools natively, use that. If not, emulate tool usage safely through structured planning and execution.”

## 2. Concept: Universal Tool-Calling Compatibility Layer

The product is a **universal tool-calling wrapper** that sits between the developer and the underlying LLM provider.

Core idea:

- Provide a single `Agent`/`Client` API that:
  - Detects whether the underlying model supports native tool/function calling.
  - Uses native tool calls when available.
  - Falls back to a **structured-output planning protocol** when tools are not supported.
- The caller always interacts with the same API, regardless of the underlying model’s capabilities.

This is conceptually similar to:

- LiteLLM abstracting many providers under one interface, including function calling.[^1][^4]
- Instructor enforcing structured outputs across providers using Pydantic schemas.[^5][^6]

But here the focus is specifically on **tool orchestration for non-tool-native models**.

## 3. Target Users and Use Cases

### 3.1 Target Users

- **Indie devs / small teams** using OpenRouter or local LLMs (Ollama, LM Studio) who want tool-using agents without being constrained to a few tool-aware models.
- **Framework authors** who want a plugin to add “universal tools” behavior to their own agents.
- **Hackathon / research projects** where quickly wiring any model with tools is more important than perfect reliability.

### 3.2 Primary Use Cases

- Chatbot that can call:
  - Web search
  - Vector DB (RAG)
  - Local file system tools
  even if the chosen model has no function-calling API.
- CLI assistant that can:
  - Inspect git repo
  - Run shell commands
  - Summarize logs
  using cheap OpenRouter models.
- Experimental agents that switch models dynamically (e.g., router choosing a cheap model most of the time, but all using the same tool layer).

## 4. Non-Goals and Constraints

- **Non-goal**: achieving the same reliability as models trained for function calling. This is a compatibility layer, not a perfect substitute.
- **Non-goal**: implementing full MCP (Model Context Protocol). MCP can be integrated later as one type of tool backend, but the core product is simpler.
- **Constraint**: must not require provider-specific hacks; should treat the model as a text-in / text-out black box with optional tool metadata.

## 5. High-Level Architecture

### 5.1 Main Components

1. **Model Adapter Layer**
   - Wraps different backends (OpenRouter, OpenAI-style APIs, local HTTP servers) behind a common `LLMClient` interface.
   - Responsible for:
     - Sending prompts and returning raw model responses.
     - Advertising capabilities (supports native tools? structured outputs?).[^4][^1]

2. **Tool Registry**
   - Stores metadata about tools defined by the user.
   - Responsible for:
     - Registration of Python callables/APIs as tools.
     - Generating machine-readable schemas (Pydantic models / JSON Schema).

3. **Planner**
   - Core logic that decides how to interpret model outputs and when to call tools.
   - Two modes:
     - **Native mode**: use provider’s tool calling / function calling if supported.
     - **Emulated mode**: ask the model to output a structured “Action” object which indicates tool selection and arguments.

4. **Executor**
   - Responsible for:
     - Validating parsed tool calls against schemas.
     - Executing tools with validated arguments.
     - Handling errors, timeouts, and retries.

5. **Loop Controller**
   - Orchestrates iterations:
     - Send initial user message.
     - Parse model response (native tool calls or emulated `Action`).
     - Execute tools.
     - Feed results back to model.
     - Stop when a `final_answer` is produced or max steps reached.

6. **Developer-Facing Agent API**
   - A simple, ergonomic API exposed as the main interface, e.g.:
     - `UniversalAgent.run(messages, tools=[...])`
     - Optional streaming / callbacks.

### 5.2 Data Flow Overview

1. Developer creates an agent instance with:
   - Model configuration (e.g., `openrouter/model-name`).
   - Tool definitions (Python functions, endpoints).

2. Developer calls `agent.run(conversation)`.

3. Agent detects model capability via adapter, then:
   - **If native tools**: use provider’s tool-calling format.
   - **If non-native tools**: switch to emulated mode.

4. In either mode, the Loop Controller repeatedly:
   - Collects messages + tool results.
   - Calls the model.
   - Interprets model output into either:
     - `ToolCall`(s) to execute, or
     - `FinalAnswer`.

5. Returns final answer plus optional trace (used tools, arguments, intermediate outputs).

## 6. Detailed Module Design

### 6.1 Model Adapter Layer

**Goals**: abstract over providers; expose a minimal, stable interface.

Interface sketch:

- `LLMClient` (abstract):
  - `generate(messages: List[Message], tools: Optional[ToolMetadata]) -> ModelResponse`
  - `supports_native_tools() -> bool`

**Implementations**:

- `OpenRouterClient`
  - Implements `generate` using OpenRouter API.
  - Can read model capabilities from config or heuristics.[^3]
- `OpenAIClient`, `OllamaClient`, etc. (future).

The `ModelResponse` type should be provider-agnostic and cover:

- Raw text output.
- Optional structured tool call info (if provider supports it).

### 6.2 Tool Registry and Schemas

Tools are represented by:

- A Python callable.
- A Pydantic model describing its input arguments.
- Metadata for the LLM:
  - `name`
  - `description`
  - `parameters` schema.

This is similar to OpenAI function tool definitions and how Instructor/other structured-output libs describe schemas.[^6][^5]

Example:

```python
class SearchArgs(BaseModel):
    query: str
    top_k: int = 5

@tool(name="search_web", args_schema=SearchArgs, description="Search the web for recent information")
def search_web_tool(args: SearchArgs) -> str:
    ...
```

Registry responsibilities:

- Validate uniqueness of tool names.
- Expose `list_tools()` for the planner / adapter.
- Generate JSON Schema for prompt / provider.

### 6.3 Pydantic Action Schema (Emulated Mode)

When the model does not support tools, we use a **single Action schema** that the LLM must emit.

Core schema (conceptual):

```python
class ToolCall(BaseModel):
    tool_name: str
    arguments: Dict[str, Any]

class FinalAnswer(BaseModel):
    type: Literal["final"]
    content: str

class Action(BaseModel):
    type: Literal["tool_call", "final"]
    tool: Optional[ToolCall] = None
    content: Optional[str] = None
```

You can extend this later with:

- `multiple_tool_calls: List[ToolCall]` for parallelism.
- `confidence: float`.
- `reasoning: str` for tool selection rationale.

The prompt instructs the model:

- To **always** output valid JSON matching this schema.
- To choose `type="tool_call"` when it needs external information.
- To choose `type="final"` when ready to answer.

Validation (e.g., via Instructor) enforces that the raw model output conforms to `Action`. If validation fails, you retry with an error message. Structured-output libs already provide this retry pattern.[^7][^5][^6]

### 6.4 Planner

The planner coordinates between model, registry, and executor.

Responsibilities:

- Construct system + tool description prompts.
- Select native vs emulated mode.
- Parse `ModelResponse` into either:
  - Native tool call objects, or
  - `Action` instances.

In **native mode**:

- Rely on provider’s tool call format, convert to internal `ToolCall` objects.

In **emulated mode**:

- Use structured-output for the `Action` schema.
- Enforce schema validity and handle malformed responses gracefully.

### 6.5 Executor

Executor receives `ToolCall` objects:

- Validate tool name exists in registry.
- Validate `arguments` via the tool’s Pydantic schema.
- Execute the Python callable (or HTTP call) with validated arguments.
- Return either:
  - Success: a string / JSON-serializable result to feed back to model.
  - Failure: an error object / message for the model.

Security considerations:

- Provide an execution policy:
  - `allow_all`
  - `allow_only([...])`
  - `confirm_before("dangerous_tool")` (for interactive environments).

### 6.6 Loop Controller

Core loop (simplified):

1. Initialize conversation with system and user messages.
2. For `step` in `1..max_steps`:
   - Call planner to get either `FinalAnswer` or `ToolCall`.
   - If `FinalAnswer`: return.
   - If `ToolCall`:
     - Execute tool via executor.
     - Append a `tool_result` message to conversation.
3. If max_steps exceeded, return best-effort answer with a warning.

Optionally expose streaming via callbacks:

- `on_tool_call`
- `on_tool_result`
- `on_model_output`

## 7. Developer-Facing API Design

### 7.1 Basic Usage

Python-centric API sketch:

```python
from universal_agent import UniversalAgent, tool

@tool
def get_weather(city: str) -> str:
    ...

agent = UniversalAgent(
    model="openrouter/your-model",
    tools=[get_weather],
)

answer = agent.run("What is the weather in Chennai today?")
print(answer.content)
```

The same code should work whether the model supports tools or not.

### 7.2 Advanced Options

- `mode="auto" | "native_only" | "emulated_only"`
- `max_steps`
- `execution_policy`
- `return_trace=True` to debug tool calls.

Example with trace:

```python
result = agent.run("Summarize latest AI security news", return_trace=True)
print(result.content)
for call in result.trace.tool_calls:
    print(call.tool_name, call.arguments)
```

## 8. Project Structure

Proposed repository layout (Python package):

```
universal-agent/
  pyproject.toml or setup.py
  README.md
  src/
    universal_agent/
      __init__.py
      agent.py          # UniversalAgent class
      llm_client.py     # LLMClient + adapters (OpenRouterClient, etc.)
      tools.py          # @tool decorator, registry implementation
      schemas.py        # Pydantic schemas (Action, ToolCall, FinalAnswer)
      planner.py        # Planner logic
      executor.py       # Tool execution layer
      loop.py           # Loop controller
      exceptions.py
      config.py
  examples/
    basic_chat.py
    openrouter_tools.py
    local_ollama.py
  tests/
    test_agent_basic.py
    test_emulated_mode.py
    test_native_mode.py
    test_error_handling.py
```

## 9. External Dependencies

Recommended initial stack:

- **Pydantic** for schemas and validation.
- **httpx** or **requests** for HTTP to OpenRouter and other providers.
- Optionally **Instructor** or similar for structured-output enforcement (could be optional dep).[^5][^6]

## 10. MVP Scope

For a first version, keep it tight:

- Support OpenRouter via a single `OpenRouterClient`.
- Support:
  - One tool per step.
  - Single `Action` schema (no parallel calls yet).
- Provide:
  - Basic `@tool` decorator.
  - Basic `UniversalAgent.run()`.
- Implement only `mode="auto"` with simple capability detection:
  - A configuration map of which models support tools.

## 11. Roadmap Ideas

- Add more adapters (OpenAI, local HTTP server, Ollama, etc.).
- Add parallel tool calls (multiple tools in one step where model suggests a list of actions).
- Add richer planning (e.g., multi-step plans generated first, then tools executed according to plan).
- Integrate MCP as a backend type so tools can be remote MCP servers.
- Provide framework integrations (FastAPI, LangChain, semantic-kernel connectors).[^8][^9]

## 12. Differentiation vs Existing Libraries

- LiteLLM focuses on **unifying provider APIs**, including native function calling, but does not aim to emulate tool calling for non-tool-aware models by default.[^1][^4]
- Instructor focuses on **structured outputs** and can be used as part of the emulated mode, but does not provide a full tool orchestration loop out of the box.[^6][^5]
- Your library would: 
  - Combine provider abstraction + structured planning + tool orchestration.
  - Explicitly target the gap of models without tool APIs, especially in ecosystems like OpenRouter where tool support is uneven.[^2][^3]

This makes the project appealing as a drop-in “compatibility layer” for devs who want tool-using agents but don’t want to be constrained by model capabilities.

---

## References

1. [Function Calling - liteLLM](https://docs.litellm.ai/docs/completion/function_call) - Checking if a model supports function calling

2. [OpenRouter free tier models fail with tool use when](https://github.com/block/goose/issues/3054) - Description When using OpenRouter models with the :free suffix (e.g., deepseek/deepseek-r1-0528:free...

3. [Tool & Function Calling | Use Tools with OpenRouter](https://openrouter.ai/docs/guides/features/tool-calling) - Use tools (or functions) in your prompts with OpenRouter. Learn how to use tools with OpenAI, Anthro...

4. [Function Calling | liteLLM](https://litellm.vercel.app/docs/completion/function_call) - Checking if a model supports function calling

5. [Instructor - Multi-Language Library for Structured LLM Outputs ...](https://python.useinstructor.com) - Instructor is a Python library that extracts structured, validated data from Large Language Models (...

6. [Why Instructor is the Best Library for Structured LLM Outputs](https://python.useinstructor.com/blog/2024/03/05/zero-cost-abstractions/) - The Instructor library shines - it allows you to easily map LLM outputs to structured data using Pyt...

7. [The best library for structured LLM output - Paul Simmering](https://simmering.dev/blog/structured_output/) - There are several Python libraries that help with this. In this article, I compare ten libraries in ...

8. [Integrating Model Context Protocol Tools with Semantic Kernel](https://devblogs.microsoft.com/agent-framework/integrating-model-context-protocol-tools-with-semantic-kernel-a-step-by-step-guide/) - This post describes how to use Model Context Protocol tools with Semantic Kernel. Model Context Prot...

9. [Why Adopt MCP for AI Agents...](https://getstream.io/blog/mcp-llms-agents/) - Create AI apps with Python and Typescript frameworks that leverage MCP servers to provide context to...

