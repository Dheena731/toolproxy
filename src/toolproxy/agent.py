"""
UniversalAgent — the main developer-facing API for toolproxy.

v0.5 additions:
  - ``allow_parallel_emulated`` — let non-native models request multiple tools per step.
  - ``tool_timeout`` — cancel tool calls that run too long.
  - ``max_concurrency`` — cap parallel async tool executions.
  - ``agent.chat()`` — interactive terminal REPL.

v0.4 additions:
  - ``cache`` parameter for tool result caching (InMemoryToolCache/FileToolCache).
  - ``agent.add_tool(fn)`` — dynamically register tools after construction.
  - ``agent.reset()`` — clear memory and cache in one call.
  - Per-run overrides: ``agent.run(prompt, max_steps=N, extra_tools=[...])`.

v0.3 additions:
  - ``memory`` parameter for multi-turn conversation memory.
  - ``tracer`` parameter for structured observability.

Usage::

    from toolproxy import UniversalAgent, tool
    from toolproxy.memory import ConversationBuffer
    from toolproxy.observability import FileTracer

    @tool
    def get_weather(city: str) -> str:
        \"\"\"Get the current weather for a city.\"\"\"
        return f"Sunny, 25°C in {city}"

    agent = UniversalAgent(
        model="openrouter/mistralai/mistral-7b-instruct",
        tools=[get_weather],
        memory=ConversationBuffer(),         # remember across turns
        tracer=FileTracer("run_trace.json"), # write JSON trace
    )

    # Turn 1
    result = agent.run("What is the weather in Chennai?")
    print(result.content)

    # Turn 2 — agent remembers the previous conversation
    result = agent.run("And what about London?")
    print(result.content)

    # Async
    result = await agent.arun("...")

    # Streaming
    async for chunk in agent.stream("..."):
        if chunk.done: break
        print(chunk.delta, end="", flush=True)
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, List, Literal, Optional, Union

from .config import AgentConfig, ExecutionPolicy
from .executor import Executor
from .llm_client import LLMClient, get_client
from .loop import LoopController
from .planner import Planner
from .schemas import AgentResponse, Message, StreamChunk
from .tools import ToolRegistry

if TYPE_CHECKING:
    from .cache import ToolCache
    from .memory import BaseMemory
    from .observability.base import BaseTracer


class UniversalAgent:
    """
    Universal tool-calling wrapper that works with any LLM provider.

    Automatically detects whether the underlying model supports native tool
    calling and falls back to structured-output emulation when it does not.

    Parameters
    ----------
    model : str
        Model identifier. Prefix with:
        - ``openrouter/`` for OpenRouter models.
        - ``ollama/`` for local Ollama models.
        - ``anthropic/`` for Claude models (needs ``anthropic`` pkg).
        - ``gemini/`` for Gemini models (Google's OpenAI-compat API).
        - ``groq/`` for Groq models.
        - ``cohere/`` for Cohere Command R+ models.
        - ``azure/`` for Azure OpenAI (needs ``AZURE_OPENAI_ENDPOINT``).
        - ``mock/`` for unit tests.
        - No prefix for direct OpenAI-compatible endpoints.
    tools : list
        List of @tool-decorated callables or ToolDefinition objects.
    mode : "auto" | "native_only" | "emulated_only"
        Override capability detection. Defaults to "auto".
    max_steps : int
        Maximum loop iterations before raising MaxStepsExceededError.
    api_key : str, optional
        API key. Falls back to provider-specific environment variables.
    base_url : str, optional
        Override the provider base URL.
    execution_policy : ExecutionPolicy, optional
        Controls which tools may be called.
    client : LLMClient, optional
        Inject a pre-built LLMClient (useful for testing).
    memory : BaseMemory, optional
        Conversation memory for multi-turn interactions.
    tracer : BaseTracer, optional
        Observability tracer (FileTracer, PrintTracer, OpenTelemetryTracer…).
    repair_arguments : bool
        (v0.6) Auto-repair malformed tool arguments before validation —
        fuzzy key matching, JSON-string unwrapping, and scalar coercion.
    max_tool_calls : int, optional
        (v0.6) Raise ``BudgetExceededError`` after this many tool calls in a
        single run. Guards against runaway cost/latency.
    token_budget : int, optional
        (v0.6) Raise ``BudgetExceededError`` once approximate token usage
        (model output + tool results) exceeds this ceiling in a single run.
    max_repeated_calls : int, optional
        (v0.6) Raise ``RepeatedToolCallError`` when the same tool is called
        with identical arguments this many times — breaks tool-call loops.
    """

    def __init__(
        self,
        model: str,
        tools: Optional[List[Any]] = None,
        mode: Literal["auto", "native_only", "emulated_only"] = "auto",
        max_steps: int = 10,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        execution_policy: Optional[ExecutionPolicy] = None,
        client: Optional[LLMClient] = None,
        memory: Optional["BaseMemory"] = None,
        tracer: Optional["BaseTracer"] = None,
        cache: Optional["ToolCache"] = None,
        # v0.5 params
        tool_timeout: Optional[float] = None,
        max_concurrency: Optional[int] = None,
        allow_parallel_emulated: bool = True,
        # v0.6 reliability guardrails
        repair_arguments: bool = False,
        max_tool_calls: Optional[int] = None,
        token_budget: Optional[int] = None,
        max_repeated_calls: Optional[int] = None,
    ) -> None:
        self._config = AgentConfig(
            model=model,
            api_key=api_key,
            base_url=base_url,
            mode=mode,
            max_steps=max_steps,
            execution_policy=execution_policy or ExecutionPolicy(),
        )

        self._memory = memory
        self._tracer = tracer
        self._cache = cache

        # Build or use provided LLM client
        self._client: LLMClient = client or get_client(
            model=model,
            api_key=api_key,
            base_url=base_url,
        )

        # Build tool registry
        self._registry = ToolRegistry()
        for t in (tools or []):
            self._registry.register(t)

        # Build planner, executor, loop controller
        self._planner = Planner(
            client=self._client,
            registry=self._registry,
            mode=mode,
            parse_retries=self._config.parse_retries,
            allow_parallel_emulated=allow_parallel_emulated,
        )
        self._executor = Executor(
            registry=self._registry,
            policy=execution_policy,
            cache=cache,
            tool_timeout=tool_timeout,
            max_concurrency=max_concurrency,
            repair_arguments=repair_arguments,
        )
        self._loop = LoopController(
            planner=self._planner,
            executor=self._executor,
            max_steps=max_steps,
            tracer=tracer,
            max_tool_calls=max_tool_calls,
            token_budget=token_budget,
            max_repeated_calls=max_repeated_calls,
        )

    # ------------------------------------------------------------------
    # Memory helpers
    # ------------------------------------------------------------------

    def _load_memory(self, messages: List[Message]) -> List[Message]:
        """Prepend memory history to *messages* if memory is configured."""
        if self._memory is None:
            return messages
        history = self._memory.load()
        # Avoid duplicating system messages
        if history and messages and history[0].role == "system" and messages[0].role == "system":
            history = history[1:]
        return history + messages

    def _save_memory(self, new_user_messages: List[Message], response: AgentResponse) -> None:
        """Save the round-trip conversation to memory (accumulates across turns)."""
        if self._memory is None:
            return
        # Load existing history, then append the new user messages + assistant reply
        existing = self._memory.load()

        # Avoid re-appending messages already in memory (from _load_memory prepend)
        # Only the *new* user messages in this turn need to be added
        new_turn = list(new_user_messages) + [
            Message(role="assistant", content=response.content)
        ]
        self._memory.save(existing + new_turn)

    # ------------------------------------------------------------------
    # Synchronous API (backwards-compatible)
    # ------------------------------------------------------------------

    def run(
        self,
        prompt_or_messages: Union[str, List[Message]],
        return_trace: bool = False,
        on_tool_call: Optional[Callable] = None,
        on_tool_result: Optional[Callable] = None,
        on_model_output: Optional[Callable] = None,
        max_steps: Optional[int] = None,
        extra_tools: Optional[List[Any]] = None,
    ) -> AgentResponse:
        """
        Run the agent on *prompt_or_messages* and return an AgentResponse.

        If a ``memory`` was provided at construction, history is loaded
        before the run and saved afterwards.

        Parameters
        ----------
        prompt_or_messages :
            Either a plain string (treated as a user message) or a list of
            Message objects representing an existing conversation.
        return_trace :
            If True, the returned AgentResponse will include a full trace
            of all tool calls and results.
        on_tool_call / on_tool_result / on_model_output :
            Optional callbacks fired at each step.
        max_steps :
            Override the agent's default max_steps for this run only.
        extra_tools :
            Additional tools to register just for this run (temporary;
            removed from the registry after the run completes).
        """
        # Register per-run extra tools temporarily
        temp_tool_names: List[str] = []
        if extra_tools:
            for t in extra_tools:
                from .tools import ToolDefinition
                if isinstance(t, ToolDefinition):
                    self._registry.register(t)
                    temp_tool_names.append(t.name)
                elif hasattr(t, "_tool_definition"):
                    td = t._tool_definition
                    self._registry.register(td)
                    temp_tool_names.append(td.name)

        effective_max_steps = max_steps if max_steps is not None else self._config.max_steps
        original_max_steps = self._loop._max_steps
        self._loop._max_steps = effective_max_steps

        try:
            if isinstance(prompt_or_messages, str):
                raw_messages: List[Message] = [Message(role="user", content=prompt_or_messages)]
                prompt_str = prompt_or_messages
            else:
                raw_messages = list(prompt_or_messages)
                prompt_str = " ".join(m.content for m in raw_messages if m.role == "user")[:200]

            messages = self._load_memory(raw_messages)
            self._loop._return_trace = return_trace

            response = self._loop.run(
                messages=messages,
                prompt=prompt_str,
                model=self._config.model,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
                on_model_output=on_model_output,
            )

            self._save_memory(raw_messages, response)
            return response
        finally:
            # Restore max_steps
            self._loop._max_steps = original_max_steps
            # Remove temporary tools
            for name in temp_tool_names:
                self._registry._tools.pop(name, None)

    # ------------------------------------------------------------------
    # Async API (v0.2+)
    # ------------------------------------------------------------------

    async def arun(
        self,
        prompt_or_messages: Union[str, List[Message]],
        return_trace: bool = False,
        on_tool_call: Optional[Callable] = None,
        on_tool_result: Optional[Callable] = None,
        on_model_output: Optional[Callable] = None,
        max_steps: Optional[int] = None,
        extra_tools: Optional[List[Any]] = None,
    ) -> AgentResponse:
        """
        Async version of ``run``.

        Uses non-blocking I/O and dispatches parallel tool calls when the
        model requests them. Memory and tracer are both supported.

        Parameters
        ----------
        max_steps :
            Override the agent's default max_steps for this run only.
        extra_tools :
            Additional tools to register just for this run.
        """
        # Register per-run extra tools temporarily
        temp_tool_names: List[str] = []
        if extra_tools:
            for t in extra_tools:
                from .tools import ToolDefinition
                if isinstance(t, ToolDefinition):
                    self._registry.register(t)
                    temp_tool_names.append(t.name)
                elif hasattr(t, "_tool_definition"):
                    td = t._tool_definition
                    self._registry.register(td)
                    temp_tool_names.append(td.name)

        effective_max_steps = max_steps if max_steps is not None else self._config.max_steps
        original_max_steps = self._loop._max_steps
        self._loop._max_steps = effective_max_steps

        try:
            if isinstance(prompt_or_messages, str):
                raw_messages: List[Message] = [Message(role="user", content=prompt_or_messages)]
                prompt_str = prompt_or_messages
            else:
                raw_messages = list(prompt_or_messages)
                prompt_str = " ".join(m.content for m in raw_messages if m.role == "user")[:200]

            messages = self._load_memory(raw_messages)
            self._loop._return_trace = return_trace

            response = await self._loop.arun(
                messages=messages,
                prompt=prompt_str,
                model=self._config.model,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
                on_model_output=on_model_output,
            )

            self._save_memory(raw_messages, response)
            return response
        finally:
            self._loop._max_steps = original_max_steps
            for name in temp_tool_names:
                self._registry._tools.pop(name, None)

    # ------------------------------------------------------------------
    # Streaming API (v0.2+)
    # ------------------------------------------------------------------

    def stream(
        self,
        prompt_or_messages: Union[str, List[Message]],
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream the agent's execution as an async iterator of StreamChunk events.

        Usage::

            async for chunk in agent.stream("What's the weather in Chennai?"):
                if chunk.done:
                    print()
                elif chunk.tool_call:
                    print(f"\\n[calling {chunk.tool_call.tool_name}]")
                elif chunk.tool_result:
                    print(f"\\n[result: {chunk.tool_result.output}]")
                else:
                    print(chunk.delta, end="", flush=True)
        """
        if isinstance(prompt_or_messages, str):
            raw_messages: List[Message] = [Message(role="user", content=prompt_or_messages)]
            prompt_str = prompt_or_messages
        else:
            raw_messages = list(prompt_or_messages)
            prompt_str = " ".join(m.content for m in raw_messages if m.role == "user")[:200]

        messages = self._load_memory(raw_messages)
        return self._loop.stream(
            messages=messages,
            prompt=prompt_str,
            model=self._config.model,
        )

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def uses_native_tools(self) -> bool:
        """True if the planner is running in native tool-calling mode."""
        return self._planner.use_native

    @property
    def registry(self) -> ToolRegistry:
        """Access the internal ToolRegistry (read-only by convention)."""
        return self._registry

    @property
    def memory(self) -> Optional["BaseMemory"]:
        """The memory instance attached to this agent, or None."""
        return self._memory

    @property
    def tracer(self) -> Optional["BaseTracer"]:
        """The tracer instance attached to this agent, or None."""
        return self._tracer

    def clear_memory(self) -> None:
        """Clear all conversation history from the attached memory."""
        if self._memory is not None:
            self._memory.clear()

    def reset(self) -> None:
        """
        Full agent reset: clears memory and empties the tool cache.

        Equivalent to calling ``clear_memory()`` and ``cache.clear()``
        separately. The tool registry is preserved.
        """
        self.clear_memory()
        if self._cache is not None:
            self._cache.clear()

    def add_tool(self, tool_or_definition: Any) -> None:
        """
        Dynamically register a new tool with this agent.

        Parameters
        ----------
        tool_or_definition:
            A ``@tool``-decorated callable or a ``ToolDefinition`` object.

        Example
        -------
        ::

            @tool
            def new_tool(x: int) -> str:
                return str(x)

            agent.add_tool(new_tool)
        """
        self._registry.register(tool_or_definition)

    @property
    def cache(self) -> Optional["ToolCache"]:
        """The cache instance attached to this agent, or None."""
        return self._cache

    def __repr__(self) -> str:
        mode_str = "native" if self.uses_native_tools else "emulated"
        mem_str = f", memory={type(self._memory).__name__}" if self._memory is not None else ""
        tracer_str = f", tracer={type(self._tracer).__name__}" if self._tracer is not None else ""
        cache_str = f", cache={type(self._cache).__name__}" if self._cache is not None else ""
        return (
            f"UniversalAgent(model={self.model!r}, "
            f"tools={len(self._registry)}, mode={mode_str}"
            f"{mem_str}{tracer_str}{cache_str})"
        )

    # ------------------------------------------------------------------
    # Interactive REPL (v0.5)
    # ------------------------------------------------------------------

    def chat(
        self,
        welcome_msg=None,
        exit_cmd="quit",
        stream=False,
    ):
        """
        Start an interactive multi-turn terminal chat session.

        The agent reads user input from stdin, runs it, and prints the
        response. Conversation memory is maintained via the agent's
        configured memory (if any).

        Parameters
        ----------
        welcome_msg:
            Message printed at startup. Defaults to a standard banner.
        exit_cmd:
            Command the user types to end the session. Defaults to 'quit'.
        stream:
            If True, stream the agent response character by character
            using async streaming (asyncio.run).

        Usage::

            agent = UniversalAgent(model="...", tools=[...])
            agent.chat()
        """
        import asyncio

        banner = welcome_msg or (
            "\n" + "=" * 50 + "\n"
            + f"  toolproxy Agent Chat\n"
            + f"  Model: {self.model}\n"
            + f"  Tools: {len(self._registry)}\n"
            + f"  Type \'{exit_cmd}\' or Ctrl+C to exit\n"
            + "=" * 50 + "\n"
        )
        print(banner)

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[Session ended]")
                break

            if not user_input:
                continue
            if user_input.lower() == exit_cmd.lower():
                print("[Goodbye!]")
                break

            try:
                if stream:
                    async def _stream_print():
                        full = ""
                        print("Agent: ", end="", flush=True)
                        async for chunk in self.astream(user_input):
                            if chunk.tool_call:
                                print(
                                    f"\n  [Tool: {chunk.tool_call.tool_name}]",
                                    flush=True,
                                )
                                print("Agent: ", end="", flush=True)
                            elif chunk.delta:
                                print(chunk.delta, end="", flush=True)
                                full += chunk.delta
                            elif chunk.done:
                                full = chunk.content
                        print()
                        return full

                    asyncio.run(_stream_print())
                else:
                    result = self.run(user_input, return_trace=True)
                    print(f"Agent: {result.content}")
                    if result.trace and result.trace.steps:
                        calls = [
                            e.tool_call.tool_name
                            for e in result.trace.steps
                            if e.tool_call
                        ]
                        if calls:
                            print(f"  [Used tools: {', '.join(calls)}]")

            except Exception as exc:
                print(f"[Error: {exc}]")

        print()
