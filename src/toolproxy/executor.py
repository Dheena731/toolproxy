"""
Executor module for toolproxy.

Validates tool arguments and executes tool callables with policy enforcement.
Optionally caches tool results via a ``ToolCache`` instance (v0.4).

Supports both synchronous execution (execute / execute_many) and async
parallel execution (aexecute / aexecute_many) via asyncio.gather.

v0.5 additions:
- tool_timeout: cancel a tool call that runs longer than N seconds.
- max_concurrency: limit how many async tool calls run in parallel.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
from typing import Any, Callable, List, Optional

from pydantic import ValidationError

from .config import ExecutionPolicy, POLICY_ALLOW_ALL, POLICY_ALLOW_ONLY, POLICY_CONFIRM_BEFORE
from .exceptions import ExecutionPolicyError, ToolExecutionError, ToolNotFoundError, ToolTimeoutError
from .guardrails import repair_arguments
from .schemas import ToolCall, ToolResult
from .tools import ToolRegistry

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .cache import ToolCache


class Executor:
    """
    Executes ToolCall objects against the registry, with policy enforcement.

    Execution policies:
    - allow_all          — any tool may be called.
    - allow_only([...])  — only tools in the allow-list may be called.
    - confirm_before([...]) — prompt user for confirmation before listed tools;
                              in non-interactive mode these are blocked.

    Both sync and async execution are supported:
    - ``execute`` / ``execute_many``          — synchronous
    - ``aexecute`` / ``aexecute_many``        — async, with parallel dispatch

    v0.5 parameters:
    - tool_timeout:    Seconds before a tool execution is cancelled.
    - max_concurrency: Maximum number of concurrent async tool executions.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        policy: Optional[ExecutionPolicy] = None,
        confirm_callback: Optional[Callable[[str, dict], bool]] = None,
        cache: Optional["ToolCache"] = None,
        tool_timeout: Optional[float] = None,
        max_concurrency: Optional[int] = None,
        repair_arguments: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        registry:
            The ToolRegistry to look up tools from.
        policy:
            Execution policy (defaults to allow_all).
        confirm_callback:
            Called for confirm_before tools. Receives (tool_name, arguments).
            Should return True to allow, False to block.
            If None, confirm_before tools are blocked (safe default).
        cache:
            Optional ToolCache. When provided, successful results are cached
            and returned on subsequent calls with identical arguments.
        tool_timeout:
            Optional maximum execution time in seconds for each tool call.
            Sync tools: implemented via ThreadPoolExecutor + Future.cancel().
            Async tools: implemented via asyncio.wait_for().
            Raises ToolTimeoutError if exceeded.
        max_concurrency:
            Optional cap on parallel async tool executions (asyncio.Semaphore).
            Applies to aexecute_many(). None = unlimited.
        repair_arguments:
            When True, model-supplied arguments are passed through
            ``guardrails.repair_arguments`` before validation — fuzzy key
            matching, JSON-string unwrapping, and scalar coercion turn
            *almost right* tool calls into valid ones (v0.6).
        """
        self._registry = registry
        self._policy = policy or ExecutionPolicy()
        self._confirm_callback = confirm_callback
        self._cache = cache
        self._tool_timeout = tool_timeout
        self._repair_arguments = repair_arguments
        self._semaphore: Optional[asyncio.Semaphore] = (
            asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None
        )
        self._max_concurrency = max_concurrency

    # ------------------------------------------------------------------
    # Sync public interface
    # ------------------------------------------------------------------

    def execute(self, tool_call: ToolCall) -> ToolResult:
        """
        Validate and execute *tool_call*.

        Returns a ToolResult (success or error); never raises on tool errors.
        Raises ExecutionPolicyError / ToolNotFoundError before execution.
        Raises ToolTimeoutError if tool_timeout is set and exceeded.
        """
        # 1. Check policy
        self._check_policy(tool_call.tool_name, tool_call.arguments)

        # 1b. Cache lookup
        if self._cache is not None:
            cached = self._cache.get(tool_call.tool_name, tool_call.arguments)
            if cached is not None:
                return ToolResult(
                    tool_name=tool_call.tool_name,
                    call_id=tool_call.call_id,
                    output=cached,
                )

        # 2. Look up tool
        try:
            defn = self._registry.get(tool_call.tool_name)
        except ToolNotFoundError:
            raise

        # 3. Validate arguments (optionally repairing them first)
        try:
            args_in = (
                repair_arguments(defn.args_schema, tool_call.arguments)
                if self._repair_arguments
                else tool_call.arguments
            )
            validated_args = defn.args_schema.model_validate(args_in)
        except ValidationError as exc:
            return ToolResult(
                tool_name=tool_call.tool_name,
                call_id=tool_call.call_id,
                error=f"Argument validation failed: {exc}",
            )

        # 4. Execute the callable (handles both sync and async tools)
        try:
            kwargs = validated_args.model_dump()
            if inspect.iscoroutinefunction(defn.callable):
                # Async tool called from sync context
                loop = asyncio.get_event_loop()
                raw_output = loop.run_until_complete(defn.callable(**kwargs))
            elif self._tool_timeout is not None:
                # Run sync tool in a thread so we can apply a timeout
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(defn.callable, **kwargs)
                    try:
                        raw_output = future.result(timeout=self._tool_timeout)
                    except concurrent.futures.TimeoutError:
                        raise ToolTimeoutError(tool_call.tool_name, self._tool_timeout)
            else:
                raw_output = defn.callable(**kwargs)

            if inspect.isawaitable(raw_output):
                loop = asyncio.get_event_loop()
                raw_output = loop.run_until_complete(raw_output)
            output = str(raw_output)
        except ToolTimeoutError:
            raise
        except Exception as exc:
            return ToolResult(
                tool_name=tool_call.tool_name,
                call_id=tool_call.call_id,
                error=f"Tool raised exception: {type(exc).__name__}: {exc}",
            )

        result = ToolResult(
            tool_name=tool_call.tool_name,
            call_id=tool_call.call_id,
            output=output,
        )
        # Store successful result in cache
        if self._cache is not None and result.success:
            self._cache.set(tool_call.tool_name, tool_call.arguments, output)
        return result

    def execute_many(self, tool_calls: List[ToolCall]) -> List[ToolResult]:
        """Execute a list of tool calls sequentially, collecting all results."""
        return [self.execute(tc) for tc in tool_calls]

    # ------------------------------------------------------------------
    # Async public interface
    # ------------------------------------------------------------------

    async def aexecute(self, tool_call: ToolCall) -> ToolResult:
        """
        Async version of ``execute``.

        Natively handles ``async def`` tools (awaited directly) and
        sync tools (run in a thread pool via ``asyncio.to_thread``).

        Applies tool_timeout via asyncio.wait_for when configured.
        """
        # 1. Check policy
        self._check_policy(tool_call.tool_name, tool_call.arguments)

        # 1b. Cache lookup
        if self._cache is not None:
            cached = self._cache.get(tool_call.tool_name, tool_call.arguments)
            if cached is not None:
                return ToolResult(
                    tool_name=tool_call.tool_name,
                    call_id=tool_call.call_id,
                    output=cached,
                )

        # 2. Look up tool
        try:
            defn = self._registry.get(tool_call.tool_name)
        except ToolNotFoundError:
            raise

        # 3. Validate arguments (optionally repairing them first)
        try:
            args_in = (
                repair_arguments(defn.args_schema, tool_call.arguments)
                if self._repair_arguments
                else tool_call.arguments
            )
            validated_args = defn.args_schema.model_validate(args_in)
        except ValidationError as exc:
            return ToolResult(
                tool_name=tool_call.tool_name,
                call_id=tool_call.call_id,
                error=f"Argument validation failed: {exc}",
            )

        # 4. Execute (async-aware + timeout)
        try:
            kwargs = validated_args.model_dump()

            async def _run() -> str:
                if inspect.iscoroutinefunction(defn.callable):
                    raw = await defn.callable(**kwargs)
                else:
                    raw = await asyncio.to_thread(defn.callable, **kwargs)
                return str(raw)

            if self._tool_timeout is not None:
                try:
                    output = await asyncio.wait_for(_run(), timeout=self._tool_timeout)
                except asyncio.TimeoutError:
                    raise ToolTimeoutError(tool_call.tool_name, self._tool_timeout)
            else:
                output = await _run()

        except ToolTimeoutError:
            raise
        except Exception as exc:
            return ToolResult(
                tool_name=tool_call.tool_name,
                call_id=tool_call.call_id,
                error=f"Tool raised exception: {type(exc).__name__}: {exc}",
            )

        result = ToolResult(
            tool_name=tool_call.tool_name,
            call_id=tool_call.call_id,
            output=output,
        )
        # Store successful result in cache
        if self._cache is not None and result.success:
            self._cache.set(tool_call.tool_name, tool_call.arguments, output)
        return result

    async def _aexecute_with_semaphore(self, tool_call: ToolCall) -> ToolResult:
        """Execute a single tool call, acquiring semaphore if configured."""
        if self._semaphore is not None:
            async with self._semaphore:
                return await self.aexecute(tool_call)
        return await self.aexecute(tool_call)

    async def aexecute_many(self, tool_calls: List[ToolCall]) -> List[ToolResult]:
        """
        Execute *tool_calls* in parallel using ``asyncio.gather``.

        All tool calls in the list are dispatched concurrently and results
        are returned in the same order as the input list.

        Respects ``max_concurrency`` via asyncio.Semaphore when set.
        """
        tasks = [self._aexecute_with_semaphore(tc) for tc in tool_calls]
        return list(await asyncio.gather(*tasks))

    # ------------------------------------------------------------------
    # Policy enforcement
    # ------------------------------------------------------------------

    def _check_policy(self, tool_name: str, arguments: dict) -> None:
        mode = self._policy.mode

        if mode == POLICY_ALLOW_ALL:
            return

        if mode == POLICY_ALLOW_ONLY:
            if tool_name not in self._policy.allowed_tools:
                raise ExecutionPolicyError(tool_name)
            return

        if mode == POLICY_CONFIRM_BEFORE:
            if tool_name in self._policy.confirm_tools:
                if self._confirm_callback is None:
                    raise ExecutionPolicyError(tool_name)
                allowed = self._confirm_callback(tool_name, arguments)
                if not allowed:
                    raise ExecutionPolicyError(tool_name)
            return
