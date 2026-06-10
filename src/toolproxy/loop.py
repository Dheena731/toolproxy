"""
Loop controller for toolproxy.

Orchestrates the full agent execution cycle:
  1. Inject system + user messages.
  2. Ask the Planner what to do (tool call or final answer).
  3. Execute tools via the Executor.
  4. Append results to the conversation and loop.
  5. Return AgentResponse (with optional trace).

This module provides both:
  - Synchronous ``run()``          — backwards-compatible, no changes needed.
  - Async ``arun()``               — non-blocking, uses aplan + aexecute_many.
  - Async ``stream()`` generator   — yields StreamChunk events in real time.

Tracer integration (v0.3):
  Pass a ``BaseTracer`` to the constructor. The loop fires lifecycle hooks
  (on_run_start, on_tool_call, on_tool_result, on_run_end) automatically.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, AsyncIterator, Callable, List, Optional, Union

from .exceptions import MaxStepsExceededError
from .executor import Executor
from .guardrails import CallSignatureCounter, UsageTracker
from .planner import Planner
from .schemas import (
    Action,
    AgentResponse,
    AgentTrace,
    Message,
    StreamChunk,
    ToolCall,
    ToolResult,
    Usage,
    TraceEntry,
)

if TYPE_CHECKING:
    from .observability.base import BaseTracer


# ---------------------------------------------------------------------------
# Callback type aliases
# ---------------------------------------------------------------------------
OnToolCallCb = Callable[[int, ToolCall], None]
OnToolResultCb = Callable[[int, ToolResult], None]
OnModelOutputCb = Callable[[int, str], None]


class LoopController:
    """
    Runs the main agent loop until a final answer or max_steps is reached.

    Parameters
    ----------
    planner:
        The Planner to use for model calls.
    executor:
        The Executor to use for tool calls.
    max_steps:
        Maximum iterations before raising MaxStepsExceededError.
    return_trace:
        If True, collect a full trace and attach it to AgentResponse.
    tracer:
        Optional BaseTracer for structured observability.
    """

    def __init__(
        self,
        planner: Planner,
        executor: Executor,
        max_steps: int = 10,
        return_trace: bool = False,
        tracer: Optional["BaseTracer"] = None,
        max_tool_calls: Optional[int] = None,
        token_budget: Optional[int] = None,
        max_repeated_calls: Optional[int] = None,
    ) -> None:
        self._planner = planner
        self._executor = executor
        self._max_steps = max_steps
        self._return_trace = return_trace
        self._tracer = tracer
        # v0.6 guardrails — per-run trackers are built fresh in _new_guards().
        self._max_tool_calls = max_tool_calls
        self._token_budget = token_budget
        self._max_repeated_calls = max_repeated_calls

    def _new_guards(self) -> "tuple[UsageTracker, CallSignatureCounter]":
        """Construct fresh per-run usage + repeated-call trackers."""
        usage = UsageTracker(
            max_tool_calls=self._max_tool_calls,
            token_budget=self._token_budget,
        )
        counter = CallSignatureCounter(max_repeats=self._max_repeated_calls)
        return usage, counter

    @staticmethod
    def _usage_model(usage: UsageTracker) -> Usage:
        return Usage(steps=usage.steps, tool_calls=usage.tool_calls, tokens=usage.tokens)

    # ------------------------------------------------------------------
    # Internal tracer helpers (silently skip if no tracer)
    # ------------------------------------------------------------------

    def _t_run_start(self, prompt: str, model: str) -> None:
        if self._tracer:
            try:
                self._tracer.on_run_start(prompt, model)
            except Exception:
                pass

    def _t_tool_call(self, step: int, tc: ToolCall) -> None:
        if self._tracer:
            try:
                self._tracer.on_tool_call(step, tc)
            except Exception:
                pass

    def _t_tool_result(self, step: int, tr: ToolResult) -> None:
        if self._tracer:
            try:
                self._tracer.on_tool_result(step, tr)
            except Exception:
                pass

    def _t_model_output(self, step: int, text: str) -> None:
        if self._tracer:
            try:
                self._tracer.on_model_output(step, text)
            except Exception:
                pass

    def _t_run_end(self, response: AgentResponse) -> None:
        if self._tracer:
            try:
                self._tracer.on_run_end(response)
            except Exception:
                pass

    def _t_step_start(self, step: int) -> None:
        if self._tracer:
            try:
                self._tracer.on_step_start(step)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Synchronous run  (backwards-compatible)
    # ------------------------------------------------------------------

    def run(
        self,
        messages: List[Message],
        prompt: str = "",
        model: str = "",
        on_tool_call: Optional[OnToolCallCb] = None,
        on_tool_result: Optional[OnToolResultCb] = None,
        on_model_output: Optional[OnModelOutputCb] = None,
    ) -> AgentResponse:
        """
        Execute the agent loop synchronously and return the final AgentResponse.

        Parameters
        ----------
        messages:
            Initial conversation (system + user messages).
        prompt:
            Original prompt string for tracer (informational only).
        model:
            Model name for tracer (informational only).
        on_tool_call / on_tool_result / on_model_output:
            Optional streaming callbacks fired at each step.
        """
        self._t_run_start(prompt, model)
        conversation: List[Message] = list(messages)
        trace = AgentTrace() if self._return_trace else None
        usage, counter = self._new_guards()
        steps_taken = 0

        for step in range(1, self._max_steps + 1):
            steps_taken = step
            usage.add_step()
            self._t_step_start(step)

            plan_result: Union[List[ToolCall], Action] = self._planner.plan(conversation)

            if isinstance(plan_result, list):
                tool_calls = plan_result
                if not tool_calls:
                    resp = AgentResponse(
                        content="(No response from model)",
                        trace=trace,
                        steps_taken=steps_taken,
                        usage=self._usage_model(usage),
                    )
                    self._t_run_end(resp)
                    return resp

                for tc in tool_calls:
                    if on_tool_call:
                        on_tool_call(step, tc)
                    self._t_tool_call(step, tc)

                    counter.record(tc.tool_name, tc.arguments)
                    result = self._executor.execute(tc)
                    usage.add_tool_call(result.output or "")

                    if on_tool_result:
                        on_tool_result(step, result)
                    self._t_tool_result(step, result)

                    if trace is not None:
                        trace.steps.append(
                            TraceEntry(step=step, tool_call=tc, tool_result=result)
                        )

                    conversation.append(
                        Message(
                            role="tool",
                            content=result.as_message_content(),
                            tool_name=result.tool_name,
                            tool_call_id=result.call_id,
                        )
                    )

            elif isinstance(plan_result, Action):
                action = plan_result

                if on_model_output:
                    on_model_output(step, action.content or "")
                self._t_model_output(step, action.content or "")
                usage.add_model_output(action.content or "")

                if action.type == "final":
                    if trace is not None:
                        trace.steps.append(
                            TraceEntry(step=step, model_output=action.content)
                        )
                    resp = AgentResponse(
                        content=action.content or "",
                        trace=trace,
                        steps_taken=steps_taken,
                        usage=self._usage_model(usage),
                    )
                    self._t_run_end(resp)
                    return resp

                # Emulated tool_call OR tool_calls (v0.5 parallel)
                tool_calls_emulated = action.get_tool_calls()
                if not tool_calls_emulated:
                    raise ValueError("Action returned no tool calls.")

                for tc in tool_calls_emulated:
                    if on_tool_call:
                        on_tool_call(step, tc)
                    self._t_tool_call(step, tc)

                    counter.record(tc.tool_name, tc.arguments)
                    result = self._executor.execute(tc)
                    usage.add_tool_call(result.output or "")

                    if on_tool_result:
                        on_tool_result(step, result)
                    self._t_tool_result(step, result)

                    if trace is not None:
                        trace.steps.append(
                            TraceEntry(step=step, tool_call=tc, tool_result=result)
                        )

                    if len(tool_calls_emulated) == 1:
                        # Backward-compatible: single tool — use assistant/user pair
                        conversation.append(
                            Message(
                                role="assistant",
                                content=f"[Calling tool: {tc.tool_name}]",
                            )
                        )
                        conversation.append(
                            Message(
                                role="user",
                                content=result.as_message_content(),
                            )
                        )
                    else:
                        # Multiple emulated tools — append as tool messages
                        conversation.append(
                            Message(
                                role="tool",
                                content=result.as_message_content(),
                                tool_name=result.tool_name,
                                tool_call_id=result.call_id,
                            )
                        )

        raise MaxStepsExceededError(self._max_steps)

    # ------------------------------------------------------------------
    # Async run
    # ------------------------------------------------------------------

    async def arun(
        self,
        messages: List[Message],
        prompt: str = "",
        model: str = "",
        on_tool_call: Optional[OnToolCallCb] = None,
        on_tool_result: Optional[OnToolResultCb] = None,
        on_model_output: Optional[OnModelOutputCb] = None,
    ) -> AgentResponse:
        """
        Execute the agent loop asynchronously.

        Uses ``aplan`` for non-blocking model calls and ``aexecute_many``
        to dispatch multiple tool calls in parallel via asyncio.gather.
        """
        self._t_run_start(prompt, model)
        conversation: List[Message] = list(messages)
        trace = AgentTrace() if self._return_trace else None
        usage, counter = self._new_guards()
        steps_taken = 0

        for step in range(1, self._max_steps + 1):
            steps_taken = step
            usage.add_step()
            self._t_step_start(step)

            plan_result: Union[List[ToolCall], Action] = await self._planner.aplan(conversation)

            if isinstance(plan_result, list):
                tool_calls = plan_result
                if not tool_calls:
                    resp = AgentResponse(
                        content="(No response from model)",
                        trace=trace,
                        steps_taken=steps_taken,
                        usage=self._usage_model(usage),
                    )
                    self._t_run_end(resp)
                    return resp

                for tc in tool_calls:
                    if on_tool_call:
                        on_tool_call(step, tc)
                    self._t_tool_call(step, tc)
                    counter.record(tc.tool_name, tc.arguments)

                results: List[ToolResult] = await self._executor.aexecute_many(tool_calls)

                for tc, result in zip(tool_calls, results):
                    usage.add_tool_call(result.output or "")
                    if on_tool_result:
                        on_tool_result(step, result)
                    self._t_tool_result(step, result)

                    if trace is not None:
                        trace.steps.append(
                            TraceEntry(step=step, tool_call=tc, tool_result=result)
                        )

                    conversation.append(
                        Message(
                            role="tool",
                            content=result.as_message_content(),
                            tool_name=result.tool_name,
                            tool_call_id=result.call_id,
                        )
                    )

            elif isinstance(plan_result, Action):
                action = plan_result

                if on_model_output:
                    on_model_output(step, action.content or "")
                self._t_model_output(step, action.content or "")
                usage.add_model_output(action.content or "")

                if action.type == "final":
                    if trace is not None:
                        trace.steps.append(
                            TraceEntry(step=step, model_output=action.content)
                        )
                    resp = AgentResponse(
                        content=action.content or "",
                        trace=trace,
                        steps_taken=steps_taken,
                        usage=self._usage_model(usage),
                    )
                    self._t_run_end(resp)
                    return resp

                # Emulated tool_call OR tool_calls (v0.5 parallel)
                tool_calls_emulated = action.get_tool_calls()
                if not tool_calls_emulated:
                    raise ValueError("Action returned no tool calls.")

                for tc in tool_calls_emulated:
                    if on_tool_call:
                        on_tool_call(step, tc)
                    self._t_tool_call(step, tc)
                    counter.record(tc.tool_name, tc.arguments)

                results_emulated: List[ToolResult] = await self._executor.aexecute_many(tool_calls_emulated)

                for tc, result in zip(tool_calls_emulated, results_emulated):
                    usage.add_tool_call(result.output or "")
                    if on_tool_result:
                        on_tool_result(step, result)
                    self._t_tool_result(step, result)

                    if trace is not None:
                        trace.steps.append(
                            TraceEntry(step=step, tool_call=tc, tool_result=result)
                        )

                    if len(tool_calls_emulated) == 1:
                        conversation.append(
                            Message(
                                role="assistant",
                                content=f"[Calling tool: {tc.tool_name}]",
                            )
                        )
                        conversation.append(
                            Message(
                                role="user",
                                content=result.as_message_content(),
                            )
                        )
                    else:
                        conversation.append(
                            Message(
                                role="tool",
                                content=result.as_message_content(),
                                tool_name=result.tool_name,
                                tool_call_id=result.call_id,
                            )
                        )

        raise MaxStepsExceededError(self._max_steps)

    # ------------------------------------------------------------------
    # Async streaming generator
    # ------------------------------------------------------------------

    async def stream(
        self,
        messages: List[Message],
        prompt: str = "",
        model: str = "",
    ) -> AsyncIterator[StreamChunk]:
        """
        Run the agent loop and yield ``StreamChunk`` events in real time.
        """
        self._t_run_start(prompt, model)
        conversation: List[Message] = list(messages)
        usage, counter = self._new_guards()
        final_content = ""

        for step in range(1, self._max_steps + 1):
            usage.add_step()
            self._t_step_start(step)
            plan_result: Union[List[ToolCall], Action] = await self._planner.aplan(conversation)

            if isinstance(plan_result, list):
                tool_calls = plan_result
                if not tool_calls:
                    break

                for tc in tool_calls:
                    self._t_tool_call(step, tc)
                    counter.record(tc.tool_name, tc.arguments)
                    yield StreamChunk(tool_call=tc)

                results = await self._executor.aexecute_many(tool_calls)

                for tc, result in zip(tool_calls, results):
                    usage.add_tool_call(result.output or "")
                    self._t_tool_result(step, result)
                    yield StreamChunk(tool_result=result)
                    conversation.append(
                        Message(
                            role="tool",
                            content=result.as_message_content(),
                            tool_name=result.tool_name,
                            tool_call_id=result.call_id,
                        )
                    )

            elif isinstance(plan_result, Action):
                action = plan_result

                if action.type == "final":
                    final_content = action.content or ""
                    usage.add_model_output(final_content)
                    for ch in final_content:
                        yield StreamChunk(delta=ch)
                    break

                # Emulated tool_call OR tool_calls (v0.5 parallel)
                tool_calls_emulated = action.get_tool_calls()
                if not tool_calls_emulated:
                    break

                for tc in tool_calls_emulated:
                    self._t_tool_call(step, tc)
                    counter.record(tc.tool_name, tc.arguments)
                    yield StreamChunk(tool_call=tc)

                results_stream = await self._executor.aexecute_many(tool_calls_emulated)

                for tc, result in zip(tool_calls_emulated, results_stream):
                    usage.add_tool_call(result.output or "")
                    self._t_tool_result(step, result)
                    yield StreamChunk(tool_result=result)

                    if len(tool_calls_emulated) == 1:
                        conversation.append(
                            Message(role="assistant", content=f"[Calling tool: {tc.tool_name}]")
                        )
                        conversation.append(
                            Message(role="user", content=result.as_message_content())
                        )
                    else:
                        conversation.append(
                            Message(
                                role="tool",
                                content=result.as_message_content(),
                                tool_name=result.tool_name,
                                tool_call_id=result.call_id,
                            )
                        )

        done_resp = AgentResponse(
            content=final_content,
            steps_taken=self._max_steps,
            usage=self._usage_model(usage),
        )
        self._t_run_end(done_resp)
        yield StreamChunk(done=True, content=final_content)
