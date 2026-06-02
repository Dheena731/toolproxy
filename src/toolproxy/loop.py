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
from .planner import Planner
from .schemas import (
    Action,
    AgentResponse,
    AgentTrace,
    Message,
    StreamChunk,
    ToolCall,
    ToolResult,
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
    ) -> None:
        self._planner = planner
        self._executor = executor
        self._max_steps = max_steps
        self._return_trace = return_trace
        self._tracer = tracer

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
        steps_taken = 0

        for step in range(1, self._max_steps + 1):
            steps_taken = step
            self._t_step_start(step)

            plan_result: Union[List[ToolCall], Action] = self._planner.plan(conversation)

            if isinstance(plan_result, list):
                tool_calls = plan_result
                if not tool_calls:
                    resp = AgentResponse(
                        content="(No response from model)",
                        trace=trace,
                        steps_taken=steps_taken,
                    )
                    self._t_run_end(resp)
                    return resp

                for tc in tool_calls:
                    if on_tool_call:
                        on_tool_call(step, tc)
                    self._t_tool_call(step, tc)

                    result = self._executor.execute(tc)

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

                if action.type == "final":
                    if trace is not None:
                        trace.steps.append(
                            TraceEntry(step=step, model_output=action.content)
                        )
                    resp = AgentResponse(
                        content=action.content or "",
                        trace=trace,
                        steps_taken=steps_taken,
                    )
                    self._t_run_end(resp)
                    return resp

                if action.tool is None:
                    raise ValueError("Action type='tool_call' has no tool field.")

                tc = action.tool
                if on_tool_call:
                    on_tool_call(step, tc)
                self._t_tool_call(step, tc)

                result = self._executor.execute(tc)

                if on_tool_result:
                    on_tool_result(step, result)
                self._t_tool_result(step, result)

                if trace is not None:
                    trace.steps.append(
                        TraceEntry(step=step, tool_call=tc, tool_result=result)
                    )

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
        steps_taken = 0

        for step in range(1, self._max_steps + 1):
            steps_taken = step
            self._t_step_start(step)

            plan_result: Union[List[ToolCall], Action] = await self._planner.aplan(conversation)

            if isinstance(plan_result, list):
                tool_calls = plan_result
                if not tool_calls:
                    resp = AgentResponse(
                        content="(No response from model)",
                        trace=trace,
                        steps_taken=steps_taken,
                    )
                    self._t_run_end(resp)
                    return resp

                for tc in tool_calls:
                    if on_tool_call:
                        on_tool_call(step, tc)
                    self._t_tool_call(step, tc)

                results: List[ToolResult] = await self._executor.aexecute_many(tool_calls)

                for tc, result in zip(tool_calls, results):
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

                if action.type == "final":
                    if trace is not None:
                        trace.steps.append(
                            TraceEntry(step=step, model_output=action.content)
                        )
                    resp = AgentResponse(
                        content=action.content or "",
                        trace=trace,
                        steps_taken=steps_taken,
                    )
                    self._t_run_end(resp)
                    return resp

                if action.tool is None:
                    raise ValueError("Action type='tool_call' has no tool field.")

                tc = action.tool
                if on_tool_call:
                    on_tool_call(step, tc)
                self._t_tool_call(step, tc)

                result = await self._executor.aexecute(tc)

                if on_tool_result:
                    on_tool_result(step, result)
                self._t_tool_result(step, result)

                if trace is not None:
                    trace.steps.append(
                        TraceEntry(step=step, tool_call=tc, tool_result=result)
                    )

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
        final_content = ""

        for step in range(1, self._max_steps + 1):
            self._t_step_start(step)
            plan_result: Union[List[ToolCall], Action] = await self._planner.aplan(conversation)

            if isinstance(plan_result, list):
                tool_calls = plan_result
                if not tool_calls:
                    break

                for tc in tool_calls:
                    self._t_tool_call(step, tc)
                    yield StreamChunk(tool_call=tc)

                results = await self._executor.aexecute_many(tool_calls)

                for tc, result in zip(tool_calls, results):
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
                    for ch in final_content:
                        yield StreamChunk(delta=ch)
                    break

                if action.tool is None:
                    break

                tc = action.tool
                self._t_tool_call(step, tc)
                yield StreamChunk(tool_call=tc)

                result = await self._executor.aexecute(tc)
                self._t_tool_result(step, result)
                yield StreamChunk(tool_result=result)

                conversation.append(
                    Message(role="assistant", content=f"[Calling tool: {tc.tool_name}]")
                )
                conversation.append(
                    Message(role="user", content=result.as_message_content())
                )

        done_resp = AgentResponse(content=final_content, steps_taken=self._max_steps)
        self._t_run_end(done_resp)
        yield StreamChunk(done=True, content=final_content)
