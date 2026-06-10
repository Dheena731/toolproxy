"""
Planner module for toolproxy.

The Planner is responsible for:
1. Building system prompts (native or emulated mode).
2. Calling the LLM client (sync or async).
3. Parsing the response into Action objects (emulated) or ToolCall lists (native).
4. Retrying on malformed JSON up to parse_retries times.
"""
from __future__ import annotations

import json
import re
from typing import List, Optional, Union

from .exceptions import SchemaValidationError
from .llm_client import LLMClient, ModelResponse
from .schemas import Action, Message, ToolCall
from .tools import ToolRegistry

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

EMULATED_SYSTEM_TEMPLATE = """\
You are a helpful AI assistant with access to the following tools:

{tool_descriptions}

## CRITICAL INSTRUCTIONS

You MUST respond with ONLY a valid JSON object. No other text, no markdown, no explanation.

Your response must match EXACTLY one of these formats:

FORMAT 1 - When you need to use ONE tool:
{{"type": "tool_call", "tool": {{"tool_name": "<name>", "arguments": {{<key>: <value>}}}}}}

FORMAT 2 - When you need to use MULTIPLE tools in parallel (more efficient):
{{"type": "tool_calls", "tools": [{{"tool_name": "<name>", "arguments": {{...}}}}, {{"tool_name": "<name2>", "arguments": {{...}}}}]}}

FORMAT 3 - When you have a final answer:
{{"type": "final", "content": "<your answer here>"}}

Rules:
- Respond ONLY with raw JSON, nothing else.
- Always choose the correct tool from the list above.
- Arguments must match the tool's parameter types exactly.
- Use FORMAT 2 when multiple independent tools can run simultaneously.
- When you have enough information to answer, use FORMAT 3.
"""

EMULATED_SYSTEM_TEMPLATE_SINGLE = """\
You are a helpful AI assistant with access to the following tools:

{tool_descriptions}

## CRITICAL INSTRUCTIONS

You MUST respond with ONLY a valid JSON object. No other text, no markdown, no explanation.

Your response must match EXACTLY one of these two formats:

FORMAT 1 - When you need to use a tool:
{{"type": "tool_call", "tool": {{"tool_name": "<name>", "arguments": {{<key>: <value>}}}}}}

FORMAT 2 - When you have a final answer:
{{"type": "final", "content": "<your answer here>"}}

Rules:
- Respond ONLY with raw JSON, nothing else.
- Always choose the correct tool from the list above.
- Arguments must match the tool's parameter types exactly.
- When you have enough information to answer, use format 2.
"""

TOOL_RESULT_TEMPLATE = "Tool '{name}' returned: {result}"

RETRY_PROMPT_TEMPLATE = """\
Your previous response was not valid JSON or did not match the required schema.
Error: {error}

Please try again. You MUST respond with ONLY a valid JSON object matching one of these formats:
- {{"type": "tool_call", "tool": {{"tool_name": "<name>", "arguments": {{}}}}}}
- {{"type": "final", "content": "<answer>"}}
"""


# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> str:
    """
    Try to extract a JSON object from *text*.

    Handles cases where the model wraps JSON in markdown code fences or
    adds leading/trailing commentary.
    """
    # Remove markdown fences
    text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()

    # Try to find the outermost JSON object
    start = text.find("{")
    if start == -1:
        return text

    depth = 0
    in_string = False
    escape_next = False
    for i, ch in enumerate(text[start:], start=start):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return text[start:]


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

class Planner:
    """
    Coordinates model calls, prompt construction, and response parsing.

    In native mode:
        - Passes tool schemas to the LLM client.
        - Converts provider tool-call objects to internal ToolCall list.

    In emulated mode:
        - Injects tool descriptions into the system prompt.
        - Instructs the model to output a JSON Action.
        - Validates and retries on schema errors.

    Both sync (``plan``) and async (``aplan``) interfaces are provided.
    """

    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        mode: str = "auto",
        parse_retries: int = 3,
        allow_parallel_emulated: bool = True,
    ) -> None:
        self._client = client
        self._registry = registry
        self._parse_retries = parse_retries
        self._allow_parallel_emulated = allow_parallel_emulated

        if mode == "auto":
            self._use_native = client.supports_native_tools()
        elif mode == "native_only":
            self._use_native = True
        else:
            self._use_native = False

    @property
    def use_native(self) -> bool:
        return self._use_native

    # ------------------------------------------------------------------
    # Sync entry point
    # ------------------------------------------------------------------

    def plan(
        self, messages: List[Message]
    ) -> Union[List[ToolCall], Action]:
        """
        Given *messages*, ask the model what to do next (synchronously).

        Returns either:
        - A list of ToolCall objects (native mode, could be multiple).
        - An Action object (emulated mode).
        """
        if self._use_native:
            return self._plan_native(messages)
        return self._plan_emulated(messages)

    # ------------------------------------------------------------------
    # Async entry point
    # ------------------------------------------------------------------

    async def aplan(
        self, messages: List[Message]
    ) -> Union[List[ToolCall], Action]:
        """
        Async version of ``plan``.

        Uses ``client.agenerate`` for non-blocking I/O.
        """
        if self._use_native:
            return await self._aplan_native(messages)
        return await self._aplan_emulated(messages)

    # ------------------------------------------------------------------
    # Sync native mode
    # ------------------------------------------------------------------

    def _plan_native(self, messages: List[Message]) -> Union[List[ToolCall], Action]:
        tool_schemas = self._registry.to_openai_schema()
        response: ModelResponse = self._client.generate(messages, tools=tool_schemas)

        if response.has_tool_calls:
            return response.tool_calls

        # Model gave a text response with no tool calls → final answer
        return Action(type="final", content=response.raw_text or "")

    # ------------------------------------------------------------------
    # Async native mode
    # ------------------------------------------------------------------

    async def _aplan_native(self, messages: List[Message]) -> Union[List[ToolCall], Action]:
        tool_schemas = self._registry.to_openai_schema()
        response: ModelResponse = await self._client.agenerate(messages, tools=tool_schemas)

        if response.has_tool_calls:
            return response.tool_calls

        return Action(type="final", content=response.raw_text or "")

    # ------------------------------------------------------------------
    # Sync emulated mode
    # ------------------------------------------------------------------

    def _build_system_message(self) -> Message:
        tool_descriptions = self._registry.to_prompt_description()
        template = (
            EMULATED_SYSTEM_TEMPLATE
            if self._allow_parallel_emulated
            else EMULATED_SYSTEM_TEMPLATE_SINGLE
        )
        content = template.format(tool_descriptions=tool_descriptions)
        return Message(role="system", content=content)

    def _inject_system(self, messages: List[Message]) -> List[Message]:
        """Prepend or replace the system message with the emulated tool prompt."""
        if messages and messages[0].role == "system":
            # Replace existing system message content
            existing_content = messages[0].content
            new_content = self._build_system_message().content
            if existing_content not in new_content:
                new_content = new_content + "\n\n# Additional instructions:\n" + existing_content
            updated = Message(role="system", content=new_content)
            return [updated] + messages[1:]
        return [self._build_system_message()] + messages

    def _plan_emulated(self, messages: List[Message]) -> Action:
        full_messages = self._inject_system(messages)
        last_error: Optional[str] = None

        for attempt in range(self._parse_retries):
            if attempt > 0 and last_error:
                # Append a retry nudge as assistant + user alternation
                retry_content = RETRY_PROMPT_TEMPLATE.format(error=last_error)
                full_messages = full_messages + [
                    Message(role="user", content=retry_content)
                ]

            response: ModelResponse = self._client.generate(full_messages)
            raw = response.raw_text.strip()

            try:
                action = self._parse_action(raw)
                return action
            except (SchemaValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = str(exc)

        raise SchemaValidationError(
            f"Failed to parse valid Action after {self._parse_retries} attempts. "
            f"Last error: {last_error}"
        )

    # ------------------------------------------------------------------
    # Async emulated mode
    # ------------------------------------------------------------------

    async def _aplan_emulated(self, messages: List[Message]) -> Action:
        full_messages = self._inject_system(messages)
        last_error: Optional[str] = None

        for attempt in range(self._parse_retries):
            if attempt > 0 and last_error:
                retry_content = RETRY_PROMPT_TEMPLATE.format(error=last_error)
                full_messages = full_messages + [
                    Message(role="user", content=retry_content)
                ]

            response: ModelResponse = await self._client.agenerate(full_messages)
            raw = response.raw_text.strip()

            try:
                action = self._parse_action(raw)
                return action
            except (SchemaValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = str(exc)

        raise SchemaValidationError(
            f"Failed to parse valid Action after {self._parse_retries} attempts. "
            f"Last error: {last_error}"
        )

    # ------------------------------------------------------------------
    # JSON parsing (shared)
    # ------------------------------------------------------------------

    def _parse_action(self, raw_text: str) -> Action:
        """Parse *raw_text* into an Action, raising on failure."""
        if not raw_text:
            raise SchemaValidationError("Model returned empty response.")

        extracted = _extract_json(raw_text)
        try:
            data = json.loads(extracted)
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(f"Invalid JSON: {exc}. Raw text: {raw_text!r}") from exc

        try:
            action = Action.model_validate(data)
        except Exception as exc:
            raise SchemaValidationError(f"Schema mismatch: {exc}") from exc

        # Validate singular tool_call has a tool
        if action.type == "tool_call" and action.tool is None:
            raise SchemaValidationError("Action type='tool_call' but 'tool' field is missing.")

        # Validate parallel tool_calls has a non-empty list
        if action.type == "tool_calls":
            if not action.tools:
                raise SchemaValidationError("Action type='tool_calls' but 'tools' list is empty or missing.")

        return action
