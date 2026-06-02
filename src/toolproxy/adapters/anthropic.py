"""
AnthropicClient — Claude models via the Anthropic Python SDK.

Requires the ``anthropic`` package::

    pip install "toolproxy[anthropic]"
    # or
    pip install anthropic

Usage::

    from toolproxy import UniversalAgent

    agent = UniversalAgent(
        model="anthropic/claude-3-5-sonnet-20241022",
        api_key="sk-ant-...",
        tools=[...],
    )

Supported model prefixes:
    ``anthropic/claude-3-5-sonnet-20241022``
    ``anthropic/claude-3-5-haiku-20241022``
    ``anthropic/claude-3-opus-20240229``
    ``anthropic/claude-3-haiku-20240307``
"""
from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator, Dict, List, Optional

from ..llm_client import LLMClient, ModelResponse
from ..schemas import Message, StreamChunk, ToolCall
from ..exceptions import ModelError
from ..config import model_supports_native_tools

# Anthropic models all support native tool calling
_ANTHROPIC_NATIVE_TOOLS = True
_DEFAULT_MAX_TOKENS = 4096


def _convert_messages_to_anthropic(
    messages: List[Message],
) -> tuple[Optional[str], List[Dict[str, Any]]]:
    """
    Convert toolproxy Messages to Anthropic API format.

    Returns (system_prompt, messages_list).
    Anthropic separates system prompts from the messages list.
    """
    system_prompt: Optional[str] = None
    anthropic_messages: List[Dict[str, Any]] = []

    for msg in messages:
        if msg.role == "system":
            # Anthropic takes system as a top-level param, not in messages
            system_prompt = msg.content
            continue

        if msg.role == "tool":
            # Tool results go as user messages with tool_result content blocks
            anthropic_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.tool_call_id or "unknown",
                            "content": msg.content,
                        }
                    ],
                }
            )
        elif msg.role == "assistant":
            anthropic_messages.append({"role": "assistant", "content": msg.content})
        else:
            anthropic_messages.append({"role": "user", "content": msg.content})

    return system_prompt, anthropic_messages


def _convert_tools_to_anthropic(
    tools: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert OpenAI-style tool schemas to Anthropic format."""
    anthropic_tools = []
    for t in tools:
        fn = t.get("function", t)
        anthropic_tools.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return anthropic_tools


def _parse_anthropic_response(response: Any) -> ModelResponse:
    """Parse an Anthropic Message object into a provider-agnostic ModelResponse."""
    raw_text = ""
    tool_calls: List[ToolCall] = []

    for block in response.content:
        if block.type == "text":
            raw_text += block.text
        elif block.type == "tool_use":
            tool_calls.append(
                ToolCall(
                    tool_name=block.name,
                    arguments=block.input if isinstance(block.input, dict) else {},
                    call_id=block.id,
                )
            )

    return ModelResponse(raw_text=raw_text, tool_calls=tool_calls)


class AnthropicClient(LLMClient):
    """
    LLM client for Anthropic's Claude models.

    Wraps the official ``anthropic`` Python SDK. All Claude models support
    native tool calling, so this client always returns ``supports_native_tools()
    == True``.

    Parameters
    ----------
    model:
        Model name (e.g. ``"claude-3-5-sonnet-20241022"``).
    api_key:
        Anthropic API key. Falls back to ``ANTHROPIC_API_KEY`` env var.
    max_tokens:
        Maximum tokens in the response (default 4096).
    timeout:
        Request timeout in seconds (default 60).
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        timeout: float = 60.0,
    ) -> None:
        try:
            import anthropic as _anthropic  # noqa: F401
        except ImportError:
            raise ImportError(
                "The 'anthropic' package is required for AnthropicClient.\n"
                "Install it with: pip install 'toolproxy[anthropic]'\n"
                "or: pip install anthropic"
            )

        import anthropic

        self.model = model
        self._max_tokens = max_tokens
        self._timeout = timeout

        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._client = anthropic.Anthropic(api_key=resolved_key)
        self._async_client = anthropic.AsyncAnthropic(api_key=resolved_key)

    def supports_native_tools(self) -> bool:
        return True

    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        system_prompt, anthropic_messages = _convert_messages_to_anthropic(messages)

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "messages": anthropic_messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if tools:
            kwargs["tools"] = _convert_tools_to_anthropic(tools)

        try:
            response = self._client.messages.create(**kwargs)
        except Exception as exc:
            raise ModelError(f"Anthropic API error: {exc}") from exc

        return _parse_anthropic_response(response)

    async def agenerate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        system_prompt, anthropic_messages = _convert_messages_to_anthropic(messages)

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "messages": anthropic_messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if tools:
            kwargs["tools"] = _convert_tools_to_anthropic(tools)

        try:
            response = await self._async_client.messages.create(**kwargs)
        except Exception as exc:
            raise ModelError(f"Anthropic API error: {exc}") from exc

        return _parse_anthropic_response(response)

    async def astream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[StreamChunk]:
        system_prompt, anthropic_messages = _convert_messages_to_anthropic(messages)

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "messages": anthropic_messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if tools:
            kwargs["tools"] = _convert_tools_to_anthropic(tools)

        accumulated = ""
        try:
            async with self._async_client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    accumulated += text
                    yield StreamChunk(delta=text)
        except Exception as exc:
            raise ModelError(f"Anthropic streaming error: {exc}") from exc

        yield StreamChunk(done=True, content=accumulated)
