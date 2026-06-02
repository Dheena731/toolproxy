"""
LLM client abstraction layer for toolproxy.

Provides a common interface (LLMClient) over different backends:
- OpenRouterClient  (OpenRouter via OpenAI-compatible API)
- OpenAIClient      (Direct OpenAI or OpenAI-compatible endpoint)
- OllamaClient      (Local Ollama server)
- MockClient        (For testing without real API keys)

All clients expose both a synchronous API (generate) and an async API
(agenerate / astream) for use with asyncio-based applications.

Factory function:
    get_client(model, **kwargs) -> LLMClient
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from .config import model_supports_native_tools
from .exceptions import ModelError
from .schemas import Message, StreamChunk, ToolCall


# ---------------------------------------------------------------------------
# Provider-agnostic response
# ---------------------------------------------------------------------------

class ModelResponse:
    """
    Provider-agnostic response from an LLM.

    raw_text        — the plain-text content of the response (may be empty if
                      the model produced only tool calls).
    tool_calls      — list of native ToolCall objects (empty if none).
    raw             — the full provider response dict, for debugging.
    """

    def __init__(
        self,
        raw_text: str = "",
        tool_calls: Optional[List[ToolCall]] = None,
        raw: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.raw_text = raw_text
        self.tool_calls: List[ToolCall] = tool_calls or []
        self.raw = raw or {}

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class LLMClient(ABC):
    """Abstract interface all LLM clients must implement."""

    # ------------------------------------------------------------------
    # Sync API (required)
    # ------------------------------------------------------------------

    @abstractmethod
    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        """
        Send *messages* to the model and return a ModelResponse.

        If *tools* is provided and the backend supports native tools, pass
        them to the provider; otherwise ignore.
        """

    @abstractmethod
    def supports_native_tools(self) -> bool:
        """Return True if this client/model supports native tool calling."""

    # ------------------------------------------------------------------
    # Async API (optional — default falls back to sync in a thread)
    # ------------------------------------------------------------------

    async def agenerate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        """
        Async version of ``generate``.

        Subclasses should override this with a true async implementation.
        The default falls back to the synchronous ``generate`` via
        ``asyncio.to_thread`` so existing clients get async for free.
        """
        import asyncio
        return await asyncio.to_thread(self.generate, messages, tools)

    async def astream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream ``StreamChunk`` events for the model response.

        The default implementation calls ``agenerate`` and yields a single
        ``StreamChunk`` with the full text, then a done chunk.
        Subclasses should override with real SSE streaming.
        """
        response = await self.agenerate(messages, tools)
        if response.has_tool_calls:
            for tc in response.tool_calls:
                yield StreamChunk(tool_call=tc)
        else:
            # Simulate character-level streaming for the default fallback
            text = response.raw_text or ""
            for ch in text:
                yield StreamChunk(delta=ch)
        yield StreamChunk(done=True, content=response.raw_text or "")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _messages_to_openai(messages: List[Message]) -> List[Dict[str, Any]]:
    """Convert internal Message objects to OpenAI chat format."""
    result = []
    for msg in messages:
        d: Dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.role == "tool":
            d["tool_call_id"] = msg.tool_call_id or "unknown"
            d["name"] = msg.tool_name or "unknown"
        result.append(d)
    return result


def _parse_native_tool_calls(raw_calls: List[Dict[str, Any]]) -> List[ToolCall]:
    """Parse OpenAI-format tool_calls into internal ToolCall objects."""
    parsed = []
    for c in raw_calls:
        fn = c.get("function", {})
        try:
            args = json.loads(fn.get("arguments", "{}"))
        except json.JSONDecodeError:
            args = {}
        parsed.append(
            ToolCall(
                tool_name=fn.get("name", ""),
                arguments=args,
                call_id=c.get("id"),
            )
        )
    return parsed


def _parse_openai_response(data: Dict[str, Any]) -> ModelResponse:
    """Parse a standard OpenAI-format chat completion response dict."""
    choices = data.get("choices", [])
    if not choices:
        raise ModelError("No choices in model response.")
    msg = choices[0].get("message", {})
    raw_text = msg.get("content") or ""
    native_calls = msg.get("tool_calls") or []
    tool_calls = _parse_native_tool_calls(native_calls) if native_calls else []
    return ModelResponse(raw_text=raw_text, tool_calls=tool_calls, raw=data)


# ---------------------------------------------------------------------------
# OpenRouter client  (uses OpenAI-compatible REST API)
# ---------------------------------------------------------------------------

class OpenRouterClient(LLMClient):
    """
    Client for the OpenRouter API.

    Reads OPENROUTER_API_KEY from the environment unless *api_key* is given.
    Native tool support is determined by the MODEL_TOOL_SUPPORT map (see config).
    """

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        native_tools: Optional[bool] = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self._api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self._native_tools = (
            native_tools
            if native_tools is not None
            else model_supports_native_tools(model)
        )
        self._timeout = timeout

    def supports_native_tools(self) -> bool:
        return self._native_tools

    def _build_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/toolproxy",
            "X-Title": "toolproxy",
        }

    def _build_body(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": _messages_to_openai(messages),
        }
        if tools and self._native_tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if stream:
            body["stream"] = True
        return body

    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        try:
            resp = httpx.post(
                f"{self.BASE_URL}/chat/completions",
                headers=self._build_headers(),
                json=self._build_body(messages, tools),
                timeout=self._timeout,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ModelError(f"HTTP {exc.response.status_code}: {exc.response.text}") from exc
        except httpx.RequestError as exc:
            raise ModelError(f"Request failed: {exc}") from exc

        return _parse_openai_response(resp.json())

    async def agenerate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            try:
                resp = await client.post(
                    f"{self.BASE_URL}/chat/completions",
                    headers=self._build_headers(),
                    json=self._build_body(messages, tools),
                )
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ModelError(f"HTTP {exc.response.status_code}: {exc.response.text}") from exc
            except httpx.RequestError as exc:
                raise ModelError(f"Request failed: {exc}") from exc

        return _parse_openai_response(resp.json())

    async def astream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream tokens from OpenRouter using SSE (Server-Sent Events)."""
        body = self._build_body(messages, tools, stream=True)
        accumulated = ""

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST",
                f"{self.BASE_URL}/chat/completions",
                headers=self._build_headers(),
                json=body,
            ) as resp:
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise ModelError(f"HTTP {exc.response.status_code}: {exc.response.text}") from exc

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk_data.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    token = delta.get("content") or ""
                    if token:
                        accumulated += token
                        yield StreamChunk(delta=token)

        yield StreamChunk(done=True, content=accumulated)


# ---------------------------------------------------------------------------
# OpenAI client  (direct OpenAI or any OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------

class OpenAIClient(LLMClient):
    """
    Client for OpenAI or any OpenAI-compatible endpoint (e.g., Together, Anyscale).
    """

    DEFAULT_BASE_URL = "https://api.openai.com/v1"

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        native_tools: Optional[bool] = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._base_url = (base_url or self.DEFAULT_BASE_URL).rstrip("/")
        self._native_tools = (
            native_tools
            if native_tools is not None
            else model_supports_native_tools(model)
        )
        self._timeout = timeout

    def supports_native_tools(self) -> bool:
        return self._native_tools

    def _build_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _build_body(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": _messages_to_openai(messages),
        }
        if tools and self._native_tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if stream:
            body["stream"] = True
        return body

    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        try:
            resp = httpx.post(
                f"{self._base_url}/chat/completions",
                headers=self._build_headers(),
                json=self._build_body(messages, tools),
                timeout=self._timeout,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ModelError(f"HTTP {exc.response.status_code}: {exc.response.text}") from exc
        except httpx.RequestError as exc:
            raise ModelError(f"Request failed: {exc}") from exc

        return _parse_openai_response(resp.json())

    async def agenerate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            try:
                resp = await client.post(
                    f"{self._base_url}/chat/completions",
                    headers=self._build_headers(),
                    json=self._build_body(messages, tools),
                )
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ModelError(f"HTTP {exc.response.status_code}: {exc.response.text}") from exc
            except httpx.RequestError as exc:
                raise ModelError(f"Request failed: {exc}") from exc

        return _parse_openai_response(resp.json())

    async def astream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream tokens from OpenAI-compatible endpoint using SSE."""
        body = self._build_body(messages, tools, stream=True)
        accumulated = ""

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST",
                f"{self._base_url}/chat/completions",
                headers=self._build_headers(),
                json=body,
            ) as resp:
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise ModelError(f"HTTP {exc.response.status_code}: {exc.response.text}") from exc

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk_data.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    token = delta.get("content") or ""
                    if token:
                        accumulated += token
                        yield StreamChunk(delta=token)

        yield StreamChunk(done=True, content=accumulated)


# ---------------------------------------------------------------------------
# Ollama client  (local HTTP server, tool support = False by default)
# ---------------------------------------------------------------------------

class OllamaClient(LLMClient):
    """
    Client for a local Ollama server.

    Default base URL: http://localhost:11434
    Tool calling: disabled by default (emulated mode).
    """

    DEFAULT_BASE_URL = "http://localhost:11434"

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        native_tools: bool = False,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self._base_url = (base_url or self.DEFAULT_BASE_URL).rstrip("/")
        self._native_tools = native_tools
        self._timeout = timeout

    def supports_native_tools(self) -> bool:
        return self._native_tools

    def _build_body(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": _messages_to_openai(messages),
            "stream": stream,
        }
        if tools and self._native_tools:
            body["tools"] = tools
        return body

    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        try:
            resp = httpx.post(
                f"{self._base_url}/api/chat",
                json=self._build_body(messages, tools, stream=False),
                timeout=self._timeout,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ModelError(f"HTTP {exc.response.status_code}: {exc.response.text}") from exc
        except httpx.RequestError as exc:
            raise ModelError(f"Request failed: {exc}") from exc

        data = resp.json()
        msg = data.get("message", {})
        raw_text = msg.get("content") or ""
        return ModelResponse(raw_text=raw_text, raw=data)

    async def agenerate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            try:
                resp = await client.post(
                    f"{self._base_url}/api/chat",
                    json=self._build_body(messages, tools, stream=False),
                )
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ModelError(f"HTTP {exc.response.status_code}: {exc.response.text}") from exc
            except httpx.RequestError as exc:
                raise ModelError(f"Request failed: {exc}") from exc

        data = resp.json()
        msg = data.get("message", {})
        raw_text = msg.get("content") or ""
        return ModelResponse(raw_text=raw_text, raw=data)

    async def astream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream tokens from Ollama's NDJSON streaming API."""
        accumulated = ""

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST",
                f"{self._base_url}/api/chat",
                json=self._build_body(messages, tools, stream=True),
            ) as resp:
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise ModelError(f"HTTP {exc.response.status_code}: {exc.response.text}") from exc

                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk_data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    token = chunk_data.get("message", {}).get("content") or ""
                    if token:
                        accumulated += token
                        yield StreamChunk(delta=token)

                    if chunk_data.get("done"):
                        break

        yield StreamChunk(done=True, content=accumulated)


# ---------------------------------------------------------------------------
# Mock client  (for testing / demos without real API)
# ---------------------------------------------------------------------------

class MockClient(LLMClient):
    """
    A mock LLM client for unit tests.

    Provide a list of pre-programmed responses; each call pops the next one.
    Responses can be raw text strings or ModelResponse objects.

    Both sync (generate) and async (agenerate / astream) are supported.
    """

    def __init__(
        self,
        responses: Optional[List[Any]] = None,
        native_tools: bool = False,
    ) -> None:
        self._responses: List[Any] = list(responses or [])
        self._native_tools = native_tools
        self.call_count = 0
        self.call_history: List[List[Message]] = []

    def supports_native_tools(self) -> bool:
        return self._native_tools

    def _next_response(self, messages: List[Message]) -> ModelResponse:
        self.call_history.append(messages)
        self.call_count += 1
        if not self._responses:
            return ModelResponse(raw_text='{"type": "final", "content": "No more responses."}')
        resp = self._responses.pop(0)
        if isinstance(resp, ModelResponse):
            return resp
        return ModelResponse(raw_text=str(resp))

    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        return self._next_response(messages)

    async def agenerate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        return self._next_response(messages)

    async def astream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[StreamChunk]:
        """Yield StreamChunks character by character from the mock response."""
        response = self._next_response(messages)
        if response.has_tool_calls:
            for tc in response.tool_calls:
                yield StreamChunk(tool_call=tc)
        else:
            for ch in (response.raw_text or ""):
                yield StreamChunk(delta=ch)
        yield StreamChunk(done=True, content=response.raw_text or "")


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------

def get_client(
    model: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    native_tools: Optional[bool] = None,
) -> LLMClient:
    """
    Create and return the appropriate LLMClient for *model*.

    Model routing (checked in order):
    - ``openrouter/``  → OpenRouterClient
    - ``ollama/``      → OllamaClient
    - ``mock/``        → MockClient (for testing)
    - ``anthropic/``   → AnthropicClient  (needs ``anthropic`` pkg)
    - ``gemini/``      → GeminiClient     (Google's OpenAI-compat endpoint)
    - ``groq/``        → GroqClient       (Groq OpenAI-compat endpoint)
    - ``cohere/``      → CohereClient     (Cohere v2 OpenAI-compat endpoint)
    - ``azure/``       → AzureOpenAIClient
    - *(no prefix)*   → OpenAIClient
    """
    if model.startswith("openrouter/"):
        actual_model = model[len("openrouter/"):]
        return OpenRouterClient(
            model=actual_model,
            api_key=api_key,
            native_tools=native_tools,
        )
    if model.startswith("ollama/"):
        actual_model = model[len("ollama/"):]
        return OllamaClient(
            model=actual_model,
            base_url=base_url,
            native_tools=native_tools or False,
        )
    if model.startswith("mock/"):
        return MockClient(native_tools=native_tools or False)

    # v0.3 adapters — imported lazily to avoid hard deps
    if model.startswith("anthropic/"):
        from .adapters.anthropic import AnthropicClient
        actual_model = model[len("anthropic/"):]
        return AnthropicClient(model=actual_model, api_key=api_key)

    if model.startswith("gemini/"):
        from .adapters.gemini import GeminiClient
        actual_model = model[len("gemini/"):]
        return GeminiClient(model=actual_model, api_key=api_key)

    if model.startswith("groq/"):
        from .adapters.groq import GroqClient
        actual_model = model[len("groq/"):]
        return GroqClient(model=actual_model, api_key=api_key)

    if model.startswith("cohere/"):
        from .adapters.cohere import CohereClient
        actual_model = model[len("cohere/"):]
        return CohereClient(model=actual_model, api_key=api_key)

    if model.startswith("azure/"):
        from .adapters.azure import AzureOpenAIClient
        actual_model = model[len("azure/"):]
        return AzureOpenAIClient(
            model=actual_model,
            api_key=api_key,
            endpoint=base_url,
            native_tools=native_tools,
        )

    # Default: OpenAI-compatible
    return OpenAIClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        native_tools=native_tools,
    )
