"""
AzureOpenAIClient — GPT models via Azure OpenAI Service.

Wraps the Azure variant of the OpenAI-compatible API. The key differences
from the standard OpenAI client are:

- Endpoint is per-deployment (not per-model).
- Authentication uses an ``api-key`` header (or AAD Bearer token).
- Requires an ``api-version`` query parameter.

No extra packages required beyond ``httpx``.

Usage::

    from toolproxy import UniversalAgent

    agent = UniversalAgent(
        model="azure/gpt-4o",
        base_url="https://<your-resource>.openai.azure.com/openai/deployments/<deployment>",
        api_key="<azure-api-key>",
        tools=[...],
    )

    # Or via environment variables:
    # AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT

Environment variables:
    AZURE_OPENAI_API_KEY      — API key
    AZURE_OPENAI_ENDPOINT     — e.g. https://<resource>.openai.azure.com
    AZURE_OPENAI_DEPLOYMENT   — deployment name (model alias in Azure)
    AZURE_OPENAI_API_VERSION  — API version (default: 2024-10-21)
"""
from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from ..llm_client import (
    LLMClient,
    ModelResponse,
    _messages_to_openai,
    _parse_native_tool_calls,
    _parse_openai_response,
)
from ..schemas import Message, StreamChunk, ToolCall
from ..exceptions import ModelError
from ..config import model_supports_native_tools

_DEFAULT_API_VERSION = "2024-10-21"


class AzureOpenAIClient(LLMClient):
    """
    LLM client for Azure OpenAI Service.

    Parameters
    ----------
    model:
        Model / deployment name (e.g. ``"gpt-4o"``).
    api_key:
        Azure OpenAI API key. Falls back to ``AZURE_OPENAI_API_KEY``.
    endpoint:
        Azure resource endpoint (e.g. ``https://<resource>.openai.azure.com``).
        Falls back to ``AZURE_OPENAI_ENDPOINT``.
    deployment:
        Deployment name. Defaults to *model* if not specified.
        Falls back to ``AZURE_OPENAI_DEPLOYMENT``.
    api_version:
        Azure API version string. Defaults to ``"2024-10-21"``.
    native_tools:
        Override native tool-calling detection.
    timeout:
        Request timeout in seconds.
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        deployment: Optional[str] = None,
        api_version: str = _DEFAULT_API_VERSION,
        native_tools: Optional[bool] = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self._api_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY", "")
        self._endpoint = (
            endpoint
            or os.environ.get("AZURE_OPENAI_ENDPOINT", "")
        ).rstrip("/")
        self._deployment = (
            deployment
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
            or model
        )
        self._api_version = api_version
        self._native_tools = (
            native_tools if native_tools is not None else model_supports_native_tools(model)
        )
        self._timeout = timeout

    def _chat_url(self) -> str:
        return (
            f"{self._endpoint}/openai/deployments/{self._deployment}"
            f"/chat/completions?api-version={self._api_version}"
        )

    def _headers(self) -> Dict[str, str]:
        return {
            "api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _body(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"messages": _messages_to_openai(messages)}
        if tools and self._native_tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if stream:
            body["stream"] = True
        return body

    def supports_native_tools(self) -> bool:
        return self._native_tools

    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        try:
            resp = httpx.post(
                self._chat_url(),
                headers=self._headers(),
                json=self._body(messages, tools),
                timeout=self._timeout,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ModelError(f"Azure HTTP {exc.response.status_code}: {exc.response.text}") from exc
        except httpx.RequestError as exc:
            raise ModelError(f"Azure request failed: {exc}") from exc

        return _parse_openai_response(resp.json())

    async def agenerate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ModelResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            try:
                resp = await client.post(
                    self._chat_url(),
                    headers=self._headers(),
                    json=self._body(messages, tools),
                )
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ModelError(f"Azure HTTP {exc.response.status_code}: {exc.response.text}") from exc
            except httpx.RequestError as exc:
                raise ModelError(f"Azure request failed: {exc}") from exc

        return _parse_openai_response(resp.json())

    async def astream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[StreamChunk]:
        accumulated = ""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST",
                self._chat_url(),
                headers=self._headers(),
                json=self._body(messages, tools, stream=True),
            ) as resp:
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise ModelError(
                        f"Azure HTTP {exc.response.status_code}: {exc.response.text}"
                    ) from exc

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
                    token = choices[0].get("delta", {}).get("content") or ""
                    if token:
                        accumulated += token
                        yield StreamChunk(delta=token)

        yield StreamChunk(done=True, content=accumulated)
