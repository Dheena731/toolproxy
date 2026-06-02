"""
CohereClient — Command R+ via Cohere's OpenAI-compatible v2 API.

Cohere's v2 API is OpenAI-compatible, so this is a thin wrapper around
OpenAIClient.

No extra packages required beyond ``httpx``.

Usage::

    from toolproxy import UniversalAgent

    agent = UniversalAgent(
        model="cohere/command-r-plus",
        tools=[...],
    )
    # Set CO_API_KEY or COHERE_API_KEY in your environment.

Supported models:
    cohere/command-r-plus         (native tool calling)
    cohere/command-r              (native tool calling)
    cohere/command-r-plus-08-2024
    cohere/command-r-08-2024
"""
from __future__ import annotations

import os
from typing import Optional

from ..llm_client import OpenAIClient

_COHERE_BASE_URL = "https://api.cohere.com/compatibility/v1"

_COHERE_NATIVE_TOOL_MODELS = {
    "command-r-plus",
    "command-r",
    "command-r-plus-08-2024",
    "command-r-08-2024",
    "command-r7b-12-2024",
}


def _cohere_supports_tools(model: str) -> bool:
    lower = model.lower()
    return any(m in lower for m in _COHERE_NATIVE_TOOL_MODELS)


class CohereClient(OpenAIClient):
    """
    LLM client for Cohere via the OpenAI-compatible v2 API.

    Inherits all sync/async/streaming behaviour from ``OpenAIClient``.

    Parameters
    ----------
    model:
        Cohere model name (e.g. ``"command-r-plus"``).
    api_key:
        Cohere API key. Falls back to ``CO_API_KEY`` then
        ``COHERE_API_KEY`` environment variables.
    timeout:
        Request timeout in seconds (default 60).
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        resolved_key = (
            api_key
            or os.environ.get("CO_API_KEY")
            or os.environ.get("COHERE_API_KEY")
            or ""
        )
        super().__init__(
            model=model,
            api_key=resolved_key,
            base_url=_COHERE_BASE_URL,
            native_tools=_cohere_supports_tools(model),
            timeout=timeout,
        )
