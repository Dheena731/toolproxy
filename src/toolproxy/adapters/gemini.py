"""
GeminiClient — Gemini models via Google's OpenAI-compatible endpoint.

Google exposes Gemini through an OpenAI-compatible API, so this client is
a thin wrapper around OpenAIClient with a different base URL and API key
environment variable.

Requires only ``httpx`` (already a toolproxy dependency). No Google SDK needed.

Usage::

    from toolproxy import UniversalAgent

    agent = UniversalAgent(
        model="gemini/gemini-1.5-pro",
        api_key="AIza...",    # or set GEMINI_API_KEY env var
        tools=[...],
    )

Supported model prefixes:
    ``gemini/gemini-1.5-pro``
    ``gemini/gemini-1.5-flash``
    ``gemini/gemini-2.0-flash``
    ``gemini/gemini-2.5-pro``
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from ..llm_client import OpenAIClient


# Google's OpenAI-compatible endpoint
_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

# Gemini models that support native function calling
_GEMINI_NATIVE_TOOL_MODELS = {
    "gemini-1.5-pro",
    "gemini-1.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
}


def _gemini_supports_tools(model: str) -> bool:
    lower = model.lower()
    return any(m in lower for m in _GEMINI_NATIVE_TOOL_MODELS)


class GeminiClient(OpenAIClient):
    """
    LLM client for Google Gemini via the OpenAI-compatible endpoint.

    Inherits all sync/async/streaming behaviour from ``OpenAIClient``.
    Only the base URL and API key source differ.

    Parameters
    ----------
    model:
        Gemini model name (e.g. ``"gemini-1.5-pro"``).
    api_key:
        Google/Gemini API key. Falls back to ``GEMINI_API_KEY`` then
        ``GOOGLE_API_KEY`` environment variables.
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
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        )
        super().__init__(
            model=model,
            api_key=resolved_key,
            base_url=_GEMINI_BASE_URL,
            native_tools=_gemini_supports_tools(model),
            timeout=timeout,
        )
