"""
GroqClient — fast LLM inference via Groq's OpenAI-compatible API.

Groq exposes an OpenAI-compatible endpoint, so this is a thin wrapper
around OpenAIClient with Groq's base URL and API key source.

No extra packages required beyond ``httpx``.

Usage::

    from toolproxy import UniversalAgent

    agent = UniversalAgent(
        model="groq/llama-3.3-70b-versatile",
        tools=[...],
    )
    # Set GROQ_API_KEY in your environment.

Popular Groq models:
    groq/llama-3.3-70b-versatile
    groq/llama-3.1-8b-instant
    groq/mixtral-8x7b-32768
    groq/gemma2-9b-it
    groq/qwen-qwq-32b
"""
from __future__ import annotations

import os
from typing import Optional

from ..llm_client import OpenAIClient

_GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Groq models with confirmed native tool calling
_GROQ_NATIVE_TOOL_MODELS = {
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
    "qwen-qwq-32b",
    "llama3-70b-8192",
    "llama3-8b-8192",
    "llama-3.3-70b-specdec",
}


def _groq_supports_tools(model: str) -> bool:
    lower = model.lower()
    return any(m in lower for m in _GROQ_NATIVE_TOOL_MODELS)


class GroqClient(OpenAIClient):
    """
    LLM client for Groq's ultra-low-latency inference API.

    Inherits all sync/async/streaming behaviour from ``OpenAIClient``.

    Parameters
    ----------
    model:
        Groq model name (e.g. ``"llama-3.3-70b-versatile"``).
    api_key:
        Groq API key. Falls back to ``GROQ_API_KEY`` environment variable.
    timeout:
        Request timeout in seconds (default 60).
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        resolved_key = api_key or os.environ.get("GROQ_API_KEY", "")
        super().__init__(
            model=model,
            api_key=resolved_key,
            base_url=_GROQ_BASE_URL,
            native_tools=_groq_supports_tools(model),
            timeout=timeout,
        )
