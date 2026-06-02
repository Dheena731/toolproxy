"""
Configuration for toolproxy.

Includes AgentConfig, ExecutionPolicy, the MODEL_TOOL_SUPPORT capability map,
and an async ``probe_tool_support()`` helper that can dynamically detect
whether a model/endpoint truly supports native tool calling.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Execution policy constants
# ---------------------------------------------------------------------------
POLICY_ALLOW_ALL = "allow_all"
POLICY_ALLOW_ONLY = "allow_only"
POLICY_CONFIRM_BEFORE = "confirm_before"

# ---------------------------------------------------------------------------
# Known model → native tool-calling support map
# Models not listed here default to False (emulated mode).
# Keys use lowercase and may include partial prefixes.
# ---------------------------------------------------------------------------
MODEL_TOOL_SUPPORT: Dict[str, bool] = {
    # OpenAI
    "gpt-4o": True,
    "gpt-4o-mini": True,
    "gpt-4-turbo": True,
    "gpt-4": True,
    "gpt-3.5-turbo": True,
    # Anthropic (via OpenRouter or direct)
    "claude-3-5-sonnet": True,
    "claude-3-5-haiku": True,
    "claude-3-opus": True,
    "claude-3-sonnet": True,
    "claude-3-haiku": True,
    # Google (via OpenRouter)
    "gemini-pro": True,
    "gemini-1.5-pro": True,
    "gemini-1.5-flash": True,
    "gemini-2": True,
    # Meta / Llama (typically no native tool calling through OpenRouter free tier)
    "llama-3": False,
    "llama-2": False,
    "mistral": False,
    "mixtral": False,
    # Qwen / DeepSeek free tier
    "deepseek": False,
    "qwen": False,
}


def model_supports_native_tools(model: str) -> bool:
    """
    Check whether *model* supports native tool/function calling.

    Performs a case-insensitive substring search against MODEL_TOOL_SUPPORT.
    Returns False for unknown models (safe default → emulated mode).
    """
    lower = model.lower()
    for key, supported in MODEL_TOOL_SUPPORT.items():
        if key in lower:
            return supported
    return False


# ---------------------------------------------------------------------------
# Dynamic capability probe
# ---------------------------------------------------------------------------

# Simple JSON cache stored alongside the package data (or the user's home dir)
_CACHE_PATH = Path(os.environ.get("TOOLPROXY_CACHE_DIR", Path.home() / ".toolproxy")) / "capability_cache.json"
_CACHE_TTL_SECONDS = 86_400  # 24 hours


def _load_cache() -> Dict[str, Any]:
    """Load the capability cache from disk, returning {} on any error."""
    try:
        if _CACHE_PATH.exists():
            return json.loads(_CACHE_PATH.read_text())
    except Exception:
        pass
    return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    """Persist *cache* to disk, silently ignoring write errors."""
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(json.dumps(cache, indent=2))
    except Exception:
        pass


async def probe_tool_support(
    client: Any,  # LLMClient — circular import avoided via Any
    cache_key: Optional[str] = None,
    force: bool = False,
) -> bool:
    """
    Dynamically probe whether *client*'s model supports native tool calling.

    Strategy
    --------
    1. Check the in-memory / on-disk cache (TTL: 24 h) unless ``force=True``.
    2. Send a minimal tool-schema test request (a dummy ``ping`` tool).
    3. If the response contains tool_calls → native mode supported.
    4. If the response is plain text or the provider returns an error
       indicating unsupported features → emulated mode.
    5. Cache and return the result.

    Parameters
    ----------
    client:
        Any LLMClient instance.
    cache_key:
        Optional cache key string (defaults to ``client.model``).
    force:
        If True, bypass the cache and always probe live.
    """
    from .schemas import Message  # local import to avoid circular

    key = cache_key or getattr(client, "model", "unknown")
    now = time.time()

    if not force:
        cache = _load_cache()
        entry = cache.get(key)
        if entry and (now - entry.get("ts", 0)) < _CACHE_TTL_SECONDS:
            return bool(entry["supported"])

    # Minimal probe: ask model to call a trivial "ping" tool
    _PING_TOOL = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "A diagnostic ping.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
    ]
    probe_messages = [
        Message(role="user", content="ping"),
    ]

    supported = False
    try:
        response = await client.agenerate(probe_messages, tools=_PING_TOOL)
        supported = response.has_tool_calls
    except Exception:
        # Any error → assume no native tool support (safe default)
        supported = False

    # Persist to cache
    cache = _load_cache()
    cache[key] = {"supported": supported, "ts": now}
    _save_cache(cache)

    return supported


# ---------------------------------------------------------------------------
# Agent configuration
# ---------------------------------------------------------------------------

class ExecutionPolicy(BaseModel):
    """Defines what tools the executor is allowed to run."""

    mode: Literal["allow_all", "allow_only", "confirm_before"] = "allow_all"
    allowed_tools: list[str] = Field(default_factory=list)
    confirm_tools: list[str] = Field(default_factory=list)


class AgentConfig(BaseModel):
    """Full configuration for a UniversalAgent instance."""

    model: str
    api_key: str | None = None
    base_url: str | None = None

    # Capability override
    mode: Literal["auto", "native_only", "emulated_only"] = "auto"

    # Loop settings
    max_steps: int = Field(default=10, ge=1)

    # Execution policy
    execution_policy: ExecutionPolicy = Field(default_factory=ExecutionPolicy)

    # Tracing
    return_trace: bool = False

    # Retry attempts for schema parsing in emulated mode
    parse_retries: int = Field(default=3, ge=1)
