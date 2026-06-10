"""
Tool registry and @tool decorator for toolproxy.

Allows users to register Python callables as tools with automatic
Pydantic schema generation from type hints or explicit args_schema.
"""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable, Dict, Optional, Type, get_type_hints

from pydantic import BaseModel, create_model

from .exceptions import ToolNotFoundError


# ---------------------------------------------------------------------------
# ToolDefinition
# ---------------------------------------------------------------------------

@dataclass
class ToolDefinition:
    """Metadata + callable for a single registered tool."""

    name: str
    description: str
    callable: Callable[..., Any]
    args_schema: Type[BaseModel]

    def to_openai_schema(self) -> Dict[str, Any]:
        """
        Return an OpenAI-compatible function/tool schema dict.

        Compatible with OpenAI, OpenRouter, and most OpenAI-style providers.
        """
        schema = self.args_schema.model_json_schema()
        # Remove title from root and from nested properties for cleaner prompts
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    def to_prompt_description(self) -> str:
        """
        Return a human-readable description of the tool for emulated-mode prompts.
        """
        schema = self.args_schema.model_json_schema()
        props = schema.get("properties", {})
        required = schema.get("required", [])
        params_lines = []
        for param_name, param_info in props.items():
            req_marker = " (required)" if param_name in required else " (optional)"
            param_type = param_info.get("type", "any")
            desc = param_info.get("description", "")
            line = f"    - {param_name}: {param_type}{req_marker}"
            if desc:
                line += f" — {desc}"
            params_lines.append(line)
        params_str = "\n".join(params_lines) if params_lines else "    (no parameters)"
        return (
            f"Tool: {self.name}\n"
            f"Description: {self.description}\n"
            f"Parameters:\n{params_str}"
        )


# ---------------------------------------------------------------------------
# Schema auto-generation from function signature
# ---------------------------------------------------------------------------

def _build_args_schema(func: Callable[..., Any]) -> Type[BaseModel]:
    """
    Introspect *func*'s type hints and build a Pydantic model for its args.

    Only non-return, non-self/cls parameters are included. Parameters without
    type annotations default to `Any`.
    """
    hints = get_type_hints(func)
    hints.pop("return", None)
    sig = inspect.signature(func)
    fields: Dict[str, Any] = {}
    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue
        annotation = hints.get(param_name, Any)
        if param.default is inspect.Parameter.empty:
            fields[param_name] = (annotation, ...)
        else:
            fields[param_name] = (annotation, param.default)
    model_name = f"{func.__name__.capitalize()}Args"
    return create_model(model_name, **fields)  # type: ignore[call-overload]


# ---------------------------------------------------------------------------
# @tool decorator
# ---------------------------------------------------------------------------

def tool(
    func: Optional[Callable[..., Any]] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    args_schema: Optional[Type[BaseModel]] = None,
) -> Any:
    """
    Decorator that marks a Python callable as a toolproxy tool.

    Usage (auto-detected schema)::

        @tool
        def search_web(query: str, top_k: int = 5) -> str:
            \"\"\"Search the web for recent information.\"\"\"
            ...

    Usage (explicit schema)::

        class SearchArgs(BaseModel):
            query: str
            top_k: int = 5

        @tool(name="search_web", args_schema=SearchArgs, description="Search the web")
        def search_web_tool(args: SearchArgs) -> str:
            ...

    Returns the original function (unchanged), but attaches a
    `._tool_definition` attribute that ToolRegistry can read.
    """
    def _decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or fn.__name__
        tool_desc = description or (inspect.getdoc(fn) or "")
        schema = args_schema or _build_args_schema(fn)

        definition = ToolDefinition(
            name=tool_name,
            description=tool_desc,
            callable=fn,
            args_schema=schema,
        )

        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

        wrapper._tool_definition = definition  # type: ignore[attr-defined]
        return wrapper

    if func is not None:
        # Called as @tool (no parentheses)
        return _decorate(func)
    # Called as @tool(...) with arguments
    return _decorate


# ---------------------------------------------------------------------------
# ToolRegistry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """Stores and provides access to all registered tools."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, tool_or_definition: Any) -> None:
        """
        Register a tool.

        Accepts either:
        - A callable decorated with @tool (has ._tool_definition attribute).
        - A ToolDefinition instance directly.
        """
        if isinstance(tool_or_definition, ToolDefinition):
            defn = tool_or_definition
        elif hasattr(tool_or_definition, "_tool_definition"):
            defn = tool_or_definition._tool_definition
        else:
            raise ValueError(
                f"Cannot register '{tool_or_definition}': "
                "must be a @tool-decorated callable or a ToolDefinition."
            )
        if defn.name in self._tools:
            raise ValueError(f"A tool named '{defn.name}' is already registered.")
        self._tools[defn.name] = defn

    def get(self, name: str) -> ToolDefinition:
        """Return the ToolDefinition for *name*, raising ToolNotFoundError if absent."""
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(name, available=list(self._tools.keys()))

    def list_tools(self) -> list[ToolDefinition]:
        """Return all registered ToolDefinitions."""
        return list(self._tools.values())

    def to_openai_schema(self) -> list[Dict[str, Any]]:
        """Return all tools as a list of OpenAI-compatible tool schemas."""
        return [t.to_openai_schema() for t in self._tools.values()]

    def to_prompt_description(self) -> str:
        """Return a multi-tool prompt block for emulated mode."""
        if not self._tools:
            return "No tools available."
        blocks = [t.to_prompt_description() for t in self._tools.values()]
        return "\n\n".join(blocks)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
