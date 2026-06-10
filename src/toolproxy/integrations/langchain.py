"""
LangChain Tool Bridge — toolproxy v0.5

Converts between LangChain tools and toolproxy ToolDefinitions, so you can:

1. Use LangChain tools inside a toolproxy UniversalAgent::

    from langchain_community.tools import WikipediaQueryRun
    from toolproxy.integrations.langchain import from_langchain_tool

    lc_tool = WikipediaQueryRun(...)
    tp_defn = from_langchain_tool(lc_tool)
    agent = UniversalAgent(model="...", tools=[tp_defn])

2. Use toolproxy tools inside a LangChain agent::

    from toolproxy import tool
    from toolproxy.integrations.langchain import to_langchain_tool

    @tool
    def get_weather(city: str) -> str:
        "Get weather for a city."
        return f"Sunny in {city}"

    lc_tool = to_langchain_tool(get_weather)
    # Use lc_tool in any LangChain agent

Both functions raise a clean ImportError if langchain-core is not installed,
rather than crashing at import time.

Install:
    pip install langchain-core
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Type

from pydantic import BaseModel, create_model

if TYPE_CHECKING:
    from ..tools import ToolDefinition


def _require_langchain() -> Any:
    """Lazily import langchain-core; raise a helpful error if absent."""
    try:
        import langchain_core  # noqa: F401
        return langchain_core
    except ImportError as exc:
        raise ImportError(
            "langchain-core is required for the LangChain bridge. "
            "Install it with: pip install langchain-core"
        ) from exc


# ---------------------------------------------------------------------------
# LangChain → toolproxy
# ---------------------------------------------------------------------------

def from_langchain_tool(lc_tool: Any) -> "ToolDefinition":
    """
    Convert a LangChain ``BaseTool`` to a toolproxy ``ToolDefinition``.

    The resulting ToolDefinition can be passed directly to ``UniversalAgent``
    via ``tools=[...]`` or ``agent.add_tool(...)``.

    Parameters
    ----------
    lc_tool:
        Any object that inherits from ``langchain_core.tools.BaseTool``
        and implements ``_run(input: str) -> str``.

    Returns
    -------
    ToolDefinition
        A toolproxy tool definition wrapping the LangChain tool.
    """
    _require_langchain()
    from langchain_core.tools import BaseTool  # type: ignore[import-untyped]
    from ..tools import ToolDefinition

    if not isinstance(lc_tool, BaseTool):
        raise TypeError(
            f"Expected a LangChain BaseTool, got {type(lc_tool).__name__}. "
            "Make sure you pass a langchain_core.tools.BaseTool instance."
        )

    tool_name: str = lc_tool.name
    tool_desc: str = lc_tool.description or ""

    # Build a simple one-argument Pydantic schema
    # LangChain's _run() typically accepts a single string "input"
    # but may also accept structured args via args_schema.
    if hasattr(lc_tool, "args_schema") and lc_tool.args_schema is not None:
        schema: Type[BaseModel] = lc_tool.args_schema
    else:
        schema = create_model(
            f"{tool_name.capitalize()}Args",
            query=(str, ...),
        )  # type: ignore[call-overload]

    def _callable(**kwargs: Any) -> str:
        # If the tool has structured args, pass them; otherwise join as string
        if hasattr(lc_tool, "args_schema") and lc_tool.args_schema is not None:
            return lc_tool._run(**kwargs)
        # Fallback: join all values into a single string
        query = " ".join(str(v) for v in kwargs.values())
        return lc_tool._run(query)

    return ToolDefinition(
        name=tool_name,
        description=tool_desc,
        callable=_callable,
        args_schema=schema,
    )


# ---------------------------------------------------------------------------
# toolproxy → LangChain
# ---------------------------------------------------------------------------

def to_langchain_tool(tp_tool: Any) -> Any:
    """
    Convert a toolproxy tool (``@tool``-decorated callable or ``ToolDefinition``)
    to a LangChain ``BaseTool`` subclass instance.

    The resulting tool can be passed to any LangChain agent or chain.

    Parameters
    ----------
    tp_tool:
        A ``@tool``-decorated callable (has ``._tool_definition`` attribute)
        or a ``ToolDefinition`` instance directly.

    Returns
    -------
    BaseTool
        A LangChain tool wrapping the toolproxy definition.
    """
    _require_langchain()
    from langchain_core.tools import BaseTool  # type: ignore[import-untyped]
    from ..tools import ToolDefinition

    if isinstance(tp_tool, ToolDefinition):
        defn: ToolDefinition = tp_tool
    elif hasattr(tp_tool, "_tool_definition"):
        defn = tp_tool._tool_definition
    else:
        raise TypeError(
            f"Expected a @tool-decorated callable or ToolDefinition, "
            f"got {type(tp_tool).__name__}."
        )

    # Build the LangChain tool class dynamically
    _defn = defn  # capture for closure

    class _ToolproxyLangChainTool(BaseTool):
        name: str = _defn.name
        description: str = _defn.description
        args_schema: Optional[Type[BaseModel]] = _defn.args_schema

        def _run(self, *args: Any, **kwargs: Any) -> str:
            # Validate + call
            validated = _defn.args_schema.model_validate(kwargs)
            result = _defn.callable(**validated.model_dump())
            return str(result)

        async def _arun(self, *args: Any, **kwargs: Any) -> str:
            import asyncio
            import inspect

            validated = _defn.args_schema.model_validate(kwargs)
            result = _defn.callable(**validated.model_dump())
            if inspect.isawaitable(result):
                result = await result
            return str(result)

    tool_instance = _ToolproxyLangChainTool()
    return tool_instance


# ---------------------------------------------------------------------------
# Batch conversion helpers
# ---------------------------------------------------------------------------

def from_langchain_tools(lc_tools: list) -> list:
    """Convert a list of LangChain tools to toolproxy ToolDefinitions."""
    return [from_langchain_tool(t) for t in lc_tools]


def to_langchain_tools(tp_tools: list) -> list:
    """Convert a list of toolproxy tools to LangChain BaseTool instances."""
    return [to_langchain_tool(t) for t in tp_tools]
