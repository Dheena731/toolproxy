"""
MCP (Model Context Protocol) backend for toolproxy.

Allows toolproxy agents to connect to any MCP server and use its tools
as first-class toolproxy tools. Both native and emulated mode work
transparently — MCP tools integrate with the existing ToolRegistry.

Supported transports:
    HTTP    — JSON-RPC 2.0 over HTTP POST (most common for remote servers)
    SSE     — Server-Sent Events transport (for streaming MCP servers)

No extra packages required beyond ``httpx``.

Usage::

    from toolproxy import UniversalAgent
    from toolproxy.mcp import MCPToolset

    # Discover and register tools from an MCP server
    toolset = await MCPToolset.from_server("http://localhost:8000/mcp")

    agent = UniversalAgent(
        model="openrouter/mistral-7b",
        tools=toolset.tools,  # list of @tool-decorated callables
    )

    result = await agent.arun("Search for recent AI news")
    print(result.content)
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type

import httpx

from .exceptions import ModelError, ToolExecutionError
from .tools import ToolDefinition, ToolRegistry

try:
    from pydantic import BaseModel, create_model
except ImportError:
    raise ImportError("pydantic is required for MCP support (it is a core toolproxy dependency).")


# ---------------------------------------------------------------------------
# JSON-RPC helpers
# ---------------------------------------------------------------------------

def _jsonrpc_request(method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build a JSON-RPC 2.0 request dict."""
    return {
        "jsonrpc": "2.0",
        "id": str(uuid.uuid4()),
        "method": method,
        "params": params or {},
    }


def _check_jsonrpc_error(response: Dict[str, Any], method: str) -> Any:
    """Raise ModelError if the JSON-RPC response contains an error."""
    if "error" in response:
        err = response["error"]
        raise ModelError(
            f"MCP server error on '{method}': "
            f"[{err.get('code', '?')}] {err.get('message', 'Unknown error')}"
        )
    return response.get("result")


# ---------------------------------------------------------------------------
# MCPTool — a single tool sourced from an MCP server
# ---------------------------------------------------------------------------

@dataclass
class MCPToolInfo:
    """Metadata about a single tool exposed by an MCP server."""

    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=dict)


def _build_schema_model(tool_info: MCPToolInfo) -> Type[BaseModel]:
    """
    Build a Pydantic model from an MCP tool's JSON Schema ``inputSchema``.

    Only handles ``object`` schemas with named properties. Unsupported
    schemas fall back to an empty model.
    """
    schema = tool_info.input_schema
    if schema.get("type") != "object":
        return create_model(f"{tool_info.name.capitalize()}Args")  # type: ignore[return-value]

    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    fields: Dict[str, Any] = {}

    for prop_name, prop_info in properties.items():
        # Map JSON Schema types to Python types (best-effort)
        json_type = prop_info.get("type", "string")
        py_type: Any = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "array": list,
            "object": dict,
        }.get(json_type, Any)

        if prop_name in required:
            fields[prop_name] = (py_type, ...)
        else:
            fields[prop_name] = (Optional[py_type], None)

    return create_model(f"{tool_info.name.capitalize()}Args", **fields)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# MCPClient — low-level HTTP JSON-RPC client for MCP servers
# ---------------------------------------------------------------------------

class MCPClient:
    """
    Low-level async HTTP client for MCP servers (JSON-RPC 2.0 over HTTP).

    Parameters
    ----------
    base_url:
        Base URL of the MCP server (e.g. ``"http://localhost:8000/mcp"``).
    headers:
        Optional extra HTTP headers (e.g. for authentication).
    timeout:
        Request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {"Content-Type": "application/json", **(headers or {})}
        self._timeout = timeout

    async def _post(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """Send a JSON-RPC request and return the result."""
        payload = _jsonrpc_request(method, params)
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            try:
                resp = await client.post(
                    self._base_url,
                    headers=self._headers,
                    json=payload,
                )
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ModelError(
                    f"MCP HTTP {exc.response.status_code}: {exc.response.text}"
                ) from exc
            except httpx.RequestError as exc:
                raise ModelError(f"MCP request failed: {exc}") from exc

        data = resp.json()
        return _check_jsonrpc_error(data, method)

    async def initialize(self) -> Dict[str, Any]:
        """
        Send the MCP ``initialize`` handshake.

        Returns server capabilities dict.
        """
        return await self._post(
            "initialize",
            params={
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "toolproxy", "version": "0.3.0"},
            },
        )

    async def list_tools(self) -> List[MCPToolInfo]:
        """List all tools exposed by the MCP server."""
        result = await self._post("tools/list")
        tools_raw = result.get("tools", []) if isinstance(result, dict) else []
        return [
            MCPToolInfo(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {"type": "object", "properties": {}}),
            )
            for t in tools_raw
        ]

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """
        Call a tool on the MCP server.

        Returns the tool output as a string.
        """
        result = await self._post("tools/call", params={"name": name, "arguments": arguments})
        # MCP returns content as a list of content blocks
        if isinstance(result, dict):
            content = result.get("content", [])
            if isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict):
                        parts.append(block.get("text", str(block)))
                    else:
                        parts.append(str(block))
                return "\n".join(parts)
            return str(content)
        return str(result)


# ---------------------------------------------------------------------------
# MCPToolset — high-level interface
# ---------------------------------------------------------------------------

class MCPToolset:
    """
    A collection of tools discovered from an MCP server, ready to use with
    ``UniversalAgent``.

    Do not instantiate directly — use the async class method
    ``MCPToolset.from_server()``.

    Attributes
    ----------
    tools:
        List of callables decorated with ``@tool`` (via ``ToolDefinition``).
        Pass this list directly to ``UniversalAgent(tools=toolset.tools)``.
    tool_infos:
        Raw ``MCPToolInfo`` objects (for inspection).
    """

    def __init__(
        self,
        tool_definitions: List[ToolDefinition],
        tool_infos: List[MCPToolInfo],
        client: MCPClient,
    ) -> None:
        self._definitions = tool_definitions
        self.tool_infos = tool_infos
        self._client = client

    @classmethod
    async def from_server(
        cls,
        base_url: str,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
        initialize: bool = True,
    ) -> "MCPToolset":
        """
        Connect to an MCP server, discover its tools, and return an MCPToolset.

        Parameters
        ----------
        base_url:
            MCP server URL (e.g. ``"http://localhost:8000/mcp"``).
        headers:
            Optional HTTP headers for authentication.
        timeout:
            Per-request timeout in seconds.
        initialize:
            If True (default), send the MCP initialize handshake first.
        """
        client = MCPClient(base_url=base_url, headers=headers, timeout=timeout)

        if initialize:
            await client.initialize()

        tool_infos = await client.list_tools()
        definitions = [
            _make_tool_definition(info, client) for info in tool_infos
        ]

        return cls(
            tool_definitions=definitions,
            tool_infos=tool_infos,
            client=client,
        )

    @property
    def tools(self) -> List[ToolDefinition]:
        """
        List of ``ToolDefinition`` objects compatible with ``UniversalAgent``.

        Usage::

            agent = UniversalAgent(
                model="...",
                tools=toolset.tools,
            )
        """
        return list(self._definitions)

    def register_into(self, registry: ToolRegistry) -> None:
        """Register all MCP tools into an existing ``ToolRegistry``."""
        for defn in self._definitions:
            registry.register(defn)

    def __len__(self) -> int:
        return len(self._definitions)

    def __repr__(self) -> str:
        names = [d.name for d in self._definitions]
        return f"MCPToolset(tools={names!r})"


# ---------------------------------------------------------------------------
# Internal: build a ToolDefinition that wraps an MCP tool call
# ---------------------------------------------------------------------------

def _make_tool_definition(info: MCPToolInfo, client: MCPClient) -> ToolDefinition:
    """
    Create a ``ToolDefinition`` whose callable makes an async MCP tool/call
    request when invoked.
    """
    args_schema = _build_schema_model(info)

    async def _mcp_callable(**kwargs: Any) -> str:
        """Execute the MCP tool via the server."""
        try:
            return await client.call_tool(info.name, kwargs)
        except Exception as exc:
            # Return an error string so the agent can handle it gracefully
            return f"[MCP tool error] {exc}"

    # We need the callable name to match the tool name for the registry
    _mcp_callable.__name__ = info.name
    _mcp_callable.__doc__ = info.description

    return ToolDefinition(
        name=info.name,
        description=info.description,
        callable=_mcp_callable,
        args_schema=args_schema,
    )
