"""
Tests for Phase 2 MCP backend — MCPToolset, MCPClient, MCPToolInfo.

All HTTP calls are mocked with httpx. No real MCP server needed.
"""
from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from toolproxy.mcp import (
    MCPClient,
    MCPToolInfo,
    MCPToolset,
    _build_schema_model,
    _jsonrpc_request,
    _make_tool_definition,
    _check_jsonrpc_error,
)
from toolproxy.tools import ToolDefinition
from toolproxy.exceptions import ModelError


# ---------------------------------------------------------------------------
# Helpers for mocking httpx
# ---------------------------------------------------------------------------

def _mock_http_response(body: Dict[str, Any]) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = body
    resp.raise_for_status = MagicMock()
    return resp


def _patch_httpx_post(response_body: Dict[str, Any]):
    """Context manager that mocks httpx.AsyncClient.post."""
    mock_response = _mock_http_response(response_body)
    mock_ctx = AsyncMock()
    mock_ctx.post = AsyncMock(return_value=mock_response)

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_ctx)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    return patch("httpx.AsyncClient", return_value=mock_client), mock_ctx


# ---------------------------------------------------------------------------
# JSON-RPC helpers
# ---------------------------------------------------------------------------

class TestJsonRpcHelpers:
    def test_jsonrpc_request_has_correct_structure(self):
        req = _jsonrpc_request("tools/list", {"cursor": None})
        assert req["jsonrpc"] == "2.0"
        assert req["method"] == "tools/list"
        assert "id" in req
        assert req["params"] == {"cursor": None}

    def test_check_jsonrpc_error_returns_result(self):
        resp = {"jsonrpc": "2.0", "id": "1", "result": {"tools": []}}
        result = _check_jsonrpc_error(resp, "tools/list")
        assert result == {"tools": []}

    def test_check_jsonrpc_error_raises_on_error(self):
        resp = {
            "jsonrpc": "2.0",
            "id": "1",
            "error": {"code": -32601, "message": "Method not found"},
        }
        with pytest.raises(ModelError, match="Method not found"):
            _check_jsonrpc_error(resp, "tools/list")


# ---------------------------------------------------------------------------
# Schema model building
# ---------------------------------------------------------------------------

class TestSchemaModelBuilding:
    def test_builds_model_from_object_schema(self):
        info = MCPToolInfo(
            name="search",
            description="Search the web",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
        )
        model = _build_schema_model(info)
        # Required field: query; optional: top_k
        instance = model(query="AI news")
        assert instance.query == "AI news"

    def test_non_object_schema_returns_empty_model(self):
        info = MCPToolInfo(
            name="ping",
            description="Ping",
            input_schema={"type": "string"},
        )
        model = _build_schema_model(info)
        instance = model()
        assert instance is not None

    def test_optional_fields_have_none_default(self):
        info = MCPToolInfo(
            name="test",
            description="Test",
            input_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "count": {"type": "integer"},
                },
                "required": [],
            },
        )
        model = _build_schema_model(info)
        instance = model()
        assert instance.name is None
        assert instance.count is None


# ---------------------------------------------------------------------------
# MCPClient
# ---------------------------------------------------------------------------

class TestMCPClient:
    @pytest.mark.asyncio
    async def test_initialize_sends_correct_method(self):
        """MCPClient.initialize sends 'initialize' JSON-RPC method."""
        response_body = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }
        patch_ctx, mock_ctx = _patch_httpx_post(response_body)
        with patch_ctx:
            client = MCPClient("http://localhost:8000/mcp")
            result = await client.initialize()

        assert result == {"protocolVersion": "2024-11-05", "capabilities": {}}
        payload = mock_ctx.post.call_args[1]["json"]
        assert payload["method"] == "initialize"

    @pytest.mark.asyncio
    async def test_list_tools_returns_tool_infos(self):
        """MCPClient.list_tools parses server response into MCPToolInfo objects."""
        response_body = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "tools": [
                    {
                        "name": "search",
                        "description": "Search the web",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    },
                    {
                        "name": "ping",
                        "description": "Ping",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            },
        }
        patch_ctx, _ = _patch_httpx_post(response_body)
        with patch_ctx:
            client = MCPClient("http://localhost:8000/mcp")
            tools = await client.list_tools()

        assert len(tools) == 2
        assert tools[0].name == "search"
        assert tools[0].description == "Search the web"
        assert tools[1].name == "ping"

    @pytest.mark.asyncio
    async def test_list_tools_empty_server(self):
        """MCPClient.list_tools returns [] for a server with no tools."""
        response_body = {"jsonrpc": "2.0", "id": "1", "result": {"tools": []}}
        patch_ctx, _ = _patch_httpx_post(response_body)
        with patch_ctx:
            client = MCPClient("http://localhost:8000/mcp")
            tools = await client.list_tools()
        assert tools == []

    @pytest.mark.asyncio
    async def test_call_tool_returns_text_content(self):
        """MCPClient.call_tool returns the concatenated text content blocks."""
        response_body = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "content": [
                    {"type": "text", "text": "Result: 42"},
                    {"type": "text", "text": " (calculated)"},
                ]
            },
        }
        patch_ctx, mock_ctx = _patch_httpx_post(response_body)
        with patch_ctx:
            client = MCPClient("http://localhost:8000/mcp")
            output = await client.call_tool("calculate", {"expr": "6*7"})

        assert "42" in output
        payload = mock_ctx.post.call_args[1]["json"]
        assert payload["method"] == "tools/call"
        assert payload["params"]["name"] == "calculate"

    @pytest.mark.asyncio
    async def test_call_tool_raises_on_error(self):
        """MCPClient.call_tool raises ModelError on JSON-RPC error response."""
        response_body = {
            "jsonrpc": "2.0",
            "id": "1",
            "error": {"code": -32000, "message": "Tool execution failed"},
        }
        patch_ctx, _ = _patch_httpx_post(response_body)
        with patch_ctx:
            client = MCPClient("http://localhost:8000/mcp")
            with pytest.raises(ModelError, match="Tool execution failed"):
                await client.call_tool("broken_tool", {})

    @pytest.mark.asyncio
    async def test_http_error_raises_model_error(self):
        """MCPClient raises ModelError on HTTP errors."""
        import httpx

        mock_ctx = AsyncMock()
        mock_response = MagicMock()
        mock_response.status_code = 503
        mock_response.text = "Service Unavailable"
        mock_ctx.post = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "Service Unavailable",
                request=MagicMock(),
                response=mock_response,
            )
        )
        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_ctx)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=mock_client):
            client = MCPClient("http://localhost:8000/mcp")
            with pytest.raises(ModelError, match="MCP HTTP"):
                await client.list_tools()


# ---------------------------------------------------------------------------
# MCPToolset
# ---------------------------------------------------------------------------

class TestMCPToolset:
    def _make_toolset(self, tool_infos: list[MCPToolInfo]) -> MCPToolset:
        """Build an MCPToolset from raw MCPToolInfo objects (no HTTP)."""
        mock_mcp_client = MagicMock(spec=MCPClient)
        definitions = [_make_tool_definition(info, mock_mcp_client) for info in tool_infos]
        return MCPToolset(
            tool_definitions=definitions,
            tool_infos=tool_infos,
            client=mock_mcp_client,
        )

    def test_tools_property_returns_definitions(self):
        """MCPToolset.tools returns a list of ToolDefinitions."""
        info = MCPToolInfo(
            name="search",
            description="Search",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        )
        toolset = self._make_toolset([info])
        tools = toolset.tools
        assert len(tools) == 1
        assert isinstance(tools[0], ToolDefinition)
        assert tools[0].name == "search"

    def test_len_returns_tool_count(self):
        infos = [MCPToolInfo(name=f"tool{i}", description="", input_schema={}) for i in range(3)]
        toolset = self._make_toolset(infos)
        assert len(toolset) == 3

    def test_repr_shows_tool_names(self):
        infos = [MCPToolInfo(name="alpha", description="", input_schema={})]
        toolset = self._make_toolset(infos)
        assert "alpha" in repr(toolset)

    def test_register_into_registry(self):
        """MCPToolset.register_into adds all tools to a ToolRegistry."""
        from toolproxy.tools import ToolRegistry

        info = MCPToolInfo(
            name="greet",
            description="Greet someone",
            input_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
        toolset = self._make_toolset([info])
        registry = ToolRegistry()
        toolset.register_into(registry)

        assert "greet" in registry
        assert len(registry) == 1

    @pytest.mark.asyncio
    async def test_from_server_calls_initialize_and_list_tools(self):
        """MCPToolset.from_server calls initialize then list_tools."""
        init_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }
        list_response = {
            "jsonrpc": "2.0",
            "id": "2",
            "result": {
                "tools": [
                    {
                        "name": "echo",
                        "description": "Echo input",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    }
                ]
            },
        }

        call_count = 0
        mock_responses = [init_response, list_response]

        async def fake_post(*args, **kwargs):
            nonlocal call_count
            resp = mock_responses[call_count % len(mock_responses)]
            call_count += 1
            m = MagicMock()
            m.json.return_value = resp
            m.raise_for_status = MagicMock()
            return m

        mock_ctx = AsyncMock()
        mock_ctx.post = fake_post
        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_ctx)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=mock_client):
            toolset = await MCPToolset.from_server("http://localhost:8000/mcp")

        assert len(toolset) == 1
        assert toolset.tools[0].name == "echo"

    @pytest.mark.asyncio
    async def test_mcp_tool_callable_invokes_server(self):
        """The callable on a ToolDefinition from MCPToolset calls the MCP server."""
        mock_mcp_client = AsyncMock(spec=MCPClient)
        mock_mcp_client.call_tool = AsyncMock(return_value="Hello, World!")

        info = MCPToolInfo(
            name="greet",
            description="Greet",
            input_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
        defn = _make_tool_definition(info, mock_mcp_client)

        # The callable is async
        result = await defn.callable(name="World")
        assert result == "Hello, World!"
        mock_mcp_client.call_tool.assert_called_once_with("greet", {"name": "World"})
