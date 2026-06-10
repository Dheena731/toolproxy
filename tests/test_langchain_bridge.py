"""
Tests for the LangChain tool bridge — v0.5.

Tests are guarded: if langchain-core is not installed, all tests are skipped.
"""
from __future__ import annotations

import pytest

langchain_available = False
try:
    import langchain_core  # noqa: F401
    langchain_available = True
except ImportError:
    pass

pytestmark = pytest.mark.skipif(
    not langchain_available,
    reason="langchain-core not installed",
)


# ---------------------------------------------------------------------------
# Import guard test (always runs regardless of langchain availability)
# ---------------------------------------------------------------------------

class TestLangChainBridgeImport:
    def test_module_importable(self):
        """The bridge module itself should import without errors."""
        from toolproxy.integrations import langchain as lc_bridge  # noqa: F401

    def test_functions_accessible(self):
        from toolproxy.integrations.langchain import (
            from_langchain_tool,
            to_langchain_tool,
            from_langchain_tools,
            to_langchain_tools,
        )
        assert callable(from_langchain_tool)
        assert callable(to_langchain_tool)
        assert callable(from_langchain_tools)
        assert callable(to_langchain_tools)

    def test_import_error_without_langchain_is_helpful(self, monkeypatch):
        """If langchain_core is missing, ImportError message should be helpful."""
        import sys
        # Temporarily hide langchain_core
        original = sys.modules.get("langchain_core")
        sys.modules["langchain_core"] = None  # type: ignore
        try:
            from toolproxy.integrations.langchain import _require_langchain
            with pytest.raises(ImportError, match="langchain-core"):
                _require_langchain()
        finally:
            if original is not None:
                sys.modules["langchain_core"] = original
            else:
                sys.modules.pop("langchain_core", None)


# ---------------------------------------------------------------------------
# Tests that require langchain-core
# ---------------------------------------------------------------------------

if langchain_available:
    from pydantic import BaseModel
    from langchain_core.tools import BaseTool
    from toolproxy.integrations.langchain import (
        from_langchain_tool,
        to_langchain_tool,
        from_langchain_tools,
        to_langchain_tools,
    )
    from toolproxy import tool
    from toolproxy.tools import ToolDefinition

    # ------------------------------------------------------------------
    # Fake LangChain tool for testing
    # ------------------------------------------------------------------

    class _FakeLCTool(BaseTool):
        name: str = "fake_lc_tool"
        description: str = "A fake LangChain tool for testing"

        def _run(self, query: str) -> str:
            return f"lc_result:{query}"

        async def _arun(self, query: str) -> str:
            return f"lc_async_result:{query}"

    class _StructuredFakeLCTool(BaseTool):
        name: str = "structured_lc_tool"
        description: str = "LangChain tool with structured args"

        class args_schema(BaseModel):
            city: str
            units: str = "metric"

        def _run(self, city: str, units: str = "metric") -> str:
            return f"weather in {city} ({units})"

    class TestFromLangchainTool:
        def test_basic_conversion(self):
            lc_tool = _FakeLCTool()
            defn = from_langchain_tool(lc_tool)
            assert isinstance(defn, ToolDefinition)
            assert defn.name == "fake_lc_tool"
            assert defn.description == "A fake LangChain tool for testing"

        def test_callable_works(self):
            lc_tool = _FakeLCTool()
            defn = from_langchain_tool(lc_tool)
            result = defn.callable(query="test query")
            assert "lc_result:test query" in result

        def test_structured_args_schema_preserved(self):
            lc_tool = _StructuredFakeLCTool()
            defn = from_langchain_tool(lc_tool)
            assert defn.args_schema is not None

        def test_type_error_on_non_tool(self):
            with pytest.raises(TypeError):
                from_langchain_tool("not a tool")

        def test_batch_from_langchain_tools(self):
            tools = [_FakeLCTool(), _FakeLCTool()]
            # Give them distinct names
            tools[0].name = "tool_a"
            tools[1].name = "tool_b"
            defns = from_langchain_tools(tools)
            assert len(defns) == 2
            assert defns[0].name == "tool_a"
            assert defns[1].name == "tool_b"

    class TestToLangchainTool:
        def test_basic_conversion_from_tool_decorator(self):
            @tool
            def my_tp_tool(city: str) -> str:
                """Get weather for city."""
                return f"Sunny in {city}"

            lc_tool = to_langchain_tool(my_tp_tool)
            assert isinstance(lc_tool, BaseTool)
            assert lc_tool.name == "my_tp_tool"

        def test_converted_tool_callable(self):
            @tool
            def adder(a: int, b: int) -> str:
                """Add two numbers."""
                return str(a + b)

            lc_tool = to_langchain_tool(adder)
            result = lc_tool._run(a=3, b=4)
            assert result == "7"

        def test_type_error_on_non_tool(self):
            with pytest.raises(TypeError):
                to_langchain_tool("not a tool")

        def test_batch_to_langchain_tools(self):
            @tool
            def t1(x: str) -> str:
                """T1."""
                return x

            @tool
            def t2(y: str) -> str:
                """T2."""
                return y

            lc_tools = to_langchain_tools([t1, t2])
            assert len(lc_tools) == 2
            assert all(isinstance(t, BaseTool) for t in lc_tools)

        def test_from_tool_definition_directly(self):
            @tool
            def my_tool(val: str) -> str:
                """Direct ToolDefinition."""
                return f"result:{val}"

            defn = my_tool._tool_definition
            lc_tool = to_langchain_tool(defn)
            assert isinstance(lc_tool, BaseTool)
            result = lc_tool._run(val="hello")
            assert "result:hello" in result

    class TestRoundtrip:
        def test_langchain_to_toolproxy_to_langchain(self):
            """Round-trip: LC → TP → LC stays callable."""
            lc_original = _FakeLCTool()
            tp_defn = from_langchain_tool(lc_original)
            lc_again = to_langchain_tool(tp_defn)
            assert isinstance(lc_again, BaseTool)
            result = lc_again._run(query="roundtrip")
            assert "lc_result:roundtrip" in result

        def test_toolproxy_to_langchain_to_toolproxy(self):
            """Round-trip: TP → LC produces a valid LangChain tool."""
            @tool
            def my_tp(x: str) -> str:
                """Round trip."""
                return f"tp:{x}"

            lc = to_langchain_tool(my_tp)
            # Verify the LC tool directly calls the TP callable correctly
            assert isinstance(lc, BaseTool)
            result = lc._run(x="hello")
            assert "tp:hello" in result

