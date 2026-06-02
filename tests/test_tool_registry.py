"""
tests/test_tool_registry.py

Tests for @tool decorator and ToolRegistry.
"""
import pytest
from pydantic import BaseModel

from toolproxy import tool, ToolRegistry, ToolDefinition
from toolproxy.exceptions import ToolNotFoundError


# ---------------------------------------------------------------------------
# @tool decorator
# ---------------------------------------------------------------------------

class TestToolDecorator:
    def test_basic_decoration(self):
        @tool
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        assert hasattr(add, "_tool_definition")
        defn = add._tool_definition
        assert defn.name == "add"
        assert defn.description == "Add two numbers."
        assert defn.callable is add.__wrapped__ if hasattr(add, "__wrapped__") else True

    def test_custom_name_and_description(self):
        @tool(name="my_adder", description="Custom description")
        def add_fn(x: int, y: int) -> int:
            return x + y

        assert add_fn._tool_definition.name == "my_adder"
        assert add_fn._tool_definition.description == "Custom description"

    def test_tool_callable_works(self):
        @tool
        def multiply(a: int, b: int) -> int:
            """Multiply two numbers."""
            return a * b

        result = multiply(3, 4)
        assert result == 12

    def test_args_schema_generated(self):
        @tool
        def greet(name: str, loud: bool = False) -> str:
            """Greet someone."""
            return f"Hello, {name}!" + ("!" if loud else "")

        schema = greet._tool_definition.args_schema
        fields = schema.model_fields
        assert "name" in fields
        assert "loud" in fields

    def test_explicit_args_schema(self):
        class MyArgs(BaseModel):
            x: float
            y: float

        @tool(args_schema=MyArgs)
        def add_floats(x: float, y: float) -> float:
            """Add two floats."""
            return x + y

        assert add_floats._tool_definition.args_schema is MyArgs

    def test_docstring_used_as_description(self):
        @tool
        def noop() -> None:
            """Does nothing useful."""

        assert noop._tool_definition.description == "Does nothing useful."


# ---------------------------------------------------------------------------
# ToolRegistry
# ---------------------------------------------------------------------------

class TestToolRegistry:
    def test_register_and_get(self, add_tool):
        reg = ToolRegistry()
        reg.register(add_tool)
        defn = reg.get("add")
        assert defn.name == "add"

    def test_register_duplicate_raises(self, add_tool):
        reg = ToolRegistry()
        reg.register(add_tool)
        with pytest.raises(ValueError, match="already registered"):
            reg.register(add_tool)

    def test_get_missing_raises(self):
        reg = ToolRegistry()
        with pytest.raises(ToolNotFoundError, match="missing_tool"):
            reg.get("missing_tool")

    def test_list_tools(self, registry):
        tools = registry.list_tools()
        names = [t.name for t in tools]
        assert "add" in names
        assert "get_weather" in names

    def test_contains(self, registry):
        assert "add" in registry
        assert "nonexistent" not in registry

    def test_len(self, registry):
        assert len(registry) == 2

    def test_to_openai_schema(self, add_tool):
        reg = ToolRegistry()
        reg.register(add_tool)
        schemas = reg.to_openai_schema()
        assert len(schemas) == 1
        s = schemas[0]
        assert s["type"] == "function"
        assert s["function"]["name"] == "add"
        assert "parameters" in s["function"]

    def test_to_prompt_description(self, add_tool):
        reg = ToolRegistry()
        reg.register(add_tool)
        desc = reg.to_prompt_description()
        assert "add" in desc
        assert "Add two integers" in desc

    def test_register_tool_definition_directly(self, add_tool):
        reg = ToolRegistry()
        # Register via ToolDefinition object
        reg.register(add_tool._tool_definition)
        assert "add" in reg

    def test_register_invalid_raises(self):
        reg = ToolRegistry()
        with pytest.raises(ValueError, match="Cannot register"):
            reg.register(42)

    def test_empty_registry_prompt(self):
        reg = ToolRegistry()
        assert "No tools" in reg.to_prompt_description()
