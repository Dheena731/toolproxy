"""
Shared test fixtures for toolproxy tests.
"""
import pytest

from toolproxy import tool, ToolRegistry, Message
from toolproxy.llm_client import MockClient


# ---------------------------------------------------------------------------
# Sample tools
# ---------------------------------------------------------------------------

@pytest.fixture
def add_tool():
    @tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b
    return add


@pytest.fixture
def weather_tool():
    @tool
    def get_weather(city: str) -> str:
        """Get weather for a city."""
        return f"Sunny, 25°C in {city}"
    return get_weather


@pytest.fixture
def failing_tool():
    @tool
    def always_fails(x: int) -> str:
        """This tool always raises an exception."""
        raise RuntimeError("Intentional failure")
    return always_fails


# ---------------------------------------------------------------------------
# Sample registry
# ---------------------------------------------------------------------------

@pytest.fixture
def registry(add_tool, weather_tool):
    reg = ToolRegistry()
    reg.register(add_tool)
    reg.register(weather_tool)
    return reg


# ---------------------------------------------------------------------------
# Sample messages
# ---------------------------------------------------------------------------

@pytest.fixture
def user_message():
    return [Message(role="user", content="What is 3 + 4?")]


# ---------------------------------------------------------------------------
# Mock client factories
# ---------------------------------------------------------------------------

@pytest.fixture
def make_mock_client():
    """Factory fixture: call with a list of response strings."""
    def _make(responses, native_tools=False):
        return MockClient(responses=responses, native_tools=native_tools)
    return _make
