"""
Basic chat example — demonstrates the @tool decorator and UniversalAgent.run().

Runs without a real API key using MockClient responses so you can see the flow.
To use with a real model, set OPENROUTER_API_KEY and change the model string.
"""
import os
import sys

# Allow running from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from toolproxy import UniversalAgent, tool
from toolproxy.llm_client import MockClient, ModelResponse
from toolproxy.schemas import ToolCall


# ---------------------------------------------------------------------------
# Define tools
# ---------------------------------------------------------------------------

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # In a real app this would call a weather API
    weather_data = {
        "Chennai": "Sunny, 34°C, humidity 72%",
        "Mumbai": "Partly cloudy, 31°C, humidity 85%",
        "Delhi": "Hazy, 38°C, humidity 45%",
    }
    return weather_data.get(city, f"Weather data not available for {city}")


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount from one currency to another."""
    # Simplified fixed rates for demo
    rates = {"USD": 1.0, "INR": 83.5, "EUR": 0.92, "GBP": 0.79}
    if from_currency not in rates or to_currency not in rates:
        return f"Currency not supported. Supported: {', '.join(rates)}"
    converted = amount / rates[from_currency] * rates[to_currency]
    return f"{amount} {from_currency} = {converted:.2f} {to_currency}"


# ---------------------------------------------------------------------------
# Mock responses simulating: tool call → final answer
# ---------------------------------------------------------------------------

MOCK_RESPONSES = [
    # Step 1: model calls get_weather
    ModelResponse(
        raw_text='{"type": "tool_call", "tool": {"tool_name": "get_weather", "arguments": {"city": "Chennai"}}}',
        tool_calls=[],
    ),
    # Step 2: model gives final answer after seeing result
    ModelResponse(
        raw_text='{"type": "final", "content": "The weather in Chennai is Sunny, 34°C with 72% humidity. Have a great day!"}',
        tool_calls=[],
    ),
]


def run_demo():
    mock_client = MockClient(responses=MOCK_RESPONSES, native_tools=False)

    agent = UniversalAgent(
        model="mock/demo",
        tools=[get_weather, convert_currency],
        client=mock_client,
        mode="emulated_only",
    )

    print("=== Universal Agent — Basic Chat Demo ===\n")
    print(f"Agent: {agent}\n")

    result = agent.run(
        "What is the weather in Chennai today?",
        return_trace=True,
        on_tool_call=lambda step, tc: print(f"[Step {step}] Calling tool: {tc.tool_name}({tc.arguments})"),
        on_tool_result=lambda step, tr: print(f"[Step {step}] Tool result: {tr.output or tr.error}"),
    )

    print(f"\n[OK] Final Answer: {result.content}")
    print(f"Steps taken: {result.steps_taken}")
    if result.trace:
        print(f"\nTrace summary:")
        for entry in result.trace.steps:
            if entry.tool_call:
                print(f"  - Called: {entry.tool_call.tool_name}")


if __name__ == "__main__":
    run_demo()
