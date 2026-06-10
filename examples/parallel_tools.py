"""
examples/parallel_tools.py — toolproxy v0.5

Demonstrates parallel multi-tool emulated mode:
A non-native model can now request MULTIPLE tools in a single step.

This avoids sequential round-trips:
  Before v0.5:  step1=tool_a → step2=tool_b → step3=final
  After  v0.5:  step1=[tool_a, tool_b] → step2=final

Run:
    export OPENROUTER_API_KEY=sk-...
    python examples/parallel_tools.py
"""
import asyncio
import os
from toolproxy import UniversalAgent, tool
from toolproxy.memory import ConversationBuffer


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # Real implementation would call a weather API
    return f"It's 28°C and sunny in {city}."


@tool
def get_news(topic: str) -> str:
    """Fetch the latest news headlines for a topic."""
    # Real implementation would call a news API
    return f"Latest news on '{topic}': AI advances rapidly. More at 11."


@tool
def get_stock_price(ticker: str) -> str:
    """Get the current stock price for a ticker symbol."""
    # Real implementation would call a finance API
    prices = {"AAPL": 189.30, "GOOGL": 175.00, "MSFT": 415.50}
    price = prices.get(ticker.upper(), 100.00)
    return f"{ticker.upper()}: ${price}"


async def main():
    model = os.environ.get("OPENROUTER_MODEL", "openrouter/mistralai/mistral-7b-instruct")
    api_key = os.environ.get("OPENROUTER_API_KEY", "")

    print("=" * 60)
    print("  toolproxy v0.5 — Parallel Emulated Tools Demo")
    print("=" * 60)
    print(f"  Model: {model}")
    print(f"  Parallel emulated: enabled (allow_parallel_emulated=True)")
    print("=" * 60)

    agent = UniversalAgent(
        model=model,
        api_key=api_key,
        tools=[get_weather, get_news, get_stock_price],
        allow_parallel_emulated=True,   # ← v0.5 feature
        memory=ConversationBuffer(),
    )

    prompt = (
        "Give me a morning briefing: "
        "What's the weather in Chennai? "
        "Any AI news? "
        "And what's AAPL stock at?"
    )
    print(f"\nPrompt: {prompt}\n")

    # Non-native model can now request all 3 tools in a single step
    result = await agent.arun(prompt, return_trace=True)

    print(f"Answer: {result.content}")
    print(f"\nSteps taken: {result.steps_taken}")

    if result.trace:
        print("\nTrace:")
        for entry in result.trace.steps:
            if entry.tool_call:
                print(f"  → Called: {entry.tool_call.tool_name}({entry.tool_call.arguments})")
            if entry.tool_result:
                print(f"     Result: {entry.tool_result.output}")


if __name__ == "__main__":
    asyncio.run(main())
