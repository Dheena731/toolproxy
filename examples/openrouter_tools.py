"""
OpenRouter tools example — demonstrates auto-detection of native vs emulated mode.

Requires: OPENROUTER_API_KEY environment variable.
Usage:
    python examples/openrouter_tools.py
    python examples/openrouter_tools.py --emulated   # force emulated mode
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from toolproxy import UniversalAgent, tool


@tool
def search_web(query: str) -> str:
    """Search the web for recent information about a topic."""
    # Placeholder — replace with real search API (e.g., Tavily, SerpAPI)
    return f"[Simulated search results for '{query}']: Found 3 relevant articles about {query}."


@tool
def get_stock_price(ticker: str) -> str:
    """Get the current stock price for a ticker symbol."""
    # Placeholder — replace with real financial API
    prices = {"AAPL": "$185.20", "GOOGL": "$142.50", "MSFT": "$415.80", "TSLA": "$178.30"}
    return prices.get(ticker.upper(), f"Ticker {ticker} not found.")


def main():
    parser = argparse.ArgumentParser(description="OpenRouter tools demo")
    parser.add_argument("--model", default="openrouter/mistralai/mistral-7b-instruct",
                        help="OpenRouter model to use")
    parser.add_argument("--emulated", action="store_true",
                        help="Force emulated mode regardless of model capability")
    parser.add_argument("--prompt", default="What is the stock price of Apple?",
                        help="User prompt")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("⚠️  OPENROUTER_API_KEY not set. Set it to run with a real model.")
        sys.exit(1)

    mode = "emulated_only" if args.emulated else "auto"

    agent = UniversalAgent(
        model=args.model,
        tools=[search_web, get_stock_price],
        mode=mode,
        api_key=api_key,
    )

    print(f"=== OpenRouter Tools Demo ===")
    print(f"Model: {args.model}")
    print(f"Mode: {'emulated' if not agent.uses_native_tools else 'native'}")
    print(f"Prompt: {args.prompt}\n")

    result = agent.run(
        args.prompt,
        return_trace=True,
        on_tool_call=lambda s, tc: print(f"[Step {s}] → {tc.tool_name}({tc.arguments})"),
        on_tool_result=lambda s, tr: print(f"[Step {s}] ← {tr.output or tr.error}"),
    )

    print(f"\n✅ Answer: {result.content}")
    print(f"Steps: {result.steps_taken}")


if __name__ == "__main__":
    main()
