"""
examples/loop_detection_demo.py — toolproxy v0.6

Demonstrates repeated-call (loop) detection: when a model gets stuck
calling the same tool with identical arguments over and over, the run
aborts with RepeatedToolCallError instead of burning the whole step
budget or spinning forever.

Here max_repeated_calls=2 means the second identical call trips the
guard. A normal run that varies its arguments is shown for contrast.

Run:
    python examples/loop_detection_demo.py

No API key needed (uses MockClient).
"""
import sys

from toolproxy import UniversalAgent, tool
from toolproxy.llm_client import MockClient, ModelResponse

# RepeatedToolCallError is part of the v0.6 public API. Fall back to the
# exceptions module for installs where the top-level re-export isn't present.
try:
    from toolproxy import RepeatedToolCallError
except ImportError:  # pragma: no cover
    from toolproxy.exceptions import RepeatedToolCallError

# Make the unicode banner printable on Windows consoles (cp1252).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------------
# A simple tool the model can get stuck repeating
# ---------------------------------------------------------------------------

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # Real implementation would call a weather API.
    return f"It's 28°C and sunny in {city}."


# ---------------------------------------------------------------------------
# Helper: build an agent with v0.6 guardrails.
#
# max_repeated_calls is the documented v0.6 UniversalAgent kwarg. We
# construct via that kwarg when available, and otherwise inject it onto
# the underlying loop so this example runs against in-progress builds too.
# ---------------------------------------------------------------------------

def build_agent(responses, **guardrails):
    client = MockClient(responses=responses)
    try:
        return UniversalAgent(
            model="mock/test",
            client=client,
            tools=[get_weather],
            **guardrails,
        )
    except TypeError:
        agent = UniversalAgent(model="mock/test", client=client, tools=[get_weather])
        if "max_repeated_calls" in guardrails:
            agent._loop._max_repeated_calls = guardrails["max_repeated_calls"]
        return agent


# A model stuck calling get_weather("Paris") with identical args every step.
stuck_responses = [
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "get_weather", "arguments": {"city": "Paris"}}}'),
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "get_weather", "arguments": {"city": "Paris"}}}'),
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "get_weather", "arguments": {"city": "Paris"}}}'),
    ModelResponse(raw_text='{"type": "final", "content": "Done (should never reach here)."}'),
]

# A healthy model: different args each time, then a final answer.
varied_responses = [
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "get_weather", "arguments": {"city": "Paris"}}}'),
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "get_weather", "arguments": {"city": "Tokyo"}}}'),
    ModelResponse(raw_text='{"type": "final", "content": "Paris and Tokyo are both warm today."}'),
]


def main():
    print("=" * 60)
    print("  toolproxy v0.6 — Loop Detection Demo")
    print("=" * 60)
    print()

    # ---- Demo 1: identical repeated calls trip the guard ----
    print("Demo 1: max_repeated_calls=2 on a model stuck on get_weather('Paris')")
    print("-" * 40)
    agent = build_agent(stuck_responses, max_repeated_calls=2)
    try:
        agent.run("What's the weather in Paris?")
        print("  (unexpected — the run completed without detecting a loop)")
    except RepeatedToolCallError as exc:
        print(f"  Caught RepeatedToolCallError: {exc}")
        print(f"    tool_name={exc.tool_name!r}  count={exc.count}")
    print()

    # ---- Demo 2: varied calls run fine ----
    print("Demo 2: a model that varies its arguments runs normally")
    print("-" * 40)
    agent2 = build_agent(varied_responses, max_repeated_calls=2)
    result = agent2.run("Compare the weather in Paris and Tokyo.")
    print(f"  Answer: {result.content}")
    if result.usage is not None:
        print(f"  Usage:  steps={result.usage.steps} tool_calls={result.usage.tool_calls}")
    print()

    print("✓ Identical-call loops are broken early; varied calls pass through.")


if __name__ == "__main__":
    main()
