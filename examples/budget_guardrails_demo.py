"""
examples/budget_guardrails_demo.py — toolproxy v0.6

Demonstrates per-run budget guardrails: cap how many tool calls (and
roughly how many tokens) a single agent run may consume. A runaway
agent that quietly paginates an API forever is exactly the failure
this prevents — past the ceiling the run raises BudgetExceededError.

Two runs are shown:
  1. A tight budget (max_tool_calls=2) tripped by a model that keeps
     fetching pages → BudgetExceededError, caught and printed.
  2. A normal small run that stays within budget → result.usage shows
     the per-run accounting (steps / tool_calls / tokens).

Run:
    python examples/budget_guardrails_demo.py

No API key needed (uses MockClient).
"""
import sys

from toolproxy import UniversalAgent, tool
from toolproxy.llm_client import MockClient, ModelResponse

# BudgetExceededError is part of the v0.6 public API. Fall back to the
# exceptions module for installs where the top-level re-export isn't present.
try:
    from toolproxy import BudgetExceededError
except ImportError:  # pragma: no cover
    from toolproxy.exceptions import BudgetExceededError

# Make the unicode banner printable on Windows consoles (cp1252).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------------
# A paginating tool — the kind of call a model can loop on forever
# ---------------------------------------------------------------------------

@tool
def fetch_page(page: int) -> str:
    """Fetch one page of search results."""
    # Real implementation would hit a paginated API endpoint.
    return f"page {page}: [result A, result B, result C]"


# ---------------------------------------------------------------------------
# Helper: build an agent with v0.6 guardrails.
#
# The guardrail params (max_tool_calls / token_budget / max_repeated_calls)
# are the documented v0.6 UniversalAgent kwargs. We construct via those
# kwargs when available, and otherwise inject them onto the underlying
# loop/executor so this example runs against in-progress builds too.
# ---------------------------------------------------------------------------

def build_agent(responses, **guardrails):
    client = MockClient(responses=responses)
    try:
        return UniversalAgent(
            model="mock/test",
            client=client,
            tools=[fetch_page],
            **guardrails,
        )
    except TypeError:
        agent = UniversalAgent(model="mock/test", client=client, tools=[fetch_page])
        if "max_tool_calls" in guardrails:
            agent._loop._max_tool_calls = guardrails["max_tool_calls"]
        if "token_budget" in guardrails:
            agent._loop._token_budget = guardrails["token_budget"]
        if "max_repeated_calls" in guardrails:
            agent._loop._max_repeated_calls = guardrails["max_repeated_calls"]
        return agent


# A model that keeps asking for the next page — never stops on its own.
runaway_responses = [
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "fetch_page", "arguments": {"page": 1}}}'),
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "fetch_page", "arguments": {"page": 2}}}'),
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "fetch_page", "arguments": {"page": 3}}}'),
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "fetch_page", "arguments": {"page": 4}}}'),
    ModelResponse(raw_text='{"type": "final", "content": "Done (should never reach here)."}'),
]

# A well-behaved model: one page, then a final answer.
small_run_responses = [
    ModelResponse(raw_text='{"type": "tool_call", "tool": {"tool_name": "fetch_page", "arguments": {"page": 1}}}'),
    ModelResponse(raw_text='{"type": "final", "content": "Found 3 results on page 1."}'),
]


def main():
    print("=" * 60)
    print("  toolproxy v0.6 — Budget Guardrails Demo")
    print("=" * 60)
    print()

    # ---- Demo 1: tight budget trips BudgetExceededError ----
    print("Demo 1: max_tool_calls=2 on a runaway paginating model")
    print("-" * 40)
    agent = build_agent(runaway_responses, max_tool_calls=2, token_budget=8000)
    try:
        agent.run("Fetch every page of results.")
        print("  (unexpected — the run completed without tripping the budget)")
    except BudgetExceededError as exc:
        print(f"  Caught BudgetExceededError: {exc}")
        print(f"    limit_kind={exc.limit_kind!r}  limit={exc.limit:g}  used={exc.used:g}")
    print()

    # ---- Demo 2: a normal run reports usage ----
    print("Demo 2: a small run stays within budget — inspect result.usage")
    print("-" * 40)
    agent2 = build_agent(small_run_responses, max_tool_calls=10, token_budget=8000)
    result = agent2.run("How many results are on the first page?")
    print(f"  Answer: {result.content}")
    if result.usage is not None:
        print(f"  Usage:  steps={result.usage.steps} "
              f"tool_calls={result.usage.tool_calls} "
              f"tokens={result.usage.tokens}")
    print()

    print("✓ Budgets cap runaway runs; usage is reported on every run.")


if __name__ == "__main__":
    main()
