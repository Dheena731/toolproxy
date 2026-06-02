"""
Caching Demo — toolproxy v0.4

Shows how InMemoryToolCache prevents repeated tool invocations when
the same query is made multiple times during an agent conversation.

Run with:
    python examples/caching_demo.py

No API key needed (uses MockClient).
"""
import time

from toolproxy import UniversalAgent, tool
from toolproxy.cache import InMemoryToolCache
from toolproxy.llm_client import MockClient, ModelResponse


# ---------------------------------------------------------------------------
# Simulated "expensive" tool
# ---------------------------------------------------------------------------

call_count = 0


@tool
def search_web(query: str) -> str:
    """Search the web for information about a topic."""
    global call_count
    call_count += 1
    # Simulate a slow API call
    time.sleep(0.05)
    print(f"  [Tool call #{call_count}] search_web(query={query!r})")
    return f"Results for '{query}': Python was created by Guido van Rossum in 1991."


# ---------------------------------------------------------------------------
# Mock responses that ask for the same tool twice
# ---------------------------------------------------------------------------

responses = [
    # First run: call search_web
    ModelResponse(
        raw_text='{"type": "tool_call", "tool": {"tool_name": "search_web", "arguments": {"query": "Python history"}}}'
    ),
    ModelResponse(
        raw_text='{"type": "final", "content": "Python was created in 1991."}'
    ),
    # Second run: ask for same query again (should hit cache)
    ModelResponse(
        raw_text='{"type": "tool_call", "tool": {"tool_name": "search_web", "arguments": {"query": "Python history"}}}'
    ),
    ModelResponse(
        raw_text='{"type": "final", "content": "As I mentioned, Python was created in 1991."}'
    ),
]


def main():
    cache = InMemoryToolCache(ttl=300)  # 5-minute TTL

    agent = UniversalAgent(
        model="mock/test",
        client=MockClient(responses=responses),
        tools=[search_web],
        cache=cache,
    )

    print("=" * 60)
    print("toolproxy v0.4 — Tool Result Caching Demo")
    print("=" * 60)
    print()

    print("Run 1: First query (cache miss — tool will be called)")
    t0 = time.perf_counter()
    result = agent.run("Tell me about Python's history")
    t1 = time.perf_counter()
    print(f"  Answer: {result.content}")
    print(f"  Time: {(t1 - t0)*1000:.1f}ms")
    print()

    print("Run 2: Same query (cache HIT — tool skipped)")
    t0 = time.perf_counter()
    result = agent.run("Tell me about Python's history again")
    t1 = time.perf_counter()
    print(f"  Answer: {result.content}")
    print(f"  Time: {(t1 - t0)*1000:.1f}ms")
    print()

    stats = cache.stats()
    print(f"Cache stats: {stats}")
    print(f"Total tool invocations: {call_count} (expected 1 — second was cached)")


if __name__ == "__main__":
    main()
