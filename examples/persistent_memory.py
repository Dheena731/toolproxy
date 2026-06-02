"""
Persistent Memory Demo — toolproxy v0.4

Shows JsonFileMemory that keeps conversation history across
multiple script runs (survives process restarts).

Run this script several times to see the agent remember prior context:
    python examples/persistent_memory.py

No API key needed (uses MockClient that echoes memory-aware responses).
"""
import os
from pathlib import Path

from toolproxy import UniversalAgent, tool
from toolproxy.llm_client import MockClient, ModelResponse
from toolproxy.memory import JsonFileMemory


HISTORY_FILE = Path("chat_history.json")


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

@tool
def get_time() -> str:
    """Get the current time."""
    from datetime import datetime
    return datetime.now().strftime("%H:%M:%S")


# ---------------------------------------------------------------------------
# Mock responses
# ---------------------------------------------------------------------------

def _responses_for_run(run_number: int):
    if run_number == 1:
        return [
            ModelResponse(raw_text='{"type": "final", "content": "Nice to meet you! I\'ll remember your name."}'),
        ]
    elif run_number == 2:
        return [
            ModelResponse(raw_text='{"type": "final", "content": "Hello again! I remember you from our last conversation."}'),
        ]
    else:
        return [
            ModelResponse(raw_text='{"type": "final", "content": "Welcome back! I still remember all our previous conversations."}'),
        ]


def main():
    memory = JsonFileMemory(HISTORY_FILE, max_messages=20)
    history = memory.load()
    run_number = max(1, len([m for m in history if m.role == "user"]) + 1)

    print("=" * 60)
    print("toolproxy v0.4 — Persistent Memory Demo")
    print("=" * 60)
    print(f"Run #{run_number}  |  History file: {HISTORY_FILE}")
    print(f"Messages in memory: {len(history)}")
    print()

    agent = UniversalAgent(
        model="mock/test",
        client=MockClient(responses=_responses_for_run(run_number)),
        tools=[get_time],
        memory=memory,
    )

    prompts = {
        1: "Hi! My name is Alice.",
        2: "Do you remember who I am?",
        3: "How many times have we spoken?",
    }
    prompt = prompts.get(run_number, "Tell me something you remember.")

    print(f"User: {prompt}")
    result = agent.run(prompt)
    print(f"Agent: {result.content}")
    print()

    updated = memory.load()
    print(f"History now has {len(updated)} message(s).")
    print(f"Run this script again to continue the conversation!")
    print(f"(Delete '{HISTORY_FILE}' to start fresh)")


if __name__ == "__main__":
    main()
