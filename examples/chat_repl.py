"""
examples/chat_repl.py — toolproxy v0.5

Demonstrates agent.chat() — a single-line interactive multi-turn terminal
chat session with tool calling and memory.

Run:
    export OPENROUTER_API_KEY=sk-...
    python examples/chat_repl.py
"""
import os
from datetime import datetime
from toolproxy import UniversalAgent, tool
from toolproxy.memory import ConversationBuffer, SqliteMemory


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's sunny and 28°C in {city}."


@tool
def get_time() -> str:
    """Get the current date and time."""
    return f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    try:
        # Only allow safe math expressions
        allowed = set("0123456789+-*/()., ")
        if all(c in allowed for c in expression):
            return str(eval(expression))
        return "Error: unsafe expression"
    except Exception as e:
        return f"Error: {e}"


def main():
    model = os.environ.get("OPENROUTER_MODEL", "openrouter/mistralai/mistral-7b-instruct")
    api_key = os.environ.get("OPENROUTER_API_KEY", "")

    # Use SqliteMemory for persistent sessions across restarts
    memory = SqliteMemory("chat_sessions.db", session_id="demo_user")

    agent = UniversalAgent(
        model=model,
        api_key=api_key,
        tools=[get_weather, get_time, calculate],
        memory=memory,
        max_steps=5,
    )

    # Start the interactive REPL — one line!
    agent.chat(
        welcome_msg=(
            "\n" + "=" * 55 + "\n"
            "  toolproxy v0.5 — Interactive Chat Demo\n"
            f"  Model:   {model}\n"
            "  Tools:   get_weather, get_time, calculate\n"
            "  Memory:  SQLite (persistent across restarts)\n"
            "  Type 'quit' to exit\n"
            + "=" * 55 + "\n"
        ),
        exit_cmd="quit",
        stream=False,
    )

    # After chat ends, show session stats
    print(f"Session stored: {memory.message_count()} messages")
    print(f"All sessions: {memory.sessions()}")


if __name__ == "__main__":
    main()
