"""
Local Ollama example — runs toolproxy against a local Ollama server.

Requires: Ollama installed and running locally.
Usage:
    ollama pull llama3
    python examples/local_ollama.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from toolproxy import UniversalAgent, tool
from toolproxy.llm_client import OllamaClient


@tool
def list_files(directory: str) -> str:
    """List files in a local directory."""
    import os as _os
    try:
        entries = _os.listdir(directory)
        if not entries:
            return f"Directory '{directory}' is empty."
        return "\n".join(entries[:20])  # limit output
    except FileNotFoundError:
        return f"Directory '{directory}' not found."
    except PermissionError:
        return f"Permission denied for '{directory}'."


@tool
def read_file(path: str, max_lines: int = 50) -> str:
    """Read the contents of a file (up to max_lines lines)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = []
            for i, line in enumerate(f):
                if i >= max_lines:
                    lines.append(f"... (truncated at {max_lines} lines)")
                    break
                lines.append(line.rstrip())
        return "\n".join(lines) if lines else "(empty file)"
    except FileNotFoundError:
        return f"File '{path}' not found."
    except PermissionError:
        return f"Permission denied for '{path}'."


def main():
    model = os.environ.get("OLLAMA_MODEL", "llama3")
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

    print(f"=== Local Ollama Demo ===")
    print(f"Model: {model} @ {base_url}")
    print("Mode: emulated (Ollama default)\n")

    client = OllamaClient(model=model, base_url=base_url, native_tools=False)

    agent = UniversalAgent(
        model=f"ollama/{model}",
        tools=[list_files, read_file],
        mode="emulated_only",
        client=client,
    )

    prompt = "List the files in the current directory."
    print(f"Prompt: {prompt}\n")

    result = agent.run(
        prompt,
        return_trace=True,
        on_tool_call=lambda s, tc: print(f"[Step {s}] → {tc.tool_name}({tc.arguments})"),
        on_tool_result=lambda s, tr: print(f"[Step {s}] ← {(tr.output or tr.error)[:200]}"),
    )

    print(f"\n✅ Answer: {result.content}")
    print(f"Steps: {result.steps_taken}")


if __name__ == "__main__":
    main()
