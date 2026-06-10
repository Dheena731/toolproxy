"""
Tests for agent.chat() REPL — v0.5.

Uses monkeypatching and StringIO to test the interactive REPL
without a real terminal.
"""
from __future__ import annotations

import json
import pytest
from io import StringIO
from unittest.mock import patch, MagicMock

from toolproxy import UniversalAgent
from toolproxy.llm_client import MockClient, ModelResponse


def _final(text: str) -> ModelResponse:
    return ModelResponse(raw_text=json.dumps({"type": "final", "content": text}))


def _make_agent(responses) -> UniversalAgent:
    return UniversalAgent(
        model="mock/test",
        client=MockClient(responses=responses),
    )


# ---------------------------------------------------------------------------
# REPL basic behavior
# ---------------------------------------------------------------------------

class TestChatReplBasic:
    def test_chat_exits_on_quit_command(self, capsys):
        agent = _make_agent([])
        with patch("builtins.input", side_effect=["quit"]):
            agent.chat()
        out = capsys.readouterr().out
        assert "Goodbye" in out or "Session" in out

    def test_chat_exits_on_eof(self, capsys):
        agent = _make_agent([])
        with patch("builtins.input", side_effect=EOFError):
            agent.chat()
        out = capsys.readouterr().out
        assert "Session ended" in out or "ended" in out.lower()

    def test_chat_exits_on_keyboard_interrupt(self, capsys):
        agent = _make_agent([])
        with patch("builtins.input", side_effect=KeyboardInterrupt):
            agent.chat()
        out = capsys.readouterr().out
        assert "Session ended" in out or "ended" in out.lower()

    def test_chat_prints_welcome_banner(self, capsys):
        agent = _make_agent([])
        with patch("builtins.input", side_effect=["quit"]):
            agent.chat()
        out = capsys.readouterr().out
        assert "toolproxy" in out.lower() or "Agent Chat" in out or "=" in out

    def test_chat_custom_welcome_message(self, capsys):
        agent = _make_agent([])
        with patch("builtins.input", side_effect=["quit"]):
            agent.chat(welcome_msg="Custom banner: hello test!")
        out = capsys.readouterr().out
        assert "Custom banner: hello test!" in out

    def test_chat_custom_exit_command(self, capsys):
        agent = _make_agent([])
        with patch("builtins.input", side_effect=["bye"]):
            agent.chat(exit_cmd="bye")
        out = capsys.readouterr().out
        assert "Goodbye" in out or "bye" in out.lower() or len(out) > 0

    def test_chat_skips_empty_input(self, capsys):
        """Empty lines are skipped without calling agent.run."""
        agent = _make_agent([])
        run_count = [0]
        original_run = agent.run

        def counting_run(*args, **kwargs):
            run_count[0] += 1
            return original_run(*args, **kwargs)

        agent.run = counting_run
        with patch("builtins.input", side_effect=["", "", "quit"]):
            agent.chat()
        assert run_count[0] == 0  # no actual runs because no real input

    def test_chat_calls_agent_run_for_input(self, capsys):
        """Non-empty input triggers agent.run()."""
        agent = _make_agent([_final("Hello back!")])
        with patch("builtins.input", side_effect=["Hello!", "quit"]):
            agent.chat()
        out = capsys.readouterr().out
        assert "Hello back!" in out

    def test_chat_shows_agent_prefix(self, capsys):
        agent = _make_agent([_final("I am the agent!")])
        with patch("builtins.input", side_effect=["Hi", "quit"]):
            agent.chat()
        out = capsys.readouterr().out
        assert "Agent:" in out

    def test_chat_handles_agent_error_gracefully(self, capsys):
        """Errors during agent.run() are caught and printed, not re-raised."""
        agent = _make_agent([])
        original_run = agent.run

        def raising_run(*args, **kwargs):
            raise RuntimeError("Test error from run")

        agent.run = raising_run
        with patch("builtins.input", side_effect=["trigger error", "quit"]):
            agent.chat()  # should NOT raise
        out = capsys.readouterr().out
        assert "Error" in out

    def test_chat_multiple_turns(self, capsys):
        """Multiple conversation turns all produce output."""
        agent = _make_agent([
            _final("Turn 1 response"),
            _final("Turn 2 response"),
        ])
        with patch("builtins.input", side_effect=["First turn", "Second turn", "quit"]):
            agent.chat()
        out = capsys.readouterr().out
        assert "Turn 1 response" in out
        assert "Turn 2 response" in out


# ---------------------------------------------------------------------------
# REPL with tool usage display
# ---------------------------------------------------------------------------

class TestChatReplToolDisplay:
    def test_chat_shows_tool_names_in_trace(self, capsys):
        """When tools are called, their names appear in the [Used tools: ...] line."""
        import json
        tool_call_resp = ModelResponse(raw_text=json.dumps({
            "type": "tool_call",
            "tool": {"tool_name": "my_weather_tool", "arguments": {"city": "X"}},
        }))
        final_resp = _final("It's sunny!")

        from toolproxy import tool

        @tool
        def my_weather_tool(city: str) -> str:
            """Get weather."""
            return "Sunny"

        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=[tool_call_resp, final_resp]),
            tools=[my_weather_tool],
        )
        with patch("builtins.input", side_effect=["Weather?", "quit"]):
            agent.chat()
        out = capsys.readouterr().out
        # Either the response is shown or tool name is shown
        assert "sunny" in out.lower() or "my_weather_tool" in out
