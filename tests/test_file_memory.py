"""
Tests for v0.4 JsonFileMemory — persistent JSON file-backed memory.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolproxy.memory import JsonFileMemory
from toolproxy.schemas import Message


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _msgs(*contents_and_roles) -> list[Message]:
    """Build Message objects from alternating (role, content) pairs."""
    msgs = []
    it = iter(contents_and_roles)
    for role in it:
        content = next(it)
        msgs.append(Message(role=role, content=content))
    return msgs


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------

class TestJsonFileMemoryBasic:
    def test_starts_empty(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "chat.json")
        assert mem.load() == []

    def test_save_and_load_roundtrip(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "chat.json")
        messages = _msgs("user", "hello", "assistant", "hi there")
        mem.save(messages)
        loaded = mem.load()
        assert len(loaded) == 2
        assert loaded[0].content == "hello"
        assert loaded[1].role == "assistant"

    def test_clear_deletes_file(self, tmp_path):
        path = tmp_path / "chat.json"
        mem = JsonFileMemory(path)
        mem.save(_msgs("user", "test"))
        assert path.exists()
        mem.clear()
        assert not path.exists()
        assert mem.load() == []

    def test_clear_on_missing_file_is_safe(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "nonexistent.json")
        mem.clear()  # should not raise

    def test_load_returns_message_objects(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "chat.json")
        msg = Message(role="user", content="what is 2+2?")
        mem.save([msg])
        loaded = mem.load()
        assert isinstance(loaded[0], Message)
        assert loaded[0].role == "user"

    def test_overwrite_on_save(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "chat.json")
        mem.save(_msgs("user", "first"))
        mem.save(_msgs("user", "second"))
        loaded = mem.load()
        assert len(loaded) == 1
        assert loaded[0].content == "second"

    def test_repr(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "chat.json", max_messages=5)
        assert "JsonFileMemory" in repr(mem)
        assert "max_messages=5" in repr(mem)


# ---------------------------------------------------------------------------
# Persistence across instances
# ---------------------------------------------------------------------------

class TestJsonFileMemoryPersistence:
    def test_survives_new_instance(self, tmp_path):
        """A new JsonFileMemory object pointing to the same file loads data."""
        path = tmp_path / "history.json"
        m1 = JsonFileMemory(path)
        m1.save(_msgs("user", "remember me"))

        m2 = JsonFileMemory(path)
        loaded = m2.load()
        assert loaded[0].content == "remember me"

    def test_multiple_saves_accumulate_correctly(self, tmp_path):
        path = tmp_path / "history.json"
        mem = JsonFileMemory(path)
        # Simulate two turns
        mem.save(_msgs("user", "turn 1 user"))
        existing = mem.load()
        mem.save(existing + _msgs("assistant", "turn 1 ai"))
        existing = mem.load()
        mem.save(existing + _msgs("user", "turn 2 user"))
        loaded = mem.load()
        assert len(loaded) == 3

    def test_corrupted_file_returns_empty(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("[[[ not valid json")
        mem = JsonFileMemory(path)
        assert mem.load() == []


# ---------------------------------------------------------------------------
# max_messages trimming
# ---------------------------------------------------------------------------

class TestJsonFileMemoryTrimming:
    def test_max_messages_trims_oldest(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "c.json", max_messages=2)
        messages = _msgs(
            "user", "m1",
            "user", "m2",
            "user", "m3",
        )
        mem.save(messages)
        loaded = mem.load()
        assert len(loaded) == 2
        assert loaded[0].content == "m2"
        assert loaded[1].content == "m3"

    def test_system_messages_preserved(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "c.json", max_messages=2, preserve_system=True)
        messages = _msgs(
            "system", "sys_prompt",
            "user", "m1",
            "user", "m2",
            "user", "m3",
        )
        mem.save(messages)
        loaded = mem.load()
        # System message always kept, plus last 2 non-system
        assert loaded[0].role == "system"
        assert len([m for m in loaded if m.role != "system"]) == 2

    def test_preserve_system_false_includes_system_in_count(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "c.json", max_messages=2, preserve_system=False)
        messages = _msgs(
            "system", "sys",
            "user", "m1",
            "user", "m2",
        )
        mem.save(messages)
        loaded = mem.load()
        assert len(loaded) == 2
        # Oldest (system) should be dropped
        assert all(m.role != "system" for m in loaded)

    def test_no_max_messages_keeps_all(self, tmp_path):
        mem = JsonFileMemory(tmp_path / "c.json")
        # Build 10 messages manually
        all_msgs = [Message(role="user", content=f"m{i}") for i in range(10)]
        mem.save(all_msgs)
        loaded = mem.load()
        assert len(loaded) == 10


# ---------------------------------------------------------------------------
# Integration with UniversalAgent
# ---------------------------------------------------------------------------

class TestJsonFileMemoryWithAgent:
    def test_agent_remembers_across_runs(self, tmp_path):
        from unittest.mock import patch
        from toolproxy import UniversalAgent
        from toolproxy.llm_client import MockClient, ModelResponse

        path = tmp_path / "chat.json"

        responses = [
            ModelResponse(raw_text='{"type": "final", "content": "I remember: hello"}'),
        ]
        mock_client = MockClient(responses=responses)

        agent = UniversalAgent(
            model="mock/test",
            client=mock_client,
            memory=JsonFileMemory(path),
        )

        # Seed memory manually
        agent.memory.save([Message(role="user", content="hello")])
        result = agent.run("what did I say?")
        assert result.content == "I remember: hello"

    def test_agent_clear_memory_removes_file(self, tmp_path):
        from toolproxy import UniversalAgent
        from toolproxy.llm_client import MockClient, ModelResponse

        path = tmp_path / "chat.json"
        responses = [
            ModelResponse(raw_text='{"type": "final", "content": "ok"}'),
        ]
        agent = UniversalAgent(
            model="mock/test",
            client=MockClient(responses=responses),
            memory=JsonFileMemory(path),
        )
        agent.memory.save(_msgs("user", "test"))
        agent.clear_memory()
        assert not path.exists()
