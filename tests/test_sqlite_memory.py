"""
Tests for SqliteMemory — v0.5.

Covers: load/save/clear, trimming, sessions(), search(), message_count(),
max_messages enforcement, preserve_system, and multi-session isolation.
"""
from __future__ import annotations

import pytest
from pathlib import Path

from toolproxy.memory import SqliteMemory
from toolproxy.schemas import Message


def _msg(role: str, content: str) -> Message:
    return Message(role=role, content=content)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_chat.db"


@pytest.fixture
def mem(db_path: Path) -> SqliteMemory:
    m = SqliteMemory(db_path, session_id="test_session")
    yield m
    m.close()


# ---------------------------------------------------------------------------
# Basic load / save / clear
# ---------------------------------------------------------------------------

class TestSqliteMemoryBasic:
    def test_empty_on_new_session(self, mem):
        assert mem.load() == []

    def test_save_and_load_roundtrip(self, mem):
        messages = [
            _msg("system", "You are helpful"),
            _msg("user", "Hello"),
            _msg("assistant", "Hi there!"),
        ]
        mem.save(messages)
        loaded = mem.load()
        assert len(loaded) == 3
        assert loaded[0].role == "system"
        assert loaded[1].content == "Hello"
        assert loaded[2].content == "Hi there!"

    def test_save_overwrites_existing(self, mem):
        mem.save([_msg("user", "First")])
        mem.save([_msg("user", "Second")])
        loaded = mem.load()
        assert len(loaded) == 1
        assert loaded[0].content == "Second"

    def test_clear_removes_all(self, mem):
        mem.save([_msg("user", "Hello"), _msg("assistant", "Hi")])
        mem.clear()
        assert mem.load() == []

    def test_clear_preserves_other_sessions(self, db_path):
        m1 = SqliteMemory(db_path, session_id="alice")
        m2 = SqliteMemory(db_path, session_id="bob")
        m1.save([_msg("user", "Alice msg")])
        m2.save([_msg("user", "Bob msg")])
        m1.clear()
        assert m1.load() == []
        assert len(m2.load()) == 1
        m1.close()
        m2.close()

    def test_tool_messages_preserved(self, mem):
        msgs = [
            Message(role="tool", content="tool result", tool_name="my_tool", tool_call_id="call_1")
        ]
        mem.save(msgs)
        loaded = mem.load()
        assert loaded[0].tool_name == "my_tool"
        assert loaded[0].tool_call_id == "call_1"


# ---------------------------------------------------------------------------
# max_messages trimming
# ---------------------------------------------------------------------------

class TestSqliteMemoryTrimming:
    def test_max_messages_limits_count(self, db_path):
        mem = SqliteMemory(db_path, session_id="trim_test", max_messages=3)
        messages = [_msg("user", f"msg {i}") for i in range(10)]
        mem.save(messages)
        loaded = mem.load()
        # 3 newest non-system messages
        assert len(loaded) == 3
        assert loaded[-1].content == "msg 9"
        mem.close()

    def test_system_message_preserved_when_trimming(self, db_path):
        mem = SqliteMemory(db_path, session_id="sys_trim", max_messages=2, preserve_system=True)
        messages = [
            _msg("system", "You are an expert"),
            _msg("user", "First"),
            _msg("user", "Second"),
            _msg("user", "Third"),
        ]
        mem.save(messages)
        loaded = mem.load()
        # system + 2 newest
        assert len(loaded) == 3
        assert loaded[0].role == "system"
        assert loaded[-1].content == "Third"
        mem.close()

    def test_no_limit_keeps_all(self, db_path):
        mem = SqliteMemory(db_path, session_id="no_limit")
        messages = [_msg("user", f"msg {i}") for i in range(50)]
        mem.save(messages)
        assert len(mem.load()) == 50
        mem.close()


# ---------------------------------------------------------------------------
# sessions()
# ---------------------------------------------------------------------------

class TestSqliteMemorySessions:
    def test_sessions_empty_initially(self, db_path):
        mem = SqliteMemory(db_path, session_id="s1")
        # No messages yet
        assert "s1" not in mem.sessions()
        mem.close()

    def test_sessions_returns_all_with_data(self, db_path):
        sessions = ["alice", "bob", "charlie"]
        handles = []
        for sid in sessions:
            m = SqliteMemory(db_path, session_id=sid)
            m.save([_msg("user", f"Hello from {sid}")])
            handles.append(m)
        # Use a fresh connection to list sessions
        checker = SqliteMemory(db_path)
        result = checker.sessions()
        for sid in sessions:
            assert sid in result
        checker.close()
        for m in handles:
            m.close()

    def test_single_session_listed(self, db_path):
        mem = SqliteMemory(db_path, session_id="only_one")
        mem.save([_msg("user", "Hi")])
        assert "only_one" in mem.sessions()
        mem.close()


# ---------------------------------------------------------------------------
# search()
# ---------------------------------------------------------------------------

class TestSqliteMemorySearch:
    def test_search_finds_matching_message(self, mem):
        mem.save([
            _msg("user", "Tell me about Python"),
            _msg("assistant", "Python is a programming language"),
            _msg("user", "What about JavaScript?"),
        ])
        results = mem.search("Python")
        assert len(results) == 2
        assert all("Python" in r.content for r in results)

    def test_search_case_insensitive(self, mem):
        mem.save([_msg("user", "Hello World")])
        assert len(mem.search("hello")) == 1
        assert len(mem.search("WORLD")) == 1

    def test_search_no_match_returns_empty(self, mem):
        mem.save([_msg("user", "Hello there")])
        assert mem.search("xyz_no_match") == []

    def test_search_cross_session(self, db_path):
        m1 = SqliteMemory(db_path, session_id="x")
        m2 = SqliteMemory(db_path, session_id="y")
        m1.save([_msg("user", "Python rocks")])
        m2.save([_msg("user", "Python is great")])
        # Search across all sessions by passing session_id=""
        results = m1.search("Python", session_id="")
        assert len(results) == 2
        m1.close()
        m2.close()


# ---------------------------------------------------------------------------
# message_count() and __len__
# ---------------------------------------------------------------------------

class TestSqliteMemoryCount:
    def test_message_count_empty(self, mem):
        assert mem.message_count() == 0

    def test_message_count_after_save(self, mem):
        mem.save([_msg("user", "A"), _msg("user", "B"), _msg("user", "C")])
        assert mem.message_count() == 3

    def test_len_equals_message_count(self, mem):
        mem.save([_msg("user", "X"), _msg("user", "Y")])
        assert len(mem) == mem.message_count()

    def test_message_count_after_clear(self, mem):
        mem.save([_msg("user", "X")])
        mem.clear()
        assert mem.message_count() == 0


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------

class TestSqliteMemoryRepr:
    def test_repr_contains_session(self, mem):
        r = repr(mem)
        assert "test_session" in r
        assert "SqliteMemory" in r
