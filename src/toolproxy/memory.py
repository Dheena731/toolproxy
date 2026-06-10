"""
Conversation memory for toolproxy agents.

Memory keeps conversation history across multiple ``agent.run()`` calls,
allowing the agent to maintain context in multi-turn interactions.

Built-in implementations:
    ConversationBuffer     — retains all messages forever.
    SlidingWindowMemory    — keeps the last N messages (by count).
    TokenWindowMemory      — keeps messages within a token budget
                             (uses char/4 approximation, no tiktoken needed).
    JsonFileMemory         — persists history to a JSON file on disk,
                             surviving process restarts (v0.4).

Usage::

    from toolproxy.memory import ConversationBuffer, JsonFileMemory

    agent = UniversalAgent(
        model="openrouter/mistral-7b",
        tools=[...],
        memory=ConversationBuffer(),
    )

    agent.run("My name is Dhinakaran")
    agent.run("What is my name?")   # remembers context

    # Persistent across restarts:
    agent2 = UniversalAgent(
        model="openrouter/mistral-7b",
        tools=[...],
        memory=JsonFileMemory("chat_history.json"),
    )
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

from .schemas import Message


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseMemory(ABC):
    """
    Abstract base class for all memory implementations.

    Each call to ``agent.run()`` will:
    1. Load history via ``load()``.
    2. Prepend it to the new messages.
    3. Save the combined conversation via ``save()`` after the run.
    """

    @abstractmethod
    def load(self) -> List[Message]:
        """Return the stored conversation history (oldest first)."""

    @abstractmethod
    def save(self, messages: List[Message]) -> None:
        """
        Persist *messages* (the full conversation after a run).

        Implementations may choose to store all messages, or trim them
        before saving to enforce capacity limits.
        """

    @abstractmethod
    def clear(self) -> None:
        """Erase all stored messages."""

    # ------------------------------------------------------------------
    # Optional convenience
    # ------------------------------------------------------------------

    def add(self, message: Message) -> None:
        """
        Append a single message and immediately save.

        The default implementation loads, appends, and saves. Override
        for more efficient implementations.
        """
        history = self.load()
        history.append(message)
        self.save(history)

    def __len__(self) -> int:
        return len(self.load())


# ---------------------------------------------------------------------------
# ConversationBuffer — keeps everything
# ---------------------------------------------------------------------------

class ConversationBuffer(BaseMemory):
    """
    Stores the entire conversation history in memory.

    No trimming is applied — all messages are retained indefinitely.
    Suitable for short to medium conversations.
    """

    def __init__(self) -> None:
        self._messages: List[Message] = []

    def load(self) -> List[Message]:
        return list(self._messages)

    def save(self, messages: List[Message]) -> None:
        self._messages = list(messages)

    def clear(self) -> None:
        self._messages.clear()


# ---------------------------------------------------------------------------
# SlidingWindowMemory — keep last N messages
# ---------------------------------------------------------------------------

class SlidingWindowMemory(BaseMemory):
    """
    Retains the last ``max_messages`` messages in the conversation.

    When the window is full, the oldest messages are dropped. System
    messages (role="system") are always preserved at the front regardless
    of window size.

    Parameters
    ----------
    max_messages:
        Maximum number of non-system messages to retain.
    preserve_system:
        If True (default), system messages are always kept and not counted
        toward the window limit.
    """

    def __init__(self, max_messages: int = 20, preserve_system: bool = True) -> None:
        if max_messages < 1:
            raise ValueError("max_messages must be >= 1")
        self._max = max_messages
        self._preserve_system = preserve_system
        self._messages: List[Message] = []

    def load(self) -> List[Message]:
        return list(self._messages)

    def save(self, messages: List[Message]) -> None:
        if self._preserve_system:
            system_msgs = [m for m in messages if m.role == "system"]
            non_system = [m for m in messages if m.role != "system"]
            trimmed = non_system[-self._max :]
            self._messages = system_msgs + trimmed
        else:
            self._messages = list(messages[-self._max :])

    def clear(self) -> None:
        self._messages.clear()

    @property
    def max_messages(self) -> int:
        return self._max


# ---------------------------------------------------------------------------
# TokenWindowMemory — keep messages within a token budget
# ---------------------------------------------------------------------------

def _estimate_tokens(text: str) -> int:
    """
    Rough token count estimate: len(text) / 4.

    Avoids a tiktoken dependency while giving a reasonable approximation
    for English text (GPT tokenizer averages ~4 chars/token).
    """
    return max(1, len(text) // 4)


class TokenWindowMemory(BaseMemory):
    """
    Retains messages within a total token budget.

    Uses a character-based approximation (chars / 4 ≈ tokens). System
    messages are always kept and count toward the budget.

    Parameters
    ----------
    max_tokens:
        Maximum estimated token count for stored messages.
    """

    def __init__(self, max_tokens: int = 4000) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self._max_tokens = max_tokens
        self._messages: List[Message] = []

    def load(self) -> List[Message]:
        return list(self._messages)

    def save(self, messages: List[Message]) -> None:
        """Trim oldest non-system messages until within the token budget."""
        system_msgs = [m for m in messages if m.role == "system"]
        non_system = [m for m in messages if m.role != "system"]

        system_tokens = sum(_estimate_tokens(m.content) for m in system_msgs)
        budget = self._max_tokens - system_tokens

        # Walk from newest to oldest, keeping messages that fit
        kept: List[Message] = []
        used = 0
        for msg in reversed(non_system):
            cost = _estimate_tokens(msg.content)
            if used + cost > budget and kept:
                break
            kept.insert(0, msg)
            used += cost

        self._messages = system_msgs + kept

    def clear(self) -> None:
        self._messages.clear()

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def estimated_tokens(self) -> int:
        """Return the estimated token count of the currently stored messages."""
        return sum(_estimate_tokens(m.content) for m in self._messages)


# ---------------------------------------------------------------------------
# JsonFileMemory — persistent JSON file-backed memory (v0.4)
# ---------------------------------------------------------------------------

class JsonFileMemory(BaseMemory):
    """
    Persists conversation history to a JSON file on disk.

    Unlike in-memory implementations, ``JsonFileMemory`` survives process
    restarts — the history is reloaded from disk on every ``load()`` call.

    Parameters
    ----------
    path:
        Path to the JSON file (created automatically if missing).
    max_messages:
        If set, only the last *max_messages* non-system messages are kept.
        System messages are always preserved.
    preserve_system:
        If True (default), system messages are always kept and excluded
        from the *max_messages* count.
    """

    def __init__(
        self,
        path: str | Path,
        max_messages: Optional[int] = None,
        preserve_system: bool = True,
    ) -> None:
        self._path = Path(path)
        self._max_messages = max_messages
        self._preserve_system = preserve_system

    # ------------------------------------------------------------------
    # Disk I/O helpers
    # ------------------------------------------------------------------

    def _load_from_disk(self) -> List[Message]:
        """Read and deserialize messages from the JSON file."""
        try:
            if self._path.exists():
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                return [Message.model_validate(m) for m in raw]
        except Exception:
            pass
        return []

    def _save_to_disk(self, messages: List[Message]) -> None:
        """Serialize and write *messages* to the JSON file."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # Atomic-ish write: write to .tmp then rename
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps([m.model_dump() for m in messages], indent=2),
                encoding="utf-8",
            )
            tmp.replace(self._path)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # BaseMemory interface
    # ------------------------------------------------------------------

    def load(self) -> List[Message]:
        return self._load_from_disk()

    def save(self, messages: List[Message]) -> None:
        """Trim if max_messages is set, then persist to disk."""
        if self._max_messages is not None:
            if self._preserve_system:
                system_msgs = [m for m in messages if m.role == "system"]
                non_system = [m for m in messages if m.role != "system"]
                trimmed = non_system[-self._max_messages :]
                messages = system_msgs + trimmed
            else:
                messages = list(messages[-self._max_messages :])
        self._save_to_disk(messages)

    def clear(self) -> None:
        """Delete the backing JSON file."""
        try:
            if self._path.exists():
                self._path.unlink()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"JsonFileMemory(path={str(self._path)!r}, "
            f"max_messages={self._max_messages!r})"
        )


# ---------------------------------------------------------------------------
# SQLite memory (v0.5) -- queryable, session-aware persistent history
# ---------------------------------------------------------------------------

class SqliteMemory(BaseMemory):
    """
    Persistent, queryable conversation memory backed by SQLite.

    Unlike ``JsonFileMemory`` which stores a flat JSON array,
    ``SqliteMemory`` supports:
    - Multiple sessions in a single database file.
    - Full-text search across messages via SQL LIKE.
    - Listing all session IDs in the database.
    - Atomic writes (BEGIN/COMMIT) safe for concurrent access.

    Uses the stdlib ``sqlite3`` module -- no extra dependencies.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file (created if absent).
    session_id:
        Logical session identifier. Defaults to ``"default"``.
    max_messages:
        Keep at most this many non-system messages. ``None`` = unlimited.
    preserve_system:
        When trimming, always keep system-role messages (default True).
    """

    def __init__(
        self,
        db_path,
        session_id: str = "default",
        max_messages=None,
        preserve_system: bool = True,
    ) -> None:
        import sqlite3 as _sqlite3
        from pathlib import Path as _Path

        self._db_path = _Path(db_path)
        self._session_id = session_id
        self._max_messages = max_messages
        self._preserve_system = preserve_system
        self._conn = _sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = _sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id   TEXT    NOT NULL,
                    role         TEXT    NOT NULL,
                    content      TEXT    NOT NULL,
                    tool_name    TEXT,
                    tool_call_id TEXT,
                    created_at   TEXT    DEFAULT (datetime('now'))
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session ON messages (session_id)"
            )

    def load(self):
        cursor = self._conn.execute(
            "SELECT role, content, tool_name, tool_call_id FROM messages "
            "WHERE session_id = ? ORDER BY id ASC",
            (self._session_id,),
        )
        return [
            Message(
                role=row["role"],
                content=row["content"],
                tool_name=row["tool_name"],
                tool_call_id=row["tool_call_id"],
            )
            for row in cursor.fetchall()
        ]

    def save(self, messages) -> None:
        """Atomically replace all messages for this session."""
        trimmed = self._trim(messages)
        with self._conn:
            self._conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (self._session_id,),
            )
            self._conn.executemany(
                "INSERT INTO messages (session_id, role, content, tool_name, tool_call_id) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (self._session_id, m.role, m.content, m.tool_name, m.tool_call_id)
                    for m in trimmed
                ],
            )

    def clear(self) -> None:
        """Delete all messages for this session only."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (self._session_id,),
            )

    def sessions(self):
        """Return all distinct session IDs in the database."""
        cursor = self._conn.execute(
            "SELECT DISTINCT session_id FROM messages ORDER BY session_id"
        )
        return [row[0] for row in cursor.fetchall()]

    def search(self, keyword: str, session_id=None):
        """
        Search messages whose content contains *keyword* (case-insensitive).

        Pass session_id="" to search across ALL sessions.
        """
        sid = session_id if session_id is not None else self._session_id
        if sid:
            cursor = self._conn.execute(
                "SELECT role, content, tool_name, tool_call_id FROM messages "
                "WHERE session_id = ? AND content LIKE ? ORDER BY id ASC",
                (sid, f"%{keyword}%"),
            )
        else:
            cursor = self._conn.execute(
                "SELECT role, content, tool_name, tool_call_id FROM messages "
                "WHERE content LIKE ? ORDER BY id ASC",
                (f"%{keyword}%",),
            )
        return [
            Message(
                role=row["role"],
                content=row["content"],
                tool_name=row["tool_name"],
                tool_call_id=row["tool_call_id"],
            )
            for row in cursor.fetchall()
        ]

    def message_count(self, session_id=None) -> int:
        """Return number of messages for session_id (defaults to current)."""
        sid = session_id or self._session_id
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ?", (sid,)
        )
        return cursor.fetchone()[0]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _trim(self, messages):
        if self._max_messages is None:
            return messages
        if self._preserve_system:
            system = [m for m in messages if m.role == "system"]
            non_sys = [m for m in messages if m.role != "system"]
            return system + non_sys[-self._max_messages:]
        return messages[-self._max_messages:]

    def __len__(self) -> int:
        return self.message_count()

    def __repr__(self) -> str:
        return (
            f"SqliteMemory(db={str(self._db_path)!r}, "
            f"session={self._session_id!r}, "
            f"max_messages={self._max_messages!r})"
        )
