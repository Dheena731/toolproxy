"""
Tests for Phase 2 Memory — ConversationBuffer, SlidingWindowMemory, TokenWindowMemory.
"""
from __future__ import annotations

import pytest

from toolproxy import (
    UniversalAgent,
    MockClient,
    Message,
    tool,
)
from toolproxy.memory import (
    BaseMemory,
    ConversationBuffer,
    SlidingWindowMemory,
    TokenWindowMemory,
)


# ---------------------------------------------------------------------------
# ConversationBuffer
# ---------------------------------------------------------------------------

class TestConversationBuffer:
    def test_starts_empty(self):
        buf = ConversationBuffer()
        assert buf.load() == []
        assert len(buf) == 0

    def test_save_and_load_roundtrip(self):
        buf = ConversationBuffer()
        msgs = [
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi!"),
        ]
        buf.save(msgs)
        loaded = buf.load()
        assert len(loaded) == 2
        assert loaded[0].content == "Hello"

    def test_load_returns_a_copy(self):
        """Mutating the returned list must not affect the buffer."""
        buf = ConversationBuffer()
        msgs = [Message(role="user", content="A")]
        buf.save(msgs)
        result = buf.load()
        result.append(Message(role="user", content="B"))
        assert len(buf.load()) == 1

    def test_clear_empties_buffer(self):
        buf = ConversationBuffer()
        buf.save([Message(role="user", content="hi")])
        buf.clear()
        assert buf.load() == []

    def test_add_single_message(self):
        buf = ConversationBuffer()
        buf.add(Message(role="user", content="first"))
        buf.add(Message(role="assistant", content="second"))
        assert len(buf) == 2

    def test_overwrite_on_save(self):
        buf = ConversationBuffer()
        buf.save([Message(role="user", content="A")])
        buf.save([Message(role="user", content="B")])
        assert buf.load()[0].content == "B"


# ---------------------------------------------------------------------------
# SlidingWindowMemory
# ---------------------------------------------------------------------------

class TestSlidingWindowMemory:
    def test_invalid_max_messages(self):
        with pytest.raises(ValueError):
            SlidingWindowMemory(max_messages=0)

    def test_keeps_last_n_messages(self):
        mem = SlidingWindowMemory(max_messages=3)
        msgs = [Message(role="user", content=str(i)) for i in range(10)]
        mem.save(msgs)
        loaded = mem.load()
        assert len(loaded) == 3
        assert loaded[-1].content == "9"

    def test_preserves_system_messages(self):
        mem = SlidingWindowMemory(max_messages=2, preserve_system=True)
        msgs = [
            Message(role="system", content="You are a helper."),
            Message(role="user", content="1"),
            Message(role="user", content="2"),
            Message(role="user", content="3"),
        ]
        mem.save(msgs)
        loaded = mem.load()
        # System always preserved; then last 2 non-system
        assert loaded[0].role == "system"
        assert len(loaded) == 3  # 1 system + 2 user
        assert loaded[-1].content == "3"

    def test_preserve_system_false(self):
        mem = SlidingWindowMemory(max_messages=2, preserve_system=False)
        msgs = [
            Message(role="system", content="sys"),
            Message(role="user", content="a"),
            Message(role="user", content="b"),
            Message(role="user", content="c"),
        ]
        mem.save(msgs)
        loaded = mem.load()
        assert len(loaded) == 2
        assert loaded[-1].content == "c"

    def test_clear(self):
        mem = SlidingWindowMemory(max_messages=5)
        mem.save([Message(role="user", content="hi")])
        mem.clear()
        assert mem.load() == []


# ---------------------------------------------------------------------------
# TokenWindowMemory
# ---------------------------------------------------------------------------

class TestTokenWindowMemory:
    def test_invalid_max_tokens(self):
        with pytest.raises(ValueError):
            TokenWindowMemory(max_tokens=0)

    def test_basic_save_and_load(self):
        mem = TokenWindowMemory(max_tokens=1000)
        msgs = [Message(role="user", content="Hello world")]
        mem.save(msgs)
        assert len(mem.load()) == 1

    def test_trims_when_over_budget(self):
        """Very small budget forces trimming of old messages."""
        mem = TokenWindowMemory(max_tokens=10)  # ~40 chars
        msgs = [
            Message(role="user", content="A" * 200),  # too big: ~50 tokens
            Message(role="user", content="B" * 20),   # ~5 tokens — should fit
        ]
        mem.save(msgs)
        loaded = mem.load()
        # The huge first message should be dropped; last one kept
        assert any(m.content.startswith("B") for m in loaded)

    def test_keeps_system_messages(self):
        """System messages are always preserved within budget."""
        mem = TokenWindowMemory(max_tokens=500)
        msgs = [
            Message(role="system", content="You are a helpful assistant."),
            Message(role="user", content="Hello"),
        ]
        mem.save(msgs)
        loaded = mem.load()
        assert loaded[0].role == "system"

    def test_estimated_tokens(self):
        mem = TokenWindowMemory(max_tokens=500)
        mem.save([Message(role="user", content="A" * 100)])
        # 100 chars / 4 = ~25 tokens
        assert mem.estimated_tokens() == 25

    def test_clear(self):
        mem = TokenWindowMemory(max_tokens=200)
        mem.save([Message(role="user", content="hello")])
        mem.clear()
        assert mem.load() == []


# ---------------------------------------------------------------------------
# Integration: memory + agent
# ---------------------------------------------------------------------------

class TestMemoryAgentIntegration:
    def test_memory_persists_across_runs(self):
        """Memory loaded for each run so agent sees prior context."""
        mem = ConversationBuffer()
        client = MockClient(
            responses=[
                '{"type": "final", "content": "Turn 1 answer"}',
                '{"type": "final", "content": "Turn 2 answer"}',
            ],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/m", tools=[], client=client, memory=mem)

        agent.run("Turn 1 question")
        agent.run("Turn 2 question")

        # After 2 turns, memory has 4 messages (2 user + 2 assistant)
        history = mem.load()
        assert len(history) == 4
        assert history[0].content == "Turn 1 question"
        assert history[1].content == "Turn 1 answer"

    def test_clear_memory_resets_history(self):
        mem = ConversationBuffer()
        client = MockClient(
            responses=['{"type": "final", "content": "ok"}'],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/m", tools=[], client=client, memory=mem)
        agent.run("test")
        assert len(mem) > 0

        agent.clear_memory()
        assert len(mem) == 0

    def test_agent_memory_property(self):
        mem = ConversationBuffer()
        client = MockClient(responses=[], native_tools=False)
        agent = UniversalAgent(model="mock/m", tools=[], client=client, memory=mem)
        assert agent.memory is mem

    @pytest.mark.asyncio
    async def test_memory_works_with_arun(self):
        """Memory is loaded and saved correctly in async mode."""
        mem = ConversationBuffer()
        client = MockClient(
            responses=[
                '{"type": "final", "content": "async answer 1"}',
                '{"type": "final", "content": "async answer 2"}',
            ],
            native_tools=False,
        )
        agent = UniversalAgent(model="mock/m", tools=[], client=client, memory=mem)

        await agent.arun("async q1")
        await agent.arun("async q2")

        history = mem.load()
        assert len(history) == 4
        assert history[0].content == "async q1"

    def test_sliding_window_memory_with_agent(self):
        """SlidingWindowMemory limits history length across agent runs."""
        mem = SlidingWindowMemory(max_messages=4)
        responses = [f'{{"type": "final", "content": "answer {i}"}}' for i in range(10)]
        client = MockClient(responses=responses, native_tools=False)
        agent = UniversalAgent(model="mock/m", tools=[], client=client, memory=mem)

        for i in range(6):
            client._responses = [f'{{"type": "final", "content": "answer {i}"}}']
            agent.run(f"question {i}")

        # Window of 4 means at most 4 non-system messages stored
        assert len(mem.load()) <= 4
