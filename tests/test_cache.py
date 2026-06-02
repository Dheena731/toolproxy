"""
Tests for v0.4 ToolCache — InMemoryToolCache and FileToolCache.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from toolproxy.cache import (
    FileToolCache,
    InMemoryToolCache,
    ToolCache,
    _make_cache_key,
)


# ---------------------------------------------------------------------------
# _make_cache_key
# ---------------------------------------------------------------------------

class TestMakeCacheKey:
    def test_same_args_same_key(self):
        k1 = _make_cache_key("search", {"q": "AI"})
        k2 = _make_cache_key("search", {"q": "AI"})
        assert k1 == k2

    def test_different_tool_different_key(self):
        k1 = _make_cache_key("search", {"q": "AI"})
        k2 = _make_cache_key("other", {"q": "AI"})
        assert k1 != k2

    def test_different_args_different_key(self):
        k1 = _make_cache_key("search", {"q": "AI"})
        k2 = _make_cache_key("search", {"q": "ML"})
        assert k1 != k2

    def test_arg_order_doesnt_matter(self):
        """Arguments should be sorted before hashing."""
        k1 = _make_cache_key("fn", {"b": 2, "a": 1})
        k2 = _make_cache_key("fn", {"a": 1, "b": 2})
        assert k1 == k2

    def test_returns_hex_string(self):
        key = _make_cache_key("t", {})
        assert isinstance(key, str)
        assert len(key) == 64  # SHA-256 hex digest


# ---------------------------------------------------------------------------
# InMemoryToolCache
# ---------------------------------------------------------------------------

class TestInMemoryToolCache:
    def _cache(self, **kwargs) -> InMemoryToolCache:
        return InMemoryToolCache(**kwargs)

    def test_miss_returns_none(self):
        cache = self._cache()
        assert cache.get("search", {"q": "AI"}) is None

    def test_set_then_get_returns_result(self):
        cache = self._cache()
        cache.set("search", {"q": "AI"}, "result_text")
        assert cache.get("search", {"q": "AI"}) == "result_text"

    def test_hit_does_not_return_wrong_tool(self):
        cache = self._cache()
        cache.set("search", {"q": "AI"}, "result_text")
        assert cache.get("other_tool", {"q": "AI"}) is None

    def test_hit_does_not_return_wrong_args(self):
        cache = self._cache()
        cache.set("search", {"q": "AI"}, "result_text")
        assert cache.get("search", {"q": "ML"}) is None

    def test_clear_empties_cache(self):
        cache = self._cache()
        cache.set("search", {"q": "AI"}, "r")
        cache.clear()
        assert cache.get("search", {"q": "AI"}) is None
        assert len(cache) == 0

    def test_stats_tracks_hits_and_misses(self):
        cache = self._cache()
        cache.get("x", {})          # miss
        cache.set("x", {}, "v")
        cache.get("x", {})          # hit
        cache.get("x", {})          # hit
        stats = cache.stats()
        assert stats["hits"] == 2
        assert stats["misses"] == 1
        assert stats["size"] == 1

    def test_ttl_expiry(self):
        """Entries expire after TTL seconds."""
        cache = self._cache(ttl=0.05)  # 50 ms
        cache.set("t", {}, "v")
        assert cache.get("t", {}) == "v"  # hit before expiry
        time.sleep(0.1)
        assert cache.get("t", {}) is None  # miss after expiry

    def test_no_expiry_when_ttl_none(self):
        cache = self._cache(ttl=None)
        cache.set("t", {}, "v")
        assert cache.get("t", {}) == "v"

    def test_max_size_evicts_oldest(self):
        cache = self._cache(ttl=None, max_size=2)
        cache.set("a", {}, "1")
        cache.set("b", {}, "2")
        cache.set("c", {}, "3")  # should evict "a"
        assert len(cache) == 2
        assert cache.get("a", {}) is None
        assert cache.get("b", {}) == "2"
        assert cache.get("c", {}) == "3"

    def test_invalidate_removes_single_entry(self):
        cache = self._cache(ttl=None)
        cache.set("a", {}, "v1")
        cache.set("b", {}, "v2")
        cache.invalidate("a", {})
        assert cache.get("a", {}) is None
        assert cache.get("b", {}) == "v2"

    def test_repr_contains_stats(self):
        cache = self._cache(ttl=60)
        r = repr(cache)
        assert "InMemoryToolCache" in r
        assert "ttl=60" in r

    def test_overwrite_existing_key(self):
        cache = self._cache(ttl=None)
        cache.set("t", {}, "v1")
        cache.set("t", {}, "v2")  # overwrite
        assert cache.get("t", {}) == "v2"
        assert len(cache) == 1


# ---------------------------------------------------------------------------
# FileToolCache
# ---------------------------------------------------------------------------

class TestFileToolCache:
    def _cache(self, tmp_path: Path, **kwargs) -> FileToolCache:
        return FileToolCache(path=tmp_path / "tool_cache.json", **kwargs)

    def test_miss_returns_none(self, tmp_path):
        cache = self._cache(tmp_path)
        assert cache.get("search", {"q": "AI"}) is None

    def test_set_then_get_returns_result(self, tmp_path):
        cache = self._cache(tmp_path)
        cache.set("search", {"q": "AI"}, "result_text")
        assert cache.get("search", {"q": "AI"}) == "result_text"

    def test_persists_across_instances(self, tmp_path):
        """A new FileToolCache pointing to the same file sees existing entries."""
        path = tmp_path / "cache.json"
        c1 = FileToolCache(path=path, ttl=None)
        c1.set("t", {"x": 1}, "hello")

        c2 = FileToolCache(path=path, ttl=None)
        assert c2.get("t", {"x": 1}) == "hello"

    def test_clear_removes_file(self, tmp_path):
        cache = self._cache(tmp_path, ttl=None)
        cache.set("t", {}, "v")
        cache.clear()
        assert cache.get("t", {}) is None

    def test_ttl_expiry(self, tmp_path):
        cache = self._cache(tmp_path, ttl=0.05)
        cache.set("t", {}, "v")
        assert cache.get("t", {}) == "v"
        time.sleep(0.1)
        assert cache.get("t", {}) is None

    def test_stats_size(self, tmp_path):
        cache = self._cache(tmp_path, ttl=None)
        cache.set("a", {}, "1")
        cache.set("b", {}, "2")
        stats = cache.stats()
        assert stats["size"] == 2

    def test_invalidate(self, tmp_path):
        cache = self._cache(tmp_path, ttl=None)
        cache.set("a", {}, "v1")
        cache.set("b", {}, "v2")
        cache.invalidate("a", {})
        assert cache.get("a", {}) is None
        assert cache.get("b", {}) == "v2"

    def test_repr(self, tmp_path):
        cache = self._cache(tmp_path)
        assert "FileToolCache" in repr(cache)

    def test_corrupt_file_returns_miss(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("not valid json")
        cache = FileToolCache(path=path)
        assert cache.get("t", {}) is None


# ---------------------------------------------------------------------------
# Cache integration with Executor
# ---------------------------------------------------------------------------

class TestCacheWithExecutor:
    def test_executor_uses_cache_on_hit(self):
        """Executor should return cached result without calling the tool."""
        from unittest.mock import MagicMock
        from toolproxy.executor import Executor
        from toolproxy.schemas import ToolCall
        from toolproxy.tools import ToolRegistry, tool

        call_count = 0

        @tool
        def expensive(x: int) -> str:
            """Expensive tool."""
            nonlocal call_count
            call_count += 1
            return f"result_{x}"

        registry = ToolRegistry()
        registry.register(expensive)
        cache = InMemoryToolCache(ttl=None)
        executor = Executor(registry=registry, cache=cache)

        tc = ToolCall(tool_name="expensive", arguments={"x": 42})

        # First call — tool is executed
        r1 = executor.execute(tc)
        assert r1.output == "result_42"
        assert call_count == 1

        # Second call — returned from cache
        r2 = executor.execute(tc)
        assert r2.output == "result_42"
        assert call_count == 1  # tool was NOT called again

    def test_executor_cache_miss_on_different_args(self):
        from toolproxy.executor import Executor
        from toolproxy.schemas import ToolCall
        from toolproxy.tools import ToolRegistry, tool

        @tool
        def double(n: int) -> str:
            """Double n."""
            return str(n * 2)

        registry = ToolRegistry()
        registry.register(double)
        cache = InMemoryToolCache(ttl=None)
        executor = Executor(registry=registry, cache=cache)

        r1 = executor.execute(ToolCall(tool_name="double", arguments={"n": 3}))
        r2 = executor.execute(ToolCall(tool_name="double", arguments={"n": 4}))
        assert r1.output == "6"
        assert r2.output == "8"

    @pytest.mark.asyncio
    async def test_async_executor_uses_cache(self):
        from toolproxy.executor import Executor
        from toolproxy.schemas import ToolCall
        from toolproxy.tools import ToolRegistry, tool

        call_count = 0

        @tool
        def ping(msg: str) -> str:
            """Ping."""
            nonlocal call_count
            call_count += 1
            return f"pong:{msg}"

        registry = ToolRegistry()
        registry.register(ping)
        cache = InMemoryToolCache(ttl=None)
        executor = Executor(registry=registry, cache=cache)

        tc = ToolCall(tool_name="ping", arguments={"msg": "hello"})
        r1 = await executor.aexecute(tc)
        r2 = await executor.aexecute(tc)
        assert r1.output == "pong:hello"
        assert r2.output == "pong:hello"
        assert call_count == 1

    def test_error_results_not_cached(self):
        """Failed tool calls should not be stored in the cache."""
        from toolproxy.executor import Executor
        from toolproxy.schemas import ToolCall
        from toolproxy.tools import ToolRegistry, tool

        @tool
        def broken(x: int) -> str:
            """Always fails."""
            raise RuntimeError("oops")

        registry = ToolRegistry()
        registry.register(broken)
        cache = InMemoryToolCache(ttl=None)
        executor = Executor(registry=registry, cache=cache)

        tc = ToolCall(tool_name="broken", arguments={"x": 1})
        result = executor.execute(tc)
        assert not result.success
        # Cache should be empty
        assert cache.get("broken", {"x": 1}) is None
