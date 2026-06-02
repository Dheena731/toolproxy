"""
Tool result caching for toolproxy.

Caching prevents redundant tool invocations when the same tool is called
with the same arguments multiple times during an agent run or across runs.

Built-in implementations:
    InMemoryToolCache  — TTL-based in-process dict cache (default).
    FileToolCache      — JSON-backed persistent cache that survives restarts.

Usage::

    from toolproxy import UniversalAgent, tool
    from toolproxy.cache import InMemoryToolCache

    @tool
    def search(query: str) -> str:
        \"\"\"Search the web.\"\"\"
        ...  # expensive HTTP call

    agent = UniversalAgent(
        model="openrouter/mistral-7b",
        tools=[search],
        cache=InMemoryToolCache(ttl=300),  # cache results for 5 minutes
    )

    # First call: tool is executed
    result = agent.run("Search for Python news")

    # Second call with same query: returned from cache instantly
    result = agent.run("Search for Python news")
"""
from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Cache key helper
# ---------------------------------------------------------------------------

def _make_cache_key(tool_name: str, arguments: Dict[str, Any]) -> str:
    """
    Produce a stable string key for a (tool_name, arguments) pair.

    Arguments are sorted before hashing so that key ordering does not affect
    cache lookups.
    """
    serialized = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class ToolCache(ABC):
    """
    Abstract base class for tool result caches.

    Subclasses must implement ``get``, ``set``, and ``clear``.
    """

    @abstractmethod
    def get(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[str]:
        """
        Return the cached result for *(tool_name, arguments)*, or ``None``
        if there is no valid cached entry.
        """

    @abstractmethod
    def set(self, tool_name: str, arguments: Dict[str, Any], result: str) -> None:
        """Store *result* under *(tool_name, arguments)*."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all cached entries."""

    def invalidate(self, tool_name: str, arguments: Dict[str, Any]) -> None:
        """
        Remove a specific cached entry.

        The default implementation calls ``clear`` — override for efficiency.
        """
        # Subclasses can override this to remove only the specific key.
        pass  # pragma: no cover

    def stats(self) -> Dict[str, int]:
        """
        Return basic hit/miss statistics since construction.

        Subclasses that track hits/misses should override this.
        """
        return {}


# ---------------------------------------------------------------------------
# InMemoryToolCache  — TTL-based dict
# ---------------------------------------------------------------------------

class InMemoryToolCache(ToolCache):
    """
    In-process tool result cache backed by a plain dictionary.

    Each entry expires after *ttl* seconds (default: 300 s = 5 minutes).
    A TTL of 0 or ``None`` means entries never expire.

    Parameters
    ----------
    ttl:
        Time-to-live in seconds. ``None`` or 0 means no expiry.
    max_size:
        Maximum number of entries to keep. When full, the oldest entry
        is evicted (LRU-lite: insertion-order eviction).
    """

    def __init__(self, ttl: Optional[float] = 300.0, max_size: int = 512) -> None:
        self._ttl = ttl
        self._max_size = max_size
        # key -> (result, expiry_time_or_None)
        self._store: Dict[str, Tuple[str, Optional[float]]] = {}
        self._hits = 0
        self._misses = 0

    def get(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[str]:
        key = _make_cache_key(tool_name, arguments)
        entry = self._store.get(key)
        if entry is None:
            self._misses += 1
            return None
        result, expires_at = entry
        if expires_at is not None and time.monotonic() > expires_at:
            # Expired — evict lazily
            del self._store[key]
            self._misses += 1
            return None
        self._hits += 1
        return result

    def set(self, tool_name: str, arguments: Dict[str, Any], result: str) -> None:
        key = _make_cache_key(tool_name, arguments)
        expires_at: Optional[float] = (
            time.monotonic() + self._ttl if (self._ttl and self._ttl > 0) else None
        )
        # Evict oldest entry if at capacity
        if len(self._store) >= self._max_size and key not in self._store:
            oldest_key = next(iter(self._store))
            del self._store[oldest_key]
        self._store[key] = (result, expires_at)

    def invalidate(self, tool_name: str, arguments: Dict[str, Any]) -> None:
        key = _make_cache_key(tool_name, arguments)
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()
        self._hits = 0
        self._misses = 0

    def stats(self) -> Dict[str, int]:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "size": len(self._store),
        }

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return (
            f"InMemoryToolCache(ttl={self._ttl}, size={len(self._store)}, "
            f"hits={self._hits}, misses={self._misses})"
        )


# ---------------------------------------------------------------------------
# FileToolCache  — JSON-backed persistent cache
# ---------------------------------------------------------------------------

class FileToolCache(ToolCache):
    """
    File-backed tool result cache that persists across process restarts.

    Results are stored as a JSON file on disk. Each entry records its
    expiry time; stale entries are purged on ``clear()`` or when first
    accessed.

    Parameters
    ----------
    path:
        Path to the JSON cache file. Created automatically if missing.
    ttl:
        Time-to-live in seconds. ``None`` or 0 means no expiry.
    """

    def __init__(self, path: str | Path, ttl: Optional[float] = 3600.0) -> None:
        self._path = Path(path)
        self._ttl = ttl
        self._hits = 0
        self._misses = 0

    # ------------------------------------------------------------------
    # Disk I/O helpers
    # ------------------------------------------------------------------

    def _load(self) -> Dict[str, Any]:
        """Load the cache dict from disk. Returns {} on any error."""
        try:
            if self._path.exists():
                return json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    def _save(self, data: Dict[str, Any]) -> None:
        """Write *data* to disk. Silently ignores write errors."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # ToolCache interface
    # ------------------------------------------------------------------

    def get(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[str]:
        key = _make_cache_key(tool_name, arguments)
        data = self._load()
        entry = data.get(key)
        if entry is None:
            self._misses += 1
            return None
        expires_at = entry.get("expires_at")
        if expires_at is not None and time.time() > expires_at:
            # Lazy eviction
            del data[key]
            self._save(data)
            self._misses += 1
            return None
        self._hits += 1
        return entry.get("result")

    def set(self, tool_name: str, arguments: Dict[str, Any], result: str) -> None:
        key = _make_cache_key(tool_name, arguments)
        data = self._load()
        expires_at: Optional[float] = (
            time.time() + self._ttl if (self._ttl and self._ttl > 0) else None
        )
        data[key] = {"result": result, "expires_at": expires_at, "tool": tool_name}
        self._save(data)

    def invalidate(self, tool_name: str, arguments: Dict[str, Any]) -> None:
        key = _make_cache_key(tool_name, arguments)
        data = self._load()
        if key in data:
            del data[key]
            self._save(data)

    def clear(self) -> None:
        """Delete all cached entries (removes the file)."""
        try:
            if self._path.exists():
                self._path.unlink()
        except Exception:
            pass
        self._hits = 0
        self._misses = 0

    def stats(self) -> Dict[str, int]:
        data = self._load()
        return {
            "hits": self._hits,
            "misses": self._misses,
            "size": len(data),
        }

    def __repr__(self) -> str:
        return f"FileToolCache(path={self._path!r}, ttl={self._ttl})"
