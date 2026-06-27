from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional


_DEFAULT_MAX_SESSIONS = 1024
_ENV_MAX_SESSIONS = "LITELLM_REASONING_CACHE_SIZE"


@dataclass(frozen=True, slots=True)
class CachedReasoningEntry:
    position: int
    reasoning_content: str


class ReasoningContentCache:
    """Per-process LRU cache mapping (session_id, model) to ordered reasoning_content values.

    Used by the ``inject_reasoning_content`` proxy feature to backfill
    ``reasoning_content`` on assistant messages that the client failed to
    forward from a prior turn (e.g., the GitHub Copilot coding agent).

    Storage is in-memory only; on proxy restart the cache is empty. Concurrent
    access is serialized via a single reentrant lock.
    """

    def __init__(self, max_sessions: Optional[int] = None) -> None:
        if max_sessions is None:
            env_value = os.environ.get(_ENV_MAX_SESSIONS)
            if env_value and env_value.isdigit():
                max_sessions = int(env_value)
            else:
                max_sessions = _DEFAULT_MAX_SESSIONS
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self._max_sessions: int = max_sessions
        self._entries: "OrderedDict[tuple[str, str], List[CachedReasoningEntry]]" = (
            OrderedDict()
        )
        self._position_counter: Dict[tuple[str, str], int] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _key(session_id: str, model: str) -> tuple[str, str]:
        return (session_id, model)

    def append(
        self, session_id: str, model: str, reasoning_content: str
    ) -> CachedReasoningEntry:
        key = self._key(session_id, model)
        with self._lock:
            entry_list = self._entries.get(key)
            if entry_list is None:
                entry_list = []
                self._entries[key] = entry_list
            position = self._position_counter.get(key, 0)
            entry = CachedReasoningEntry(
                position=position, reasoning_content=reasoning_content
            )
            entry_list.append(entry)
            self._position_counter[key] = position + 1
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_sessions:
                self._entries.popitem(last=False)
            return entry

    def get(self, session_id: str, model: str) -> List[CachedReasoningEntry]:
        key = self._key(session_id, model)
        with self._lock:
            entry_list = self._entries.get(key)
            if entry_list is None:
                return []
            return list(entry_list)

    def consume_next(
        self, session_id: str, model: str
    ) -> Optional[CachedReasoningEntry]:
        """Pop and return the earliest entry, or None if the list is empty."""
        key = self._key(session_id, model)
        with self._lock:
            entry_list = self._entries.get(key)
            if not entry_list:
                return None
            entry = entry_list.pop(0)
            if not entry_list:
                self._entries.pop(key, None)
                self._position_counter.pop(key, None)
            else:
                self._entries.move_to_end(key)
            return entry

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._position_counter.clear()


_default_cache: Optional[ReasoningContentCache] = None
_default_cache_lock = threading.Lock()


def get_default_reasoning_content_cache() -> ReasoningContentCache:
    global _default_cache
    with _default_cache_lock:
        if _default_cache is None:
            _default_cache = ReasoningContentCache()
        return _default_cache