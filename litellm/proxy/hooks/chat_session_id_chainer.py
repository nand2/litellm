"""
Chat session id chainer for LiteLLM Proxy.

Some coding agents rotate a per-interaction id (sent via the header configured
through ``general_settings.session_id_header_name``) instead of emitting a stable
chat session id. Each interaction maps to one ``session_id`` in the spend logs,
so a single chat ends up fragmented across many session ids.

This hook chains those interaction ids into one stable chat-level session id by
matching the first user message of each request. Two interactions whose first
user message matches are treated as the same chat. When the agent compacts the
conversation and the root user message changes, a new chat session id is minted
on purpose (the pre-compaction history is considered a separate session).

It runs in ``async_pre_call_hook`` and overwrites the session fields on ``data``
so the existing logging pipeline persists the chat id to
``LiteLLM_SpendLogs.session_id``.

State is in-memory and per-process; it is lost on restart.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Tuple

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid4
from litellm.integrations.custom_logger import CustomLogger

if TYPE_CHECKING:
    from litellm import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.utils import CallTypesLiteral


_MAX_CHATS = 1000
_ANCHOR_TRUNCATE_CHARS = 1024
_DEFAULT_ANCHOR_TAG = "userRequest"


def _normalize_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        text = content.get("text")
        if isinstance(text, str):
            return text
        return ""
    if isinstance(content, Sequence):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return ""


def _message_text(message: Any) -> str:
    if not isinstance(message, Mapping):
        return ""
    return _normalize_content(message.get("content"))


def _extract_tag(text: str, tag: str) -> Optional[str]:
    if not text or not tag:
        return None
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"
    start = text.find(open_tag)
    if start == -1:
        return None
    start += len(open_tag)
    end = text.find(close_tag, start)
    if end == -1:
        return None
    inner = text[start:end].strip()
    return inner or None


def _first_user_query(
    messages: Sequence[Any], anchor_tag: str
) -> Optional[str]:
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        text = _message_text(message)
        if not text:
            continue
        tagged = _extract_tag(text, anchor_tag) if anchor_tag else None
        if tagged:
            return tagged
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        text = _message_text(message)
        if text.strip():
            return text.strip()
    return None


def _anchor(
    messages: Sequence[Any], anchor_tag: str
) -> Optional[str]:
    first_user = _first_user_query(messages, anchor_tag)
    if not first_user:
        return None
    normalized = first_user.strip()[:_ANCHOR_TRUNCATE_CHARS]
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


@dataclass(slots=True)
class _ChatEntry:
    chat_session_id: str
    anchor: Optional[str]


@dataclass(slots=True)
class _ChatSessionState:
    interaction_to_chat: "OrderedDict[str, _ChatEntry]" = None  # type: ignore[assignment]
    anchor_to_chat: "OrderedDict[str, str]" = None  # type: ignore[assignment]
    lock: asyncio.Lock = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.interaction_to_chat = OrderedDict()
        self.anchor_to_chat = OrderedDict()
        self.lock = asyncio.Lock()

    def _evict_if_needed(self) -> None:
        while len(self.interaction_to_chat) > _MAX_CHATS:
            interaction_id, entry = self.interaction_to_chat.popitem(last=False)
            if entry.anchor is not None:
                self.anchor_to_chat.pop(entry.anchor, None)

    def lookup_interaction(self, interaction_id: str) -> Optional[_ChatEntry]:
        entry = self.interaction_to_chat.get(interaction_id)
        if entry is not None:
            self.interaction_to_chat.move_to_end(interaction_id)
        return entry

    def lookup_anchor(self, anchor: str) -> Optional[str]:
        chat_id = self.anchor_to_chat.get(anchor)
        if chat_id is not None:
            self.anchor_to_chat.move_to_end(anchor)
        return chat_id

    def record(
        self,
        interaction_id: str,
        chat_session_id: str,
        anchor: Optional[str],
    ) -> None:
        entry = _ChatEntry(chat_session_id=chat_session_id, anchor=anchor)
        self.interaction_to_chat[interaction_id] = entry
        self.interaction_to_chat.move_to_end(interaction_id)
        if anchor is not None:
            self.anchor_to_chat[anchor] = chat_session_id
            self.anchor_to_chat.move_to_end(anchor)
        self._evict_if_needed()


class ChatSessionIdChainer(CustomLogger):
    """Chains per-interaction session ids into one stable chat-level session id."""

    def __init__(self, anchor_tag: str = _DEFAULT_ANCHOR_TAG) -> None:
        super().__init__()
        self._anchor_tag = anchor_tag or _DEFAULT_ANCHOR_TAG
        self._state = _ChatSessionState()

    @staticmethod
    def _resolve_interaction_id(data: Mapping[str, Any]) -> Optional[str]:
        candidate = data.get("litellm_session_id")
        if isinstance(candidate, str) and candidate:
            return candidate
        candidate = data.get("litellm_trace_id")
        if isinstance(candidate, str) and candidate:
            return candidate
        metadata = data.get("metadata")
        if isinstance(metadata, Mapping):
            candidate = metadata.get("session_id")
            if isinstance(candidate, str) and candidate:
                return candidate
            candidate = metadata.get("trace_id")
            if isinstance(candidate, str) and candidate:
                return candidate
        return None

    @staticmethod
    def _resolve_messages(data: Mapping[str, Any]) -> Tuple[Any, ...]:
        messages = data.get("messages")
        if isinstance(messages, Sequence):
            return tuple(messages)
        return ()

    def _apply_session_id(
        self, data: dict, chat_session_id: str
    ) -> None:
        data["litellm_session_id"] = chat_session_id
        data["litellm_trace_id"] = chat_session_id
        metadata = data.get("metadata")
        if isinstance(metadata, dict):
            metadata["session_id"] = chat_session_id
            metadata["trace_id"] = chat_session_id

    async def async_pre_call_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        cache: "DualCache",
        data: dict,
        call_type: "CallTypesLiteral",
    ) -> Optional[dict]:
        if not isinstance(data, dict):
            return None
        interaction_id = self._resolve_interaction_id(data)
        if not interaction_id:
            return None
        messages = self._resolve_messages(data)
        anchor = _anchor(messages, self._anchor_tag)

        async with self._state.lock:
            entry = self._state.lookup_interaction(interaction_id)
            if entry is not None:
                chat_session_id = entry.chat_session_id
            else:
                chat_session_id: Optional[str] = None
                if anchor is not None:
                    chat_session_id = self._state.lookup_anchor(anchor)
                if chat_session_id is None:
                    chat_session_id = str(uuid4())
                self._state.record(
                    interaction_id=interaction_id,
                    chat_session_id=chat_session_id,
                    anchor=anchor,
                )

        self._apply_session_id(data, chat_session_id)
        verbose_proxy_logger.debug(
            "chat_session_id_chainer: interaction=%s -> chat_session_id=%s",
            interaction_id,
            chat_session_id,
        )
        return data
