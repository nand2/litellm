from __future__ import annotations

import copy
from typing import Any, Iterable, List, Optional

from litellm.proxy.reasoning_content_cache import (
    ReasoningContentCache,
    get_default_reasoning_content_cache,
)


def _extract_existing_reasoning_content(message: Any) -> Optional[str]:
    """Return ``reasoning_content`` on the message, handling the LiteLLM
    convention that the attribute is deleted when it is ``None``.
    """
    if isinstance(message, dict):
        value = message.get("reasoning_content")
        if isinstance(value, str) and value:
            return value
        return None
    return getattr(message, "reasoning_content", None)


def _is_assistant_message(message: Any) -> bool:
    if isinstance(message, dict):
        return message.get("role") == "assistant"
    return getattr(message, "role", None) == "assistant"


def _set_reasoning_content(message: Any, value: str) -> None:
    if isinstance(message, dict):
        message["reasoning_content"] = value
        return
    try:
        message.reasoning_content = value  # type: ignore[attr-defined]
    except AttributeError:
        pass


def inject_missing_reasoning_content(
    messages: Optional[Iterable[Any]],
    session_id: Optional[str],
    model_name: Optional[str],
    cache: Optional[ReasoningContentCache] = None,
) -> Optional[List[Any]]:
    """Backfill ``reasoning_content`` on assistant messages that lack it,
    consuming entries from ``cache`` in arrival order.

    Returns a new list of messages. The original list is not mutated. If
    ``session_id`` or ``model_name`` is missing, or the messages argument is
    None, returns the original reference unchanged (the caller may still
    compare by identity to short-circuit).
    """
    if not session_id or not model_name or messages is None:
        return None  # type: ignore[return-value]

    # Deep copy so we don't mutate the caller's list or any nested message
    # dicts that the upstream provider also holds references to.
    materialised: List[Any] = [copy.deepcopy(m) for m in messages]
    if not materialised:
        return materialised

    active_cache = cache or get_default_reasoning_content_cache()
    patched = False
    for index, message in enumerate(materialised):
        if not _is_assistant_message(message):
            continue
        if _extract_existing_reasoning_content(message) is not None:
            continue
        # consume_next pops the earliest entry, so the cache entry matches the
        # position of the assistant message that produced it on the wire.
        entry = active_cache.consume_next(session_id, model_name)
        if entry is None:
            continue
        _set_reasoning_content(materialised[index], entry.reasoning_content)
        patched = True

    return materialised if patched else materialised


def resolve_session_id(data: dict) -> Optional[str]:
    """Best-effort extraction of the session id from proxy request data.

    Mirrors the priority order used elsewhere in the proxy: top-level
    ``litellm_session_id`` wins, falling back to ``metadata.session_id`` and
    ``litellm_metadata.session_id``.
    """
    top_level = data.get("litellm_session_id")
    if top_level:
        return str(top_level)
    metadata = data.get("metadata") or {}
    candidate = metadata.get("session_id")
    if candidate:
        return str(candidate)
    litellm_metadata = data.get("litellm_metadata") or {}
    candidate = litellm_metadata.get("session_id")
    if candidate:
        return str(candidate)
    return None


def model_has_inject_reasoning_content_flag(
    model_list: Optional[List[dict]], model_name: Optional[str]
) -> bool:
    """Look up whether ``model_info.inject_reasoning_content`` is set for the
    first matching model_name in the proxy's ``model_list`` config.

    Only OpenAI-compatible deployments are eligible (the ``model`` field
    starts with ``openai/``).
    """
    if not model_list or not model_name:
        return False
    for entry in model_list:
        if not isinstance(entry, dict):
            continue
        if entry.get("model_name") != model_name:
            continue
        litellm_params = entry.get("litellm_params") or {}
        upstream_model = litellm_params.get("model")
        if not (isinstance(upstream_model, str) and upstream_model.startswith("openai/")):
            return False
        model_info = entry.get("model_info") or {}
        return bool(model_info.get("inject_reasoning_content"))
    return False