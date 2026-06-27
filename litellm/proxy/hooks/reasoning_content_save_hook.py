from __future__ import annotations

from typing import Any, Iterable, Optional

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import get_litellm_metadata_from_kwargs
from litellm.proxy.reasoning_content_cache import (
    ReasoningContentCache,
    get_default_reasoning_content_cache,
)


def _resolve_session_id(kwargs: dict) -> Optional[str]:
    """Best-effort session id lookup from kwargs / litellm_params.metadata."""
    direct = kwargs.get("litellm_session_id")
    if direct:
        return str(direct)
    litellm_params = kwargs.get("litellm_params") or {}
    candidate = litellm_params.get("litellm_session_id")
    if candidate:
        return str(candidate)
    metadata = get_litellm_metadata_from_kwargs(kwargs) or {}
    candidate = metadata.get("session_id") or metadata.get("trace_id")
    if candidate:
        return str(candidate)
    return None


def _resolve_model_name(kwargs: dict) -> Optional[str]:
    """Return the deployment model name so it matches the value the proxy
    looks up against ``model_list`` on subsequent turns.
    """
    model = kwargs.get("model")
    if isinstance(model, str) and model:
        return model
    return None


def _iter_choices(response_obj: Any) -> Iterable[Any]:
    if isinstance(response_obj, dict):
        choices = response_obj.get("choices")
    else:
        choices = getattr(response_obj, "choices", None)
    if not choices:
        return ()
    return choices


def _extract_reasoning_content(choice: Any) -> Optional[str]:
    if isinstance(choice, dict):
        message = choice.get("message")
        if isinstance(message, dict):
            value = message.get("reasoning_content")
            return value if isinstance(value, str) and value else None
        return None
    message = getattr(choice, "message", None)
    if message is None:
        return None
    return getattr(message, "reasoning_content", None)


class ReasoningContentSaveHook(CustomLogger):
    """CustomLogger that caches per-session ``reasoning_content`` after each
    successful LLM response so the proxy can backfill it on later turns.

    Registered globally via ``litellm.logging_callback_manager`` in
    ``ProxyLogging._init_litellm_callbacks``. ``async_log_success_event``
    fires once per request for non-streaming, and once per stream when the
    upstream ``CustomStreamWrapper`` finishes assembling the response.
    """

    def __init__(self, cache: Optional[ReasoningContentCache] = None) -> None:
        super().__init__()
        self._cache = cache or get_default_reasoning_content_cache()

    async def async_log_success_event(
        self, kwargs, response_obj, start_time, end_time
    ) -> None:
        try:
            session_id = _resolve_session_id(kwargs)
            if not session_id:
                return
            model_name = _resolve_model_name(kwargs)
            if not model_name:
                return
            for choice in _iter_choices(response_obj):
                reasoning_content = _extract_reasoning_content(choice)
                if not reasoning_content:
                    continue
                self._cache.append(session_id, model_name, reasoning_content)
        except Exception:
            verbose_proxy_logger.exception(
                "ReasoningContentSaveHook failed; reasoning_content will not "
                "be available for injection on subsequent turns."
            )