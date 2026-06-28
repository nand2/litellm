"""
Unit tests for the chat session id chainer hook.

Covers the core regression: multiple interaction ids belonging to the same chat
must collapse to one stable chat-level session_id, while distinct chats stay
distinct. Also covers the no-interaction-id no-op, compaction producing a
separate session id, the <userRequest> tag-based anchor (so boilerplate context
the agent prepends does not collapse distinct chats), concurrency safety, and
LRU eviction.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from litellm.caching.caching import DualCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks.chat_session_id_chainer import ChatSessionIdChainer


def _user_msg(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def _tagged_user_msg(prefix: str, query: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": f"{prefix}<userRequest>\n{query}\n</userRequest>",
    }


def _assistant_msg(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def _data(
    interaction_id: str,
    messages: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "litellm_session_id": interaction_id,
        "litellm_trace_id": interaction_id,
        "metadata": {
            "session_id": interaction_id,
            "trace_id": interaction_id,
        },
        "messages": messages,
    }


def _chat_id(data: dict[str, Any]) -> str:
    return str(data["litellm_session_id"])


@pytest.mark.asyncio
async def test_same_interaction_id_reuses_chat_session_id():
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    first = _data("inter-aaaaaaaa", [_user_msg("hello world")])
    second = _data(
        "inter-aaaaaaaa",
        [_user_msg("hello world"), _assistant_msg("hi"), _user_msg("again")],
    )

    await chainer.async_pre_call_hook(user_api_key_dict, cache, first, "completion")
    await chainer.async_pre_call_hook(user_api_key_dict, cache, second, "completion")

    assert _chat_id(first) == _chat_id(second)


@pytest.mark.asyncio
async def test_different_interaction_ids_same_first_user_message_chains():
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    first = _data("inter-aaaaaaaa", [_user_msg("fix the bug")])
    second = _data(
        "inter-bbbbbbbb",
        [_user_msg("fix the bug"), _assistant_msg("ok"), _user_msg("done?")],
    )

    await chainer.async_pre_call_hook(user_api_key_dict, cache, first, "completion")
    await chainer.async_pre_call_hook(user_api_key_dict, cache, second, "completion")

    assert _chat_id(first) == _chat_id(second)


@pytest.mark.asyncio
async def test_different_chats_get_different_chat_session_ids():
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    chat_a = _data("inter-aaaaaaaa", [_user_msg("write a poem")])
    chat_b = _data("inter-bbbbbbbb", [_user_msg("debug this code")])

    await chainer.async_pre_call_hook(user_api_key_dict, cache, chat_a, "completion")
    await chainer.async_pre_call_hook(user_api_key_dict, cache, chat_b, "completion")

    assert _chat_id(chat_a) != _chat_id(chat_b)


@pytest.mark.asyncio
async def test_no_interaction_id_is_noop():
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    data = {"messages": [_user_msg("hello")], "metadata": {}}

    result = await chainer.async_pre_call_hook(
        user_api_key_dict, cache, data, "completion"
    )

    assert result is None
    assert "litellm_session_id" not in data


@pytest.mark.asyncio
async def test_compaction_produces_separate_session_id():
    """When the agent compacts the conversation and the root user message changes,
    the chainer mints a new chat session id; the pre-compaction history is treated
    as a separate session."""
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    first = _data(
        "inter-aaaaaaaa",
        [
            _user_msg("original first message that gets compacted away"),
            _assistant_msg("response one"),
            _user_msg("follow up question"),
            _assistant_msg("the final answer to the follow up"),
        ],
    )
    second = _data(
        "inter-bbbbbbbb",
        [
            _user_msg("compacted summary replaces the original first message"),
            _assistant_msg("the final answer to the follow up"),
            _user_msg("next question"),
        ],
    )

    await chainer.async_pre_call_hook(user_api_key_dict, cache, first, "completion")
    await chainer.async_pre_call_hook(user_api_key_dict, cache, second, "completion")

    assert _chat_id(first) != _chat_id(second)


@pytest.mark.asyncio
async def test_concurrent_requests_same_interaction_id_consistent():
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    payloads = [
        _data("inter-aaaaaaaa", [_user_msg(f"turn {i}")])
        for i in range(20)
    ]

    await asyncio.gather(
        *(
            chainer.async_pre_call_hook(
                user_api_key_dict, cache, p, "completion"
            )
            for p in payloads
        )
    )

    ids = {_chat_id(p) for p in payloads}
    assert len(ids) == 1


@pytest.mark.asyncio
async def test_lru_eviction_drops_oldest_chat(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.hooks.chat_session_id_chainer._MAX_CHATS", 2
    )
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    first = _data("inter-aaaaaaaa", [_user_msg("first chat")])
    second = _data("inter-bbbbbbbb", [_user_msg("second chat")])
    third = _data("inter-cccccccc", [_user_msg("third chat")])

    await chainer.async_pre_call_hook(user_api_key_dict, cache, first, "completion")
    await chainer.async_pre_call_hook(user_api_key_dict, cache, second, "completion")
    await chainer.async_pre_call_hook(user_api_key_dict, cache, third, "completion")

    assert len(chainer._state.interaction_to_chat) == 2
    assert "inter-aaaaaaaa" not in chainer._state.interaction_to_chat


@pytest.mark.asyncio
async def test_overrides_all_session_fields():
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    data = _data("inter-aaaaaaaa", [_user_msg("hello")])

    await chainer.async_pre_call_hook(user_api_key_dict, cache, data, "completion")

    chat_id = _chat_id(data)
    assert data["litellm_trace_id"] == chat_id
    assert data["metadata"]["session_id"] == chat_id
    assert data["metadata"]["trace_id"] == chat_id


@pytest.mark.asyncio
async def test_multipart_content_normalized_for_anchor():
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    first = _data(
        "inter-aaaaaaaa",
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "multi part message"}],
            }
        ],
    )
    second = _data(
        "inter-bbbbbbbb",
        [_user_msg("multi part message"), _assistant_msg("reply")],
    )

    await chainer.async_pre_call_hook(user_api_key_dict, cache, first, "completion")
    await chainer.async_pre_call_hook(user_api_key_dict, cache, second, "completion")

    assert _chat_id(first) == _chat_id(second)


@pytest.mark.asyncio
async def test_boilerplate_prefix_does_not_collapse_distinct_chats():
    """The agent prepends the same environment/context block to every request's
    first user message and wraps the real query in <userRequest>. The chainer
    must anchor on the tagged query, not the boilerplate, so two chats that
    share the same boilerplate but have different queries stay distinct."""
    chainer = ChatSessionIdChainer()
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    boilerplate = (
        "<environment_info>The user's current OS is: Linux</environment_info>"
    )

    chat_a_turn1 = _data(
        "inter-aaaaaaaa",
        [
            _tagged_user_msg(boilerplate, "helooo"),
        ],
    )
    chat_a_turn2 = _data(
        "inter-bbbbbbbb",
        [
            _tagged_user_msg(boilerplate, "helooo"),
            _assistant_msg("hi"),
            _tagged_user_msg(boilerplate, "how are you?"),
        ],
    )
    chat_b_turn1 = _data(
        "inter-cccccccc",
        [
            _tagged_user_msg(boilerplate, "THis is a test"),
        ],
    )

    await chainer.async_pre_call_hook(
        user_api_key_dict, cache, chat_a_turn1, "completion"
    )
    await chainer.async_pre_call_hook(
        user_api_key_dict, cache, chat_a_turn2, "completion"
    )
    await chainer.async_pre_call_hook(
        user_api_key_dict, cache, chat_b_turn1, "completion"
    )

    assert _chat_id(chat_a_turn1) == _chat_id(chat_a_turn2)
    assert _chat_id(chat_a_turn1) != _chat_id(chat_b_turn1)


@pytest.mark.asyncio
async def test_custom_anchor_tag():
    chainer = ChatSessionIdChainer(anchor_tag="userQuery")
    cache = DualCache()
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test-key-1234")

    first = _data(
        "inter-aaaaaaaa",
        [
            {
                "role": "user",
                "content": "ctx<userQuery>real query</userQuery>",
            },
        ],
    )
    second = _data(
        "inter-bbbbbbbb",
        [
            {
                "role": "user",
                "content": "ctx<userQuery>real query</userQuery>",
            },
            _assistant_msg("reply"),
        ],
    )

    await chainer.async_pre_call_hook(user_api_key_dict, cache, first, "completion")
    await chainer.async_pre_call_hook(user_api_key_dict, cache, second, "completion")

    assert _chat_id(first) == _chat_id(second)
