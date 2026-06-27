from __future__ import annotations

from types import SimpleNamespace

import pytest

from litellm.proxy.hooks.reasoning_content_save_hook import (
    ReasoningContentSaveHook,
    _extract_reasoning_content,
    _resolve_model_name,
    _resolve_session_id,
)
from litellm.proxy.reasoning_content_cache import (
    ReasoningContentCache,
    get_default_reasoning_content_cache,
)
from litellm.proxy.reasoning_content_injection import (
    inject_missing_reasoning_content,
    model_has_inject_reasoning_content_flag,
    resolve_session_id,
)


@pytest.fixture(autouse=True)
def _reset_default_cache():
    cache = get_default_reasoning_content_cache()
    cache.clear()
    yield
    cache.clear()


def test_cache_append_and_get_preserves_order():
    cache = ReasoningContentCache(max_sessions=8)
    cache.append("sess-a", "openai/foo", "first thought")
    cache.append("sess-a", "openai/foo", "second thought")

    entries = cache.get("sess-a", "openai/foo")

    assert [e.reasoning_content for e in entries] == ["first thought", "second thought"]
    assert [e.position for e in entries] == [0, 1]


def test_cache_get_returns_all_entries_in_insertion_order():
    cache = ReasoningContentCache(max_sessions=8)
    cache.append("sess-a", "openai/foo", "first thought")
    cache.append("sess-a", "openai/foo", "second thought")

    entries = cache.get("sess-a", "openai/foo")
    assert [e.reasoning_content for e in entries] == ["first thought", "second thought"]
    # get() must be non-destructive so concurrent inject calls see the same data.
    entries_again = cache.get("sess-a", "openai/foo")
    assert [e.reasoning_content for e in entries_again] == ["first thought", "second thought"]


def test_cache_separates_sessions_and_models():
    cache = ReasoningContentCache(max_sessions=8)
    cache.append("sess-a", "openai/foo", "a-foo")
    cache.append("sess-b", "openai/foo", "b-foo")
    cache.append("sess-a", "openai/bar", "a-bar")

    assert [e.reasoning_content for e in cache.get("sess-a", "openai/foo")] == ["a-foo"]
    assert [e.reasoning_content for e in cache.get("sess-b", "openai/foo")] == ["b-foo"]
    assert [e.reasoning_content for e in cache.get("sess-a", "openai/bar")] == ["a-bar"]


def test_cache_lru_eviction_drops_oldest_session(monkeypatch):
    cache = ReasoningContentCache(max_sessions=2)
    cache.append("sess-a", "openai/foo", "a")
    cache.append("sess-b", "openai/foo", "b")
    # Touch sess-a so sess-b is now the oldest.
    cache.get("sess-a", "openai/foo")
    cache.append("sess-c", "openai/foo", "c")

    assert cache.get("sess-a", "openai/foo") == []
    assert [e.reasoning_content for e in cache.get("sess-b", "openai/foo")] == ["b"]
    assert [e.reasoning_content for e in cache.get("sess-c", "openai/foo")] == ["c"]


def test_cache_max_sessions_from_env(monkeypatch):
    monkeypatch.setenv("LITELLM_REASONING_CACHE_SIZE", "3")
    cache = ReasoningContentCache()
    for i in range(4):
        cache.append(f"sess-{i}", "openai/foo", f"thought-{i}")
    assert cache.get("sess-0", "openai/foo") == []


def test_cache_rejects_non_positive_size():
    with pytest.raises(ValueError):
        ReasoningContentCache(max_sessions=0)


def test_inject_returns_none_when_session_or_model_missing():
    messages = [{"role": "assistant", "content": "ok"}]

    assert inject_missing_reasoning_content(messages, None, "openai/foo") is None
    assert inject_missing_reasoning_content(messages, "sess-a", None) is None
    assert inject_missing_reasoning_content(None, "sess-a", "openai/foo") is None


def test_inject_patches_assistant_messages_dicts():
    cache = ReasoningContentCache(max_sessions=8)
    cache.append("sess-a", "openai/foo", "first thought")
    cache.append("sess-a", "openai/foo", "second thought")

    messages = [
        {"role": "user", "content": "Think of two numbers."},
        {"role": "assistant", "content": "First number is 1."},
        {"role": "user", "content": "Now the second?"},
        {"role": "assistant", "content": "Second number is 2."},
    ]
    result = inject_missing_reasoning_content(messages, "sess-a", "openai/foo", cache)

    assert result is not None
    assert result[1]["reasoning_content"] == "first thought"
    assert result[3]["reasoning_content"] == "second thought"
    # Original list is untouched.
    assert "reasoning_content" not in messages[1]


def test_inject_skips_assistant_messages_with_existing_reasoning_content():
    cache = ReasoningContentCache(max_sessions=8)
    cache.append("sess-a", "openai/foo", "should stay cached")

    messages = [
        {"role": "assistant", "content": "hi", "reasoning_content": "client kept this"},
    ]
    result = inject_missing_reasoning_content(messages, "sess-a", "openai/foo", cache)

    assert result is not None
    assert result[0]["reasoning_content"] == "client kept this"
    # The cached entry is still there; inject is non-destructive and the
    # client's value takes precedence for this turn.
    assert [e.reasoning_content for e in cache.get("sess-a", "openai/foo")] == [
        "should stay cached"
    ]


def test_inject_with_no_cached_entries_is_noop():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]
    result = inject_missing_reasoning_content(messages, "sess-a", "openai/foo")
    assert result is not None
    assert result == messages
    assert "reasoning_content" not in result[1]


def test_inject_works_with_pydantic_message_objects():
    from litellm.types.utils import Message

    cache = ReasoningContentCache(max_sessions=8)
    cache.append("sess-a", "openai/foo", "thought")

    msg = Message(content="hi", role="assistant")
    assert getattr(msg, "reasoning_content", None) is None

    result = inject_missing_reasoning_content([msg], "sess-a", "openai/foo", cache)

    assert result is not None
    assert getattr(result[0], "reasoning_content", None) == "thought"


def test_resolve_session_id_priority_order():
    assert resolve_session_id({"litellm_session_id": "top"}) == "top"
    assert resolve_session_id({"metadata": {"session_id": "meta"}}) == "meta"
    assert resolve_session_id({"litellm_metadata": {"session_id": "lm"}}) == "lm"
    assert resolve_session_id({}) is None


def test_model_has_inject_flag_only_for_openai_provider():
    model_list = [
        {
            "model_name": "qwen",
            "litellm_params": {"model": "openai/Qwen"},
            "model_info": {"inject_reasoning_content": True},
        },
        {
            "model_name": "claude",
            "litellm_params": {"model": "anthropic/claude"},
            "model_info": {"inject_reasoning_content": True},
        },
    ]
    assert model_has_inject_reasoning_content_flag(model_list, "qwen") is True
    assert model_has_inject_reasoning_content_flag(model_list, "claude") is False
    assert model_has_inject_reasoning_content_flag(model_list, "unknown") is False
    assert model_has_inject_reasoning_content_flag(None, "qwen") is False


def test_model_has_inject_flag_requires_true_value():
    model_list = [
        {
            "model_name": "qwen",
            "litellm_params": {"model": "openai/Qwen"},
            "model_info": {"inject_reasoning_content": False},
        }
    ]
    assert model_has_inject_reasoning_content_flag(model_list, "qwen") is False


@pytest.mark.asyncio
async def test_save_hook_caches_reasoning_content():
    cache = ReasoningContentCache(max_sessions=8)
    hook = ReasoningContentSaveHook(cache=cache)

    kwargs = {
        "model": "openai/Qwen",
        "litellm_session_id": "sess-a",
    }
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(reasoning_content="thought-1", content="answer")),
            SimpleNamespace(message=SimpleNamespace(reasoning_content="", content="answer")),
        ]
    )

    await hook.async_log_success_event(kwargs, response, None, None)

    entries = cache.get("sess-a", "openai/Qwen")
    assert [e.reasoning_content for e in entries] == ["thought-1"]


@pytest.mark.asyncio
async def test_save_hook_does_nothing_without_session_id():
    cache = ReasoningContentCache(max_sessions=8)
    hook = ReasoningContentSaveHook(cache=cache)
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(reasoning_content="t"))])
    await hook.async_log_success_event({"model": "openai/Qwen"}, response, None, None)
    assert cache.get("unknown-session", "openai/Qwen") == []


@pytest.mark.asyncio
async def test_save_hook_handles_dict_response_shape():
    cache = ReasoningContentCache(max_sessions=8)
    hook = ReasoningContentSaveHook(cache=cache)

    kwargs = {
        "model": "openai/Qwen",
        "litellm_params": {"metadata": {"session_id": "sess-b"}},
    }
    response = {"choices": [{"message": {"reasoning_content": "dict-thought", "content": "x"}}]}

    await hook.async_log_success_event(kwargs, response, None, None)
    entries = cache.get("sess-b", "openai/Qwen")
    assert [e.reasoning_content for e in entries] == ["dict-thought"]


def test_resolve_session_id_in_hook_prefers_top_level():
    assert _resolve_session_id({"litellm_session_id": "top"}) == "top"
    assert _resolve_session_id({"litellm_params": {"litellm_session_id": "from-lp"}}) == "from-lp"
    assert _resolve_session_id({"litellm_params": {"metadata": {"session_id": "from-meta"}}}) == "from-meta"


def test_resolve_session_id_in_hook_returns_none_when_absent():
    assert _resolve_session_id({}) is None


def test_resolve_model_name_in_hook():
    assert _resolve_model_name({"model": "openai/Qwen"}) == "openai/Qwen"
    assert _resolve_model_name({}) is None


def test_extract_reasoning_content_handles_missing_attribute():
    choice = SimpleNamespace(message=SimpleNamespace(content="x"))
    assert _extract_reasoning_content(choice) is None


def test_inject_patches_all_prior_assistant_messages_at_turn_5():
    """Regression test for multi-turn inject: every prior assistant message
    that lacks ``reasoning_content`` must be patched in a single pass.
    """
    cache = ReasoningContentCache(max_sessions=8)
    for i in range(4):
        cache.append("sess-a", "openai/foo", f"thought-{i}")

    messages = [
        {"role": "user", "content": "turn 1 question"},
        {"role": "assistant", "content": "turn 1 answer"},
        {"role": "user", "content": "turn 2 question"},
        {"role": "assistant", "content": "turn 2 answer"},
        {"role": "user", "content": "turn 3 question"},
        {"role": "assistant", "content": "turn 3 answer"},
        {"role": "user", "content": "turn 4 question"},
        {"role": "assistant", "content": "turn 4 answer"},
        {"role": "user", "content": "turn 5 question"},
    ]
    result = inject_missing_reasoning_content(messages, "sess-a", "openai/foo", cache)

    assert result is not None
    assert result[1]["reasoning_content"] == "thought-0"
    assert result[3]["reasoning_content"] == "thought-1"
    assert result[5]["reasoning_content"] == "thought-2"
    assert result[7]["reasoning_content"] == "thought-3"
    assert "reasoning_content" not in result[8]


def test_inject_preserves_client_supplied_reasoning_at_some_turns():
    """When the client correctly forwards reasoning_content for some turns
    but not others, injection must still align correctly across the rest.
    """
    cache = ReasoningContentCache(max_sessions=8)
    for i in range(4):
        cache.append("sess-a", "openai/foo", f"thought-{i}")

    messages = [
        {"role": "user", "content": "turn 1 question"},
        {"role": "assistant", "content": "turn 1 answer", "reasoning_content": "client-t1"},
        {"role": "user", "content": "turn 2 question"},
        {"role": "assistant", "content": "turn 2 answer"},
        {"role": "user", "content": "turn 3 question"},
        {"role": "assistant", "content": "turn 3 answer", "reasoning_content": "client-t3"},
        {"role": "user", "content": "turn 4 question"},
        {"role": "assistant", "content": "turn 4 answer"},
    ]
    result = inject_missing_reasoning_content(messages, "sess-a", "openai/foo", cache)

    assert result is not None
    assert result[1]["reasoning_content"] == "client-t1"
    assert result[3]["reasoning_content"] == "thought-1"
    assert result[5]["reasoning_content"] == "client-t3"
    assert result[7]["reasoning_content"] == "thought-3"


def test_inject_handles_tool_messages_between_assistant_messages():
    """Tool messages interleaved with assistant messages must not shift the
    assistant position counter used to look up cached reasoning.
    """
    cache = ReasoningContentCache(max_sessions=8)
    cache.append("sess-a", "openai/foo", "thought-0")
    cache.append("sess-a", "openai/foo", "thought-1")

    messages = [
        {"role": "user", "content": "what's the weather?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": "sunny"},
        {"role": "assistant", "content": "It's sunny."},
        {"role": "user", "content": "and tomorrow?"},
    ]
    result = inject_missing_reasoning_content(messages, "sess-a", "openai/foo", cache)

    assert result is not None
    assert result[1]["reasoning_content"] == "thought-0"
    assert result[3]["reasoning_content"] == "thought-1"
    assert "reasoning_content" not in result[4]


def test_inject_is_non_destructive_across_concurrent_calls():
    """Many parallel inject calls on the same session must see the same
    cached data and produce identical patched output.
    """
    import threading

    cache = ReasoningContentCache(max_sessions=8)
    for i in range(10):
        cache.append("sess-a", "openai/foo", f"thought-{i}")

    messages = []
    for i in range(10):
        messages.append({"role": "user", "content": f"q-{i}"})
        messages.append({"role": "assistant", "content": f"a-{i}"})

    results: list = []
    errors: list = []

    def worker():
        try:
            r = inject_missing_reasoning_content(
                messages, "sess-a", "openai/foo", cache
            )
            results.append(r)
        except Exception as exc:  # pragma: no cover - surfaced via errors
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(results) == 32
    expected = [f"thought-{i}" for i in range(10)]
    for result in results:
        assert result is not None
        for i, expected_reasoning in enumerate(expected):
            assert result[2 * i + 1]["reasoning_content"] == expected_reasoning


def test_inject_isolates_parallel_sessions():
    """Two concurrent sessions must not leak reasoning_content into each
    other even when both run inject at the same time.
    """
    import threading

    cache = ReasoningContentCache(max_sessions=16)
    for i in range(4):
        cache.append("sess-a", "openai/foo", f"a-{i}")
        cache.append("sess-b", "openai/foo", f"b-{i}")

    barrier = threading.Barrier(2)
    out: dict = {}

    def run(session_id: str) -> None:
        messages = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ]
        barrier.wait()
        out[session_id] = inject_missing_reasoning_content(
            messages, session_id, "openai/foo", cache
        )

    t_a = threading.Thread(target=run, args=("sess-a",))
    t_b = threading.Thread(target=run, args=("sess-b",))
    t_a.start()
    t_b.start()
    t_a.join()
    t_b.join()

    assert [m["reasoning_content"] for m in out["sess-a"] if "reasoning_content" in m] == [
        "a-0",
        "a-1",
    ]
    assert [m["reasoning_content"] for m in out["sess-b"] if "reasoning_content" in m] == [
        "b-0",
        "b-1",
    ]
