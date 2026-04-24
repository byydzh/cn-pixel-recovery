"""Tests for CallCache record / replay round-trip (Phase 10 T-A-INFRA).

Verifies the full cycle against a mocked ``openai``-shaped client:
1. Record: real client is called; response captured to jsonl.
2. Replay: same key returns the captured response without hitting the
   client.
3. Replay miss: raises ``CacheMiss`` by default (fail-fast).
4. Duplicate-key FIFO ordering: two identical prompts recorded in sequence
   replay in the same order.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cn_pixel.lm.call_cache import (
    CacheMiss,
    CallCache,
    cached_chat_completions_create,
    clear_active_cache,
    set_active_cache,
)


class MockClient:
    """Emulates ``openai.OpenAI`` enough for ``client.chat.completions
    .create(...)``."""

    def __init__(self, responses):
        # responses: list of (content, total_tokens) tuples, consumed in order
        self._responses = list(responses)
        self.call_count = 0
        self.last_kwargs = None

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.call_count += 1
        self.last_kwargs = kwargs
        if not self._responses:
            raise RuntimeError("MockClient exhausted responses")
        content, tokens = self._responses.pop(0)
        msg = SimpleNamespace(content=content, role="assistant")
        choice = SimpleNamespace(message=msg, finish_reason="stop", index=0)
        usage = SimpleNamespace(total_tokens=tokens, prompt_tokens=0, completion_tokens=tokens)
        return SimpleNamespace(choices=[choice], usage=usage, model=kwargs.get("model", "mock"))


@pytest.fixture(autouse=True)
def _reset_active_cache():
    clear_active_cache()
    yield
    clear_active_cache()


def test_record_replay_bit_identical(tmp_path):
    cache_path = tmp_path / "run.jsonl"
    client = MockClient([("答案A", 42)])

    # Record phase
    rec_cache = CallCache(mode="record", path=cache_path)
    set_active_cache(rec_cache)

    resp1 = cached_chat_completions_create(
        client,
        model="gemini-3-flash",
        messages=[{"role": "user", "content": "请分析"}],
        temperature=0.7,
        max_tokens=400,
    )
    assert resp1.choices[0].message.content == "答案A"
    assert resp1.usage.total_tokens == 42
    assert client.call_count == 1

    # File must have been written with exactly one entry.
    lines = cache_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["response"]["content"] == "答案A"
    assert entry["response"]["total_tokens"] == 42

    clear_active_cache()

    # Replay phase — a brand new client that would RAISE if contacted
    fresh_client = MockClient([])
    replay_cache = CallCache(mode="replay", path=cache_path)
    set_active_cache(replay_cache)

    resp2 = cached_chat_completions_create(
        fresh_client,
        model="gemini-3-flash",
        messages=[{"role": "user", "content": "请分析"}],
        temperature=0.7,
        max_tokens=400,
    )
    assert resp2.choices[0].message.content == "答案A"
    assert resp2.usage.total_tokens == 42
    assert fresh_client.call_count == 0  # never hit network
    stats = replay_cache.stats()
    assert stats["mode_hits"] == 1
    assert stats["mode_misses"] == 0


def test_replay_miss_fails_fast(tmp_path):
    cache_path = tmp_path / "run.jsonl"
    # Record "prompt A" then try to replay "prompt B"
    client = MockClient([("only-A-cached", 10)])
    rec = CallCache(mode="record", path=cache_path)
    set_active_cache(rec)
    cached_chat_completions_create(
        client,
        model="m",
        messages=[{"role": "user", "content": "prompt A"}],
        temperature=0.0,
        max_tokens=50,
    )
    clear_active_cache()

    replay = CallCache(mode="replay", path=cache_path)
    set_active_cache(replay)

    with pytest.raises(CacheMiss):
        cached_chat_completions_create(
            MockClient([]),
            model="m",
            messages=[{"role": "user", "content": "prompt B"}],
            temperature=0.0,
            max_tokens=50,
        )


def test_off_mode_is_passthrough(tmp_path):
    """off mode must never touch disk nor change client behavior."""
    client = MockClient([("fresh", 1)])
    # Install an off-mode cache; it should do nothing.
    off_cache = CallCache(mode="off")
    set_active_cache(off_cache)

    resp = cached_chat_completions_create(
        client,
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=10,
    )
    assert resp.choices[0].message.content == "fresh"
    assert client.call_count == 1


def test_duplicate_key_fifo_order(tmp_path):
    """If the same request is made twice in a single record run, replay
    must return the two responses in the original order (deterministic
    across-run reproduction of call-order-dependent drift)."""
    cache_path = tmp_path / "run.jsonl"
    client = MockClient([("first-answer", 10), ("second-answer", 20)])
    rec = CallCache(mode="record", path=cache_path)
    set_active_cache(rec)

    same_msgs = [{"role": "user", "content": "identical prompt"}]
    kwargs = dict(model="m", messages=same_msgs, temperature=0.0, max_tokens=50)

    r1 = cached_chat_completions_create(client, **kwargs)
    r2 = cached_chat_completions_create(client, **kwargs)
    assert r1.choices[0].message.content == "first-answer"
    assert r2.choices[0].message.content == "second-answer"
    assert client.call_count == 2

    clear_active_cache()

    # Replay — fresh client, both calls must roundtrip in FIFO order
    fresh = MockClient([])
    replay = CallCache(mode="replay", path=cache_path)
    set_active_cache(replay)

    r1r = cached_chat_completions_create(fresh, **kwargs)
    r2r = cached_chat_completions_create(fresh, **kwargs)
    assert r1r.choices[0].message.content == "first-answer"
    assert r2r.choices[0].message.content == "second-answer"

    # Third identical call should miss (bucket drained)
    with pytest.raises(CacheMiss):
        cached_chat_completions_create(fresh, **kwargs)


def test_record_truncates_existing_file(tmp_path):
    """Opening a record cache must wipe any stale entries so replay
    reads a clean file."""
    cache_path = tmp_path / "run.jsonl"
    cache_path.write_text('{"key":"stale","response":{"content":"old"}}\n', encoding="utf-8")

    rec = CallCache(mode="record", path=cache_path)
    # After init, file should be empty.
    assert cache_path.read_text(encoding="utf-8") == ""


def test_replay_missing_file_raises(tmp_path):
    missing = tmp_path / "absent.jsonl"
    with pytest.raises(FileNotFoundError):
        CallCache(mode="replay", path=missing)


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        CallCache(mode="bogus")


def test_replay_without_path_rejected():
    with pytest.raises(ValueError):
        CallCache(mode="replay", path=None)
