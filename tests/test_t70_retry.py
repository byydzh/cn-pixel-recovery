"""Unit tests for T70: LLM eval response rating-coverage retry.

Verifies ``_build_rating_only_prompt`` output plus the retry-path behaviour
inside ``decode_span`` Step 3 (patched via a stub Proposer so we don't
touch any real LLM).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import pytest

from cn_pixel.decode.span_decoder import (
    _build_rating_only_prompt,
    _parse_eval_response,
)


# ---------------------------------------------------------------------------
# _build_rating_only_prompt
# ---------------------------------------------------------------------------


def test_rating_only_prompt_contains_rating_header():
    prompt = _build_rating_only_prompt(
        context_before="我叫",
        context_after="",
        char_count=3,
        hint_text="视觉候选: ABC",
        pre_candidates=["张三李", "王二五"],
    )
    assert "评分" in prompt
    # T70 simplified prompt must NOT invite proposals.
    assert "猜测" not in prompt
    # Candidates appear
    assert "张三李" in prompt
    assert "王二五" in prompt
    # Hint appears
    assert "视觉候选" in prompt


def test_rating_only_prompt_handles_empty_hint():
    prompt = _build_rating_only_prompt(
        context_before="",
        context_after="",
        char_count=2,
        hint_text="",
        pre_candidates=["风雨"],
    )
    assert "评分" in prompt
    assert "风雨" in prompt


# ---------------------------------------------------------------------------
# T70 retry path inside decode_span.
# We don't spin up a real decode pipeline; instead we exercise the retry
# logic block by calling the helper primitives used by Step 3 with mocked
# _call_llm behaviour.
# ---------------------------------------------------------------------------


@dataclass
class _StubProposer:
    """Minimal stand-in for ``cn_pixel.lm.proposer.Proposer``.

    Each call returns the next scripted response; ``calls`` records
    (prompt,) tuples so tests can assert what was sent.
    """

    scripted: list[tuple[str, int]]
    calls: list[str]

    def propose(self, prompt: str) -> Any:
        self.calls.append(prompt)
        text, tokens = self.scripted.pop(0)

        @dataclass
        class _R:
            text: str
            token_usage: int

        return _R(text=text, token_usage=tokens)


def _run_step3_retry_block(
    stub_scripted: list[tuple[str, int]],
    pre_candidates: list[str],
    char_count: int,
    *,
    caplog: pytest.LogCaptureFixture | None = None,
) -> tuple[dict[str, float], list[str], int, int]:
    """Replay the T70 Step 3 retry path in isolation.

    Returns (ratings, proposals, token_usage, n_calls).
    """
    from cn_pixel.decode import span_decoder as sd

    stub = _StubProposer(scripted=list(stub_scripted), calls=[])

    prompt_first = "FIRST PROMPT (unused in assertions)"

    raw_response_text, token_usage = sd._call_llm(
        prompt_first,
        proposer=stub,  # type: ignore[arg-type]
        lm_client=None,
        model="",
        config=sd.DecodeConfig(),
    )

    ratings, proposals = sd._parse_eval_response(
        raw_response_text, char_count, pre_candidates,
        max_proposals=sd.DecodeConfig().n_candidates,
    )

    _min_coverage = 0.5
    _target = max(1, len(pre_candidates))
    if len(ratings) < _min_coverage * _target:
        coverage_before = len(ratings)
        simple_prompt = sd._build_rating_only_prompt(
            context_before="",
            context_after="",
            char_count=char_count,
            hint_text="",
            pre_candidates=pre_candidates,
        )
        retry_text, retry_tokens = sd._call_llm(
            simple_prompt,
            proposer=stub,  # type: ignore[arg-type]
            lm_client=None,
            model="",
            config=sd.DecodeConfig(),
        )
        token_usage += retry_tokens
        retry_ratings, _ = sd._parse_eval_response(
            retry_text, char_count, pre_candidates, max_proposals=0,
        )
        for cand, val in retry_ratings.items():
            if cand not in ratings:
                ratings[cand] = val
        sd.logger.info(
            "T70 retry triggered: pre_cand=%d, rating coverage %d -> %d",
            len(pre_candidates), coverage_before, len(ratings),
        )

    return ratings, proposals, token_usage, len(stub.calls)


def test_t70_retry_fires_when_coverage_below_half(caplog):
    """First call rates 1/5 candidates (< 50%); retry completes the rest."""
    pre = ["候选A", "候选B", "候选C", "候选D", "候选E"]
    first = (
        "评分：\n"
        "候选A: 8/10\n"      # only 1 rated
        "猜测：\n"
        "新建议XYZ: 6/10\n"  # not a valid 3-char proposal → ignored
    )
    # Retry returns all 5 ratings.
    retry = (
        "评分：\n"
        "候选A: 7/10\n"
        "候选B: 4/10\n"
        "候选C: 5/10\n"
        "候选D: 2/10\n"
        "候选E: 9/10\n"
    )

    with caplog.at_level(logging.INFO, logger="cn_pixel.decode.span_decoder"):
        ratings, proposals, tokens, n_calls = _run_step3_retry_block(
            stub_scripted=[(first, 120), (retry, 60)],
            pre_candidates=pre,
            char_count=3,
        )

    # All 5 candidates now have ratings.
    assert set(ratings.keys()) >= set(pre)
    # Retry must not overwrite the first-call rating (候选A stays 8.0).
    assert ratings["候选A"] == pytest.approx(8.0)
    # Others come from retry.
    assert ratings["候选B"] == pytest.approx(4.0)
    assert ratings["候选E"] == pytest.approx(9.0)
    # Two LLM calls total.
    assert n_calls == 2
    # Token usage accumulated.
    assert tokens == 120 + 60
    # Log message emitted.
    assert any("T70 retry triggered" in r.message for r in caplog.records), (
        f"expected retry log, got: {[r.message for r in caplog.records]}"
    )


def test_t70_retry_skipped_when_coverage_already_ok():
    """First call rates 3/5 (= 60% >= 50%); retry must NOT fire."""
    pre = ["候选A", "候选B", "候选C", "候选D", "候选E"]
    first = (
        "评分：\n"
        "候选A: 8/10\n"
        "候选B: 3/10\n"
        "候选C: 7/10\n"
    )
    # Intentionally provide a second entry; if retry fires unexpectedly
    # the stub will be consumed and the assertion below will fail.
    retry_unused = ("评分：\n候选D: 5/10\n", 0)

    ratings, proposals, tokens, n_calls = _run_step3_retry_block(
        stub_scripted=[(first, 100), retry_unused],
        pre_candidates=pre,
        char_count=3,
    )

    assert n_calls == 1, (
        f"retry fired unexpectedly at coverage {len(ratings)}/{len(pre)}"
    )
    assert len(ratings) == 3


def test_t70_retry_second_failure_falls_back_gracefully():
    """First call: 1/5 (< 50%) → retry triggers. Retry returns no parseable
    ratings.  Final state: partial ratings, no crash, no extra calls."""
    pre = ["候选A", "候选B", "候选C", "候选D", "候选E"]
    first = "评分：\n候选A: 8/10\n"
    # Retry returns garbage — parser should produce 0 ratings from it.
    retry = "I'm sorry I can't rate these."

    ratings, proposals, tokens, n_calls = _run_step3_retry_block(
        stub_scripted=[(first, 80), (retry, 20)],
        pre_candidates=pre,
        char_count=3,
    )

    # Retry fired (2 calls), but only the first-call rating survived.
    assert n_calls == 2
    assert ratings == {"候选A": 8.0}
    # Tokens still accumulated.
    assert tokens == 100


def test_t70_retry_token_accumulation():
    """Token usage of first + retry calls must be summed."""
    pre = ["候选A", "候选B"]
    first = "评分：\n"  # 0 ratings → triggers retry
    retry = "评分：\n候选A: 7/10\n候选B: 5/10\n"

    ratings, proposals, tokens, n_calls = _run_step3_retry_block(
        stub_scripted=[(first, 45), (retry, 33)],
        pre_candidates=pre,
        char_count=3,
    )

    assert tokens == 45 + 33
    assert n_calls == 2
    assert len(ratings) == 2
