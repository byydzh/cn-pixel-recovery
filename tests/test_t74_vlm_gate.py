"""Unit tests for T74: VLM candidate charset-conformance gate.

Verifies the gate reroutes low-conformance VLM candidates from
``pre_candidates`` (which would distract the LLM eval hint) into a
pool-only list that still reaches the final candidate pool with a
neutral sem_score.
"""

from __future__ import annotations

import logging

import pytest

from cn_pixel.decode.span_decoder import (
    _assemble_candidates_with_scores,
    _charset_conformance,
)


# ---------------------------------------------------------------------------
# Priors used by the tests
# ---------------------------------------------------------------------------


def _digit_prior() -> dict[str, float]:
    prior = {ch: 1.0 for ch in "0123456789"}
    prior["__other_weight__"] = 0.001
    return prior


def _cjk_name_prior() -> dict[str, float]:
    # Boost CJK, crush non-CJK.
    return {"__cjk_boost__": 3.0, "__other_weight__": 0.001}


# ---------------------------------------------------------------------------
# Replay the Step 2c gate path used in decode_span.
# Keeps tests independent of rendering / fingerprint / VLM clients.
# ---------------------------------------------------------------------------


def _simulate_step2c_gate(
    pre_candidates_seed: list[str],
    extra_candidates: list[str],
    charset_priors: list[dict[str, float]] | None,
    char_count: int,
) -> tuple[list[str], list[str]]:
    """Replay the Step 2c VLM charset-conformance gate.

    Returns (pre_candidates, vlm_pool_only) after the gate.
    """
    from cn_pixel.decode import span_decoder as sd

    pre_candidates: list[str] = list(pre_candidates_seed)
    seen_pre: set[str] = set(pre_candidates)
    vlm_pool_only: list[str] = []

    def _add_unique(cand: str) -> None:
        if cand and len(cand) == char_count and cand not in seen_pre:
            pre_candidates.append(cand)
            seen_pre.add(cand)

    if extra_candidates:
        for ec in extra_candidates:
            if (
                charset_priors
                and ec
                and len(ec) == char_count
                and ec not in seen_pre
            ):
                ec_conf = sd._charset_conformance(ec, charset_priors)
                if ec_conf < 2e-3:
                    sd.logger.warning(
                        "T74 VLM gate: %r conf=%.2e -> pool-only "
                        "(skip LLM eval prompt)",
                        ec, ec_conf,
                    )
                    vlm_pool_only.append(ec)
                    continue
            _add_unique(ec)

    return pre_candidates, vlm_pool_only


# ---------------------------------------------------------------------------
# Gate behaviour
# ---------------------------------------------------------------------------


def test_t74_gate_reroutes_low_conformance_vlm_candidate(caplog):
    """Digit span + VLM returns a non-digit string → conformance crushed →
    candidate moves from pre_candidates to vlm_pool_only, and a warning
    fires."""
    digit_priors = [_digit_prior()] * 4
    # "./+-" is the classic low-conformance symbol noise VLM coughs up.
    vlm_cand = "./+-"

    # Sanity-check the conformance math underpinning the gate.
    conf = _charset_conformance(vlm_cand, digit_priors)
    assert conf < 2e-3, f"precondition: conf should be crushed, got {conf}"

    with caplog.at_level(logging.WARNING, logger="cn_pixel.decode.span_decoder"):
        pre, pool_only = _simulate_step2c_gate(
            pre_candidates_seed=[],
            extra_candidates=[vlm_cand],
            charset_priors=digit_priors,
            char_count=4,
        )

    # Not in pre_candidates (so LLM eval prompt never sees it).
    assert vlm_cand not in pre
    # Still in pool_only so joint posterior can judge it.
    assert vlm_cand in pool_only
    # Warning message emitted.
    assert any(
        "T74 VLM gate" in r.message and "./+-" in r.message
        for r in caplog.records
    ), f"expected T74 warning, got: {[r.message for r in caplog.records]}"


def test_t74_gate_passes_conformant_vlm_candidate():
    """Digit span + VLM returns a valid digit string → conformance high →
    candidate goes to pre_candidates normally."""
    digit_priors = [_digit_prior()] * 4
    vlm_cand = "8723"  # all digits, conf = 1.0

    pre, pool_only = _simulate_step2c_gate(
        pre_candidates_seed=[],
        extra_candidates=[vlm_cand],
        charset_priors=digit_priors,
        char_count=4,
    )

    assert vlm_cand in pre
    assert pool_only == []


def test_t74_gate_disabled_without_priors():
    """No charset_priors → gate is bypassed entirely, legacy behaviour
    preserved (all VLM candidates enter pre_candidates)."""
    weird_vlm_cand = "./+-"

    pre, pool_only = _simulate_step2c_gate(
        pre_candidates_seed=[],
        extra_candidates=[weird_vlm_cand],
        charset_priors=None,
        char_count=4,
    )

    assert weird_vlm_cand in pre
    assert pool_only == []


def test_t74_gate_cjk_name_rejects_digit_vlm_candidate(caplog):
    """Name-type span has a CJK-boost prior.  VLM proposing a digit-only
    candidate should hit the gate because __other_weight__ crushes non-CJK."""
    cjk_priors = [_cjk_name_prior()] * 3
    digit_vlm = "123"

    conf = _charset_conformance(digit_vlm, cjk_priors)
    assert conf < 2e-3, f"precondition: conf should be crushed, got {conf}"

    with caplog.at_level(logging.WARNING, logger="cn_pixel.decode.span_decoder"):
        pre, pool_only = _simulate_step2c_gate(
            pre_candidates_seed=[],
            extra_candidates=[digit_vlm],
            charset_priors=cjk_priors,
            char_count=3,
        )

    assert digit_vlm not in pre
    assert digit_vlm in pool_only


def test_t74_pool_only_candidate_enters_final_pool_with_neutral_score():
    """``_assemble_candidates_with_scores`` with ``extra_pool_only=[...]``
    must append the gated VLM candidate at neutral sem_score 0.5, no
    matter what ratings the LLM had assigned to other candidates."""
    ratings = {"候选A": 9.0, "候选B": 2.0}
    all_cands, sem_scores = _assemble_candidates_with_scores(
        pre_candidates=["候选A", "候选B"],
        proposals=[],
        ratings=ratings,
        lattice_top1="???",
        char_count=3,
        extra_pool_only=["奇字符"],
    )
    score_map = dict(zip(all_cands, sem_scores))
    assert score_map["候选A"] == pytest.approx(0.9)
    assert score_map["候选B"] == pytest.approx(0.2)
    # T74: pool-only VLM candidate enters at neutral 0.5 (LLM never rated it).
    assert "奇字符" in score_map
    assert score_map["奇字符"] == pytest.approx(0.5)


def test_t74_pool_only_dedups_against_pre_candidates():
    """If the gated list somehow overlaps pre_candidates (shouldn't
    happen in practice, but must not cause duplicates), the pool-only
    path must not re-add it."""
    ratings = {"候选A": 8.0}
    all_cands, sem_scores = _assemble_candidates_with_scores(
        pre_candidates=["候选A"],
        proposals=[],
        ratings=ratings,
        lattice_top1="???",
        char_count=3,
        extra_pool_only=["候选A"],
    )
    # "候选A" appears exactly once.
    assert all_cands.count("候选A") == 1
    assert sem_scores[all_cands.index("候选A")] == pytest.approx(0.8)


def test_t74_pool_only_rejects_wrong_length():
    """Length mismatch candidates are silently dropped (they can't compete
    in the pool anyway) — no crash."""
    ratings = {"候选A": 5.0}
    all_cands, sem_scores = _assemble_candidates_with_scores(
        pre_candidates=["候选A"],
        proposals=[],
        ratings=ratings,
        lattice_top1="???",
        char_count=3,
        extra_pool_only=["AB"],  # wrong length — 2 != 3
    )
    assert "AB" not in all_cands
