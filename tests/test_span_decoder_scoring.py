"""Unit tests for the joint-score computation pieces in span_decoder.

Covers T64 (visual_weight is actually used) and T65 (charset conformance
factor enters the joint score).  These tests stay at helper-function level —
they don't spin up a real LLM / renderer — so they run fast and deterministically.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from cn_pixel.decode.span_decoder import (
    _assemble_candidates_with_scores,
    _charset_conformance,
    _parse_candidates,
    _parse_eval_response,
)
from cn_pixel.decode.visual_lattice import (
    VisualLattice,
    _build_position_prior,
    _reweight_by_charset_prior,
)
from cn_pixel.lm.semantic_analyzer import (
    _LETTER_TO_TYPE,
    _blend_with_uniform,
    _build_digit_prior,
    _parse_response,
)


# ---------------------------------------------------------------------------
# Replicate the joint-score formula for direct testing.
# Keeping it here (instead of calling decode_span) makes T64 testable without
# mocking fingerprint DB / LLM / rendering. It MUST stay in sync with the
# formula in span_decoder.py Step 5.
# ---------------------------------------------------------------------------


def _joint_score(
    visual: float,
    semantic: float,
    visual_weight: float,
    conformance: float = 1.0,
) -> float:
    eps = 1e-9
    return (
        (max(visual, eps) ** visual_weight)
        * (max(semantic, eps) ** (1.0 - visual_weight))
        * conformance
    )


# ---------------------------------------------------------------------------
# T64: visual_weight must actually influence the joint score
# ---------------------------------------------------------------------------


def test_joint_score_respects_visual_weight():
    """At the three corner weights, the ordering / equality is what we expect."""
    # A: strong visual, weak semantic.  B: weak visual, strong semantic.
    a_vs, a_ss = 0.9, 0.2
    b_vs, b_ss = 0.2, 0.9

    # w = 0.0 → only semantic matters → B wins
    a0 = _joint_score(a_vs, a_ss, 0.0)
    b0 = _joint_score(b_vs, b_ss, 0.0)
    assert b0 > a0, f"with w=0, expected B>A, got A={a0} B={b0}"

    # w = 1.0 → only visual matters → A wins
    a1 = _joint_score(a_vs, a_ss, 1.0)
    b1 = _joint_score(b_vs, b_ss, 1.0)
    assert a1 > b1, f"with w=1, expected A>B, got A={a1} B={b1}"

    # w = 0.5 → geometric mean → both scores equal (sqrt(0.18) each)
    a_half = _joint_score(a_vs, a_ss, 0.5)
    b_half = _joint_score(b_vs, b_ss, 0.5)
    expected = math.sqrt(0.18)
    assert a_half == pytest.approx(expected, rel=1e-9)
    assert b_half == pytest.approx(expected, rel=1e-9)
    assert a_half == pytest.approx(b_half, rel=1e-9)


# ---------------------------------------------------------------------------
# T65: _charset_conformance behaviour on a digit prior
# ---------------------------------------------------------------------------


def _digit_prior() -> dict[str, float]:
    prior = {ch: 1.0 for ch in "0123456789"}
    prior["__other_weight__"] = 0.001
    return prior


def test_charset_conformance_digit_prior():
    """Digit prior: all-digit text → 1.0, all non-digit → 0.001,
    mixed → geometric mean."""
    prior = _digit_prior()

    # All digits → conformance = 1.0
    assert _charset_conformance("4731", [prior] * 4) == pytest.approx(1.0)

    # All non-digit CJK → every position lands on __other_weight__ (0.001)
    # Geometric mean of four 0.001s is still 0.001
    assert _charset_conformance("通过观察", [prior] * 4) == pytest.approx(0.001, rel=1e-9)

    # Mixed: three digits (w=1.0) + one non-digit (w=0.001)
    # Geometric mean = (1*1*1*0.001) ** (1/4) = 0.001 ** 0.25 ≈ 0.17783
    expected = 0.001 ** 0.25
    assert _charset_conformance("12过4", [prior] * 4) == pytest.approx(expected, rel=1e-9)


def test_charset_conformance_no_prior_is_identity():
    """No priors or empty text should return 1.0 (no effect on scoring)."""
    assert _charset_conformance("abc", None) == 1.0
    assert _charset_conformance("", [_digit_prior()]) == 1.0
    assert _charset_conformance("abc", []) == 1.0


# ---------------------------------------------------------------------------
# T65 integration: joint score ordering flips under a charset prior
# ---------------------------------------------------------------------------


def test_joint_score_with_charset_conformance():
    """With a digit prior active, a digit candidate with merely-OK raw
    scores must beat a CJK candidate with slightly better raw scores —
    because the CJK candidate's conformance factor is crushed to 0.001^1 = 0.001.
    """
    prior = _digit_prior()
    priors = [prior] * 4

    digit_cand = "4731"           # vs=0.4, ss=0.5
    cjk_cand = "通过观察"          # vs=0.6, ss=0.6 (raw-better, but off-domain)

    w = 0.5  # default visual_weight

    conf_digit = _charset_conformance(digit_cand, priors)
    conf_cjk = _charset_conformance(cjk_cand, priors)

    score_digit = _joint_score(0.4, 0.5, w, conf_digit)
    score_cjk = _joint_score(0.6, 0.6, w, conf_cjk)

    assert conf_digit == pytest.approx(1.0)
    assert conf_cjk == pytest.approx(0.001, rel=1e-9)
    assert score_digit > score_cjk, (
        f"digit should beat CJK under digit prior, "
        f"got digit={score_digit}, cjk={score_cjk}"
    )


# ---------------------------------------------------------------------------
# T66: _blend_with_uniform propagates semantic confidence softly
# ---------------------------------------------------------------------------


def test_blend_with_uniform_high_confidence():
    """confidence=1.0 is the identity blend — prior unchanged."""
    prior = {"0": 1.0, "1": 1.0, "__other_weight__": 0.001}
    blended = _blend_with_uniform(prior, 1.0)
    assert blended == {"0": 1.0, "1": 1.0, "__other_weight__": 0.001}


def test_blend_with_uniform_zero_confidence():
    """confidence=0.0 collapses per-char weights to 1.0, but sentinel keys
    (T89) preserve the prior's in-set vs out-of-set contrast regardless of
    confidence — otherwise a blended digit prior stops penalising CJK."""
    prior = {"0": 1.0, "1": 1.0, "__other_weight__": 0.001}
    blended = _blend_with_uniform(prior, 0.0)
    assert set(blended.keys()) == {"0", "1", "__other_weight__"}
    # Explicit char weights decay to 1.0 (they were already 1.0).
    assert blended["0"] == pytest.approx(1.0)
    assert blended["1"] == pytest.approx(1.0)
    # Sentinel __other_weight__ passes through unchanged (T89).
    assert blended["__other_weight__"] == pytest.approx(0.001)


def test_blend_with_uniform_mid_confidence():
    """confidence=0.5 linearly interpolates per-char weights, leaves sentinels."""
    prior = {"0": 1.0, "__other_weight__": 0.001}
    blended = _blend_with_uniform(prior, 0.5)
    # 0.5 * 1.0   + 0.5 * 1.0   = 1.0
    assert blended["0"] == pytest.approx(1.0)
    # Sentinel stays at 0.001 (T89) — the prior's contrast is part of its
    # identity, not something confidence should erode.
    assert blended["__other_weight__"] == pytest.approx(0.001)


def test_blend_with_uniform_preserves_sentinels():
    """T89 regression: sentinel keys (``__other_weight__``, ``__cjk_boost__``,
    anything starting with ``__``) are never blended regardless of
    confidence — only explicit per-char weights decay toward uniform."""
    prior = {
        "张": 1.0,
        "王": 0.8,
        "__other_weight__": 0.05,
        "__cjk_boost__": 3.0,
        "__foo__": 42.0,  # any __-prefixed key is treated as sentinel
    }
    for conf in (0.0, 0.15, 0.3, 0.5, 0.75, 1.0):
        blended = _blend_with_uniform(prior, conf)
        assert blended["__other_weight__"] == pytest.approx(0.05), (
            f"__other_weight__ must pass through at conf={conf}"
        )
        assert blended["__cjk_boost__"] == pytest.approx(3.0), (
            f"__cjk_boost__ must pass through at conf={conf}"
        )
        assert blended["__foo__"] == pytest.approx(42.0), (
            f"any __-prefixed sentinel must pass through at conf={conf}"
        )
        # Explicit weights still blend linearly.
        assert blended["张"] == pytest.approx(conf * 1.0 + (1.0 - conf) * 1.0)
        assert blended["王"] == pytest.approx(conf * 0.8 + (1.0 - conf) * 1.0)


def test_charset_conformance_scales_with_confidence():
    """T89: per-character weights decay toward uniform as confidence drops,
    but the sentinel-driven in-set vs out-of-set contrast is preserved.

    For a digit prior on a CJK string, every position lands on
    ``__other_weight__`` (a sentinel). Under T89 the sentinel no longer
    blends with confidence, so conformance stays crushed regardless — the
    prior's identity (digit vs non-digit contrast) survives low confidence.

    This is intentional: if the analyzer is confident enough to pick
    ``char_type='digit'`` at all (even at conf=0.3), we trust the contrast.
    Confidence still modulates the per-char weights for in-set characters —
    that's what decays the prior's effect on non-sentinel positions.
    """
    full = _build_digit_prior()
    half = _blend_with_uniform(full, 0.5)
    zero = _blend_with_uniform(full, 0.0)

    cjk = "通过观察"

    c_full = _charset_conformance(cjk, [full] * 4)
    c_half = _charset_conformance(cjk, [half] * 4)
    c_zero = _charset_conformance(cjk, [zero] * 4)

    # All three land on __other_weight__ = 0.001 since CJK chars are
    # out-of-set for a digit prior, and the sentinel doesn't blend (T89).
    assert c_full == pytest.approx(0.001, rel=1e-9)
    assert c_half == pytest.approx(0.001, rel=1e-9)
    assert c_zero == pytest.approx(0.001, rel=1e-9)

    # Per-char weights DO decay with confidence — verify on an in-set string.
    digits = "4731"
    # All digits are in-set: full prior gives weight 1.0, so conformance=1.0
    # regardless of blending level (in-set weights of 1.0 stay 1.0).
    assert _charset_conformance(digits, [full] * 4) == pytest.approx(1.0)
    assert _charset_conformance(digits, [half] * 4) == pytest.approx(1.0)
    assert _charset_conformance(digits, [zero] * 4) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# T67: low-confidence classifications are no longer forced to "unknown"
# ---------------------------------------------------------------------------


def test_low_confidence_no_longer_forced_to_unknown():
    """_parse_response on an LLM text giving letter=A and confidence<0.2
    must still surface char_type "digit" via _LETTER_TO_TYPE — the hard
    threshold that clobbered the char_type has been removed (T67).
    """
    # "A 2" => letter A, raw_conf 2/10 = 0.2 — right at the old threshold.
    # Use "A 1" for unambiguously low confidence.
    letter, conf = _parse_response("A 1")
    assert letter == "A"
    assert conf == pytest.approx(0.1)
    # This maps to "digit", NOT "unknown".
    assert _LETTER_TO_TYPE[letter] == "digit"


# ---------------------------------------------------------------------------
# T68: lattice_top1 greedy argmax must be charset-prior-aware
# ---------------------------------------------------------------------------


def _make_lattice_from_raw_results(
    raw_results_per_pos: list[list[dict]],
    charset_priors: list[dict[str, float]] | None = None,
) -> VisualLattice:
    """Build a VisualLattice directly from hand-crafted fingerprint results
    (bypasses the fingerprint DB).  Mirrors the in-constructor reweighting
    so the tests exercise the exact production code path."""
    positions = []
    for ci, pos_results in enumerate(raw_results_per_pos):
        if charset_priors and ci < len(charset_priors) and charset_priors[ci]:
            pos_results = _reweight_by_charset_prior(pos_results, charset_priors[ci])
        positions.append(_build_position_prior(
            pos_results, temperature=1.0, score_threshold=0.01,
        ))
    return VisualLattice(positions)


def _lattice_top1(lattice: VisualLattice) -> str:
    """Replicate the greedy top-1 extraction from span_decoder.py."""
    out = []
    for pos in lattice.positions:
        if pos._sorted_pairs:
            out.append(pos._sorted_pairs[0][0])
        else:
            out.append("?")
    return "".join(out)


def test_lattice_top1_without_prior_unchanged():
    """Baseline: no charset prior → lattice_top1 is raw fingerprint argmax."""
    pos0 = [
        {"char": "A", "distance": 0.3, "rank": 0},
        {"char": "0", "distance": 0.5, "rank": 1},
    ]
    pos1 = [
        {"char": "B", "distance": 0.2, "rank": 0},
        {"char": "1", "distance": 0.6, "rank": 1},
    ]

    lattice = _make_lattice_from_raw_results([pos0, pos1], charset_priors=None)
    assert _lattice_top1(lattice) == "AB"

    # Empty-list prior must be a strict no-op too.
    lattice2 = _make_lattice_from_raw_results([pos0, pos1], charset_priors=[])
    assert _lattice_top1(lattice2) == "AB"


def test_lattice_top1_respects_digit_prior():
    """With a digit prior at each position, reweighted top1 flips from
    'AB' (raw argmax) to '01' (prior-aware argmax)."""
    pos0 = [
        {"char": "A", "distance": 0.3, "rank": 0},
        {"char": "0", "distance": 0.5, "rank": 1},
    ]
    pos1 = [
        {"char": "B", "distance": 0.2, "rank": 0},
        {"char": "1", "distance": 0.6, "rank": 1},
    ]

    digit_prior = {"0": 1.0, "1": 1.0, "__other_weight__": 0.001}
    priors = [digit_prior, digit_prior]

    lattice = _make_lattice_from_raw_results([pos0, pos1], charset_priors=priors)

    # Effective distances:
    #   pos0: A -> 0.3 / 0.001 = 300,  0 -> 0.5 / 1.0 = 0.5  ==> "0" wins
    #   pos1: B -> 0.2 / 0.001 = 200,  1 -> 0.6 / 1.0 = 0.6  ==> "1" wins
    assert _lattice_top1(lattice) == "01"


def test_lattice_top1_cjk_boost():
    """__cjk_boost__ boosts CJK candidates; __other_weight__ penalises the rest.
    Raw argmax picks the digit (smaller distance); prior-aware argmax picks CJK."""
    pos0 = [
        {"char": "5", "distance": 0.20, "rank": 0},   # raw minimum
        {"char": "\u5f20", "distance": 0.25, "rank": 1},  # 张
    ]

    # No prior -> raw argmax picks "5"
    lat_raw = _make_lattice_from_raw_results([pos0], charset_priors=None)
    assert _lattice_top1(lat_raw) == "5"

    # With cjk_boost prior -> 张 beats 5
    cjk_prior = {"__cjk_boost__": 3.0, "__other_weight__": 0.001}
    lat_cjk = _make_lattice_from_raw_results([pos0], charset_priors=[cjk_prior])
    # Effective: 张 -> 0.25/3.0 ≈ 0.0833,  5 -> 0.20/0.001 = 200  ==> 张 wins
    assert _lattice_top1(lat_cjk) == "\u5f20"


def test_reweight_by_charset_prior_preserves_original_distance():
    """The reweight helper stores original_distance so callers can recover it."""
    results = [
        {"char": "A", "distance": 0.3, "rank": 0},
        {"char": "0", "distance": 0.5, "rank": 1},
    ]
    prior = {"0": 1.0, "__other_weight__": 0.001}
    reweighted = _reweight_by_charset_prior(results, prior)

    by_char = {r["char"]: r for r in reweighted}
    assert by_char["0"]["distance"] == pytest.approx(0.5)
    assert by_char["0"]["original_distance"] == pytest.approx(0.5)
    assert by_char["A"]["distance"] == pytest.approx(300.0)
    assert by_char["A"]["original_distance"] == pytest.approx(0.3)
    # Rank is reassigned post-sort
    assert reweighted[0]["char"] == "0"
    assert reweighted[0]["rank"] == 0
    assert reweighted[1]["rank"] == 1


def test_reweight_empty_prior_is_noop():
    """Empty prior dict returns the input unchanged."""
    results = [
        {"char": "A", "distance": 0.3, "rank": 0},
        {"char": "0", "distance": 0.5, "rank": 1},
    ]
    reweighted = _reweight_by_charset_prior(results, {})
    assert reweighted is results  # literally the same object — zero work done


def test_lattice_top1_partial_priors_neutral_fallback():
    """If charset_priors has fewer entries than positions, the remaining
    positions must use raw argmax (not crash, not get garbage)."""
    pos0 = [
        {"char": "A", "distance": 0.3, "rank": 0},
        {"char": "0", "distance": 0.5, "rank": 1},
    ]
    pos1 = [
        {"char": "B", "distance": 0.2, "rank": 0},
        {"char": "1", "distance": 0.6, "rank": 1},
    ]

    digit_prior = {"0": 1.0, "1": 1.0, "__other_weight__": 0.001}
    # Only one prior provided for two positions
    lattice = _make_lattice_from_raw_results(
        [pos0, pos1], charset_priors=[digit_prior],
    )
    # pos0 reweighted -> "0" wins; pos1 falls through to raw argmax -> "B"
    assert _lattice_top1(lattice) == "0B"


# ---------------------------------------------------------------------------
# T90: _parse_eval_response / _parse_candidates must not surface the literal
# "评分" rating-header as a 2-char CJK proposal.
# ---------------------------------------------------------------------------


def test_parser_ignores_rating_header_only_response():
    """Regression for T90: an LLM response with only ratings (no guess
    section) must NOT extract the literal word "评分" as a candidate."""
    response = "评分：\n1. 5/10\n2. 3/10"
    ratings, proposals = _parse_eval_response(
        response,
        char_count=2,
        pre_candidates=["候选一", "候选二"],
        max_proposals=5,
    )
    assert "评分" not in proposals
    # Stoplist words must not appear even as a side-effect.
    for bad in ("评分", "候选", "猜测", "rating", "guess", "score"):
        assert bad not in proposals, f"stoplist leak: {bad!r} in {proposals!r}"


def test_parse_candidates_drops_stoplist_tokens():
    """_parse_candidates itself must refuse to emit stoplist tokens, even if
    they'd otherwise be a perfect CJK-run of the right length."""
    response = "评分：\n候选：\n猜测：\n通过"  # last line would be a valid 2-char cand
    cands = _parse_candidates(response, char_count=2, n_candidates=5)
    # "通过" is valid content; stoplist tokens are filtered.
    assert "评分" not in cands
    assert "候选" not in cands
    assert "猜测" not in cands
    assert "通过" in cands


def test_parser_extracts_valid_proposals():
    """A well-formed response with both ratings and a 猜测 section must
    still parse correctly — T90 stoplist/header-gating must not break the
    happy path."""
    response = (
        "评分：9, 3\n"
        "\n"
        "猜测：\n"
        "1. 滨河\n"
        "2. 河滨"
    )
    ratings, proposals = _parse_eval_response(
        response,
        char_count=2,
        pre_candidates=["候选A", "候选B"],
        max_proposals=5,
    )
    # Ratings map to pre_candidates in order.
    assert ratings.get("候选A") == pytest.approx(9.0)
    assert ratings.get("候选B") == pytest.approx(3.0)
    # Both guesses are parsed; no stoplist corruption.
    assert "滨河" in proposals
    assert "河滨" in proposals
    assert "评分" not in proposals
    assert "猜测" not in proposals


def test_parser_no_guess_header_no_fallback_scan():
    """T90 approach 2: if the response has no 猜测/候选/guess marker, the
    fallback free-form scan is skipped — we'd rather return empty than
    let the rating header leak through."""
    # Response mentions "评分" but never "猜测" / "候选" / "guess".
    # Previously the fallback scanned the whole text and returned "评分".
    response = "评分: 5/10. 总体一般."
    ratings, proposals = _parse_eval_response(
        response,
        char_count=2,
        pre_candidates=["候选"],
        max_proposals=5,
    )
    assert proposals == []


# ---------------------------------------------------------------------------
# T69: LLM self-proposed candidates must carry a rating-derived sem_score —
# no hardcoded 0.8 anywhere in the assembly path.
# ---------------------------------------------------------------------------


def test_llm_proposal_rating_from_response():
    """Unified prompt format: every candidate line carries "<text>: <n>/10".
    Ratings must map by text, not position; proposals inherit their own
    LLM-assigned rating instead of the old 0.8 constant."""
    response = (
        "评分：\n"
        "1. 候选A: 9/10\n"
        "2. 候选B: 3/10\n"
        "\n"
        "猜测：\n"
        "候选C: 7/10\n"
        "候选D: 5/10"
    )
    ratings, proposals = _parse_eval_response(
        response,
        char_count=3,
        pre_candidates=["候选A", "候选B"],
        max_proposals=5,
    )
    # Ratings present for BOTH pre-candidates and proposals (text-indexed).
    assert ratings.get("候选A") == pytest.approx(9.0)
    assert ratings.get("候选B") == pytest.approx(3.0)
    assert ratings.get("候选C") == pytest.approx(7.0)
    assert ratings.get("候选D") == pytest.approx(5.0)

    # Assembly turns ratings into sem_scores; proposals no longer get 0.8.
    all_cands, sem_scores = _assemble_candidates_with_scores(
        pre_candidates=["候选A", "候选B"],
        proposals=["候选C", "候选D"],
        ratings=ratings,
        lattice_top1="???",
        char_count=3,
    )
    score_map = dict(zip(all_cands, sem_scores))
    assert score_map["候选A"] == pytest.approx(0.9)
    assert score_map["候选B"] == pytest.approx(0.3)
    assert score_map["候选C"] == pytest.approx(0.7)
    assert score_map["候选D"] == pytest.approx(0.5)


def test_llm_proposal_missing_rating_falls_back_to_median():
    """When the LLM rates only pre-candidates and lists proposals without
    ratings, the missing ratings must fall back to the median of the
    pre-candidate ratings — not to 0.8 or any other fixed constant."""
    ratings = {"候选A": 5.0, "候选B": 7.0, "候选C": 3.0}
    # median([5, 7, 3]) = 5 → sem = 0.5
    all_cands, sem_scores = _assemble_candidates_with_scores(
        pre_candidates=["候选A", "候选B", "候选C"],
        proposals=["建议D"],
        ratings=ratings,
        lattice_top1="???",
        char_count=3,
    )
    score_map = dict(zip(all_cands, sem_scores))
    assert score_map["建议D"] == pytest.approx(0.5)
    # And the old 0.8 default is explicitly NOT what we get.
    assert score_map["建议D"] != pytest.approx(0.8)


def test_llm_proposal_no_ratings_at_all_falls_back_to_neutral(caplog):
    """When the LLM returned no numeric ratings at all, proposals fall
    back to a neutral 0.5 — with a warning logged so the backoff is
    traceable."""
    all_cands, sem_scores = _assemble_candidates_with_scores(
        pre_candidates=["候选A", "候选B"],
        proposals=["建议C"],
        ratings={},
        lattice_top1="???",
        char_count=3,
    )
    score_map = dict(zip(all_cands, sem_scores))
    # Pre-candidates also get the neutral 0.5 when there are no ratings.
    assert score_map["候选A"] == pytest.approx(0.5)
    assert score_map["候选B"] == pytest.approx(0.5)
    assert score_map["建议C"] == pytest.approx(0.5)
    # No proposal should accidentally get 0.8.
    assert 0.8 not in sem_scores


def test_no_hardcoded_08_in_scoring():
    """Sanity check that T69 actually landed: the span_decoder source must
    no longer contain a literal hardcoded 0.8 sem_score fallback for
    LLM proposals.  This is a grep-assert — if it ever reappears we want
    the test to fail loudly."""
    import cn_pixel.decode.span_decoder as sd_mod
    src = Path(sd_mod.__file__).read_text(encoding="utf-8")
    # The specific legacy patterns that T69 removed:
    forbidden = [
        "sem_scores.append(0.8)",
        "sem_score = 0.8",
        "sem_score=0.8",
    ]
    for pat in forbidden:
        assert pat not in src, (
            f"T69 regression: found hardcoded {pat!r} in span_decoder.py"
        )
