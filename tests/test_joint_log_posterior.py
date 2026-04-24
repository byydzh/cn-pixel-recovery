"""Unit tests for T94: joint log-posterior = weighted sum of per-channel log-liks.

These tests exercise the formula in isolation (without spinning up the full
decode pipeline, LLM, or fingerprint DB) so they run fast and deterministically.
The formula here MUST stay in lock-step with the Step 5 block in
``span_decoder.py``.
"""

from __future__ import annotations

import math

import pytest

from cn_pixel.decode.span_decoder import DecodeConfig, DecoderResult


# ---------------------------------------------------------------------------
# Replicate the T94 joint log-posterior formula for direct testing.
# Mirrors ``decode_span`` Step 5 — keep in sync with span_decoder.py.
# ---------------------------------------------------------------------------


def _joint_log_posterior(
    pixel_lik: float,
    stroke_lik: float,
    sem: float,
    cf: float,
    w_pixel: float = 1.0,
    w_stroke: float = 1.0,
    w_semantic: float = 1.0,
    w_conformance: float = 1.0,
    eps: float = 1e-9,
) -> float:
    log_sem = math.log(max(sem, eps))
    log_cf = math.log(max(cf, eps))
    return (
        w_pixel * pixel_lik
        + w_stroke * stroke_lik
        + w_semantic * log_sem
        + w_conformance * log_cf
    )


# ---------------------------------------------------------------------------
# 1. Joint log-posterior is a pure weighted sum of per-channel log-liks.
# ---------------------------------------------------------------------------


def test_joint_log_posterior_is_sum_of_weighted_log_liks():
    """pixel=-1, stroke=-0.5, sem=0.5, cf=0.1, all weights=1 → -4.49574..."""
    got = _joint_log_posterior(
        pixel_lik=-1.0, stroke_lik=-0.5, sem=0.5, cf=0.1,
    )
    expected = -1.0 + -0.5 + math.log(0.5) + math.log(0.1)
    assert got == pytest.approx(expected, abs=1e-12)
    # Sanity: matches the numeric expectation spelled out in the task spec.
    assert got == pytest.approx(-4.49574, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. Per-channel weights scale their channels as expected.
# ---------------------------------------------------------------------------


def test_joint_log_posterior_respects_weights():
    """Doubling w_pixel should add another copy of the pixel log-lik."""
    got = _joint_log_posterior(
        pixel_lik=-1.0, stroke_lik=-0.5, sem=0.5, cf=0.1,
        w_pixel=2.0,
    )
    expected = 2.0 * (-1.0) + -0.5 + math.log(0.5) + math.log(0.1)
    assert got == pytest.approx(expected, abs=1e-12)
    assert got == pytest.approx(-5.49574, abs=1e-4)


def test_joint_log_posterior_zero_weight_silences_channel():
    """w_semantic=0 should drop the sem term entirely."""
    got = _joint_log_posterior(
        pixel_lik=-1.0, stroke_lik=-0.5, sem=0.001, cf=1.0,
        w_semantic=0.0,
    )
    # sem contribution vanishes even though log(0.001) is very negative.
    expected = -1.0 + -0.5 + 0.0 + 0.0  # log(1.0)=0 for cf term
    assert got == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Legacy scores (exp of log-posterior) preserve ordering.
# ---------------------------------------------------------------------------


def test_legacy_scores_monotone_with_log_posterior():
    """Given two log-posteriors, exp-transformed legacy scores must keep order."""
    log_posts = [-1.0, -3.0]
    legacy = [math.exp(lp) for lp in log_posts]
    # exp is strictly monotone increasing.
    assert legacy[0] > legacy[1]
    assert legacy[0] == pytest.approx(math.exp(-1.0), rel=1e-12)
    assert legacy[1] == pytest.approx(math.exp(-3.0), rel=1e-12)
    # Ordering preserved after exp.
    assert sorted(range(len(log_posts)), key=lambda i: -log_posts[i]) == \
           sorted(range(len(legacy)), key=lambda i: -legacy[i])


# ---------------------------------------------------------------------------
# 4. Zero-valued sem/cf are guarded — no NaN / -inf.
# ---------------------------------------------------------------------------


def test_semantic_score_zero_does_not_crash():
    """sem=0.0 falls back to log(eps); result is very negative but finite."""
    got = _joint_log_posterior(
        pixel_lik=-0.1, stroke_lik=-0.1, sem=0.0, cf=1.0,
    )
    assert math.isfinite(got)
    # log(1e-9) ≈ -20.72
    assert got < -20.0
    assert got > -30.0


def test_charset_conformance_zero_does_not_crash():
    got = _joint_log_posterior(
        pixel_lik=-0.1, stroke_lik=-0.1, sem=1.0, cf=0.0,
    )
    assert math.isfinite(got)
    assert got < -20.0
    assert got > -30.0


# ---------------------------------------------------------------------------
# 5. DecodeConfig has the new weight fields with default=1.0.
# ---------------------------------------------------------------------------


def test_decoder_config_new_weight_fields_defaults():
    cfg = DecodeConfig()
    assert cfg.w_pixel == pytest.approx(1.0)
    # T-Ch2 (Phase 10): restored w_stroke=1.0 after wiring bug fix.
    # T120 had dropped this to 0.0 as a panic patch when the eval script
    # never built stroke_db, but the real fix is in eval_wechat_pipeline.py
    # (stroke_db is now built whenever use_stroke_channel is on).
    assert cfg.w_stroke == pytest.approx(1.0)
    assert cfg.w_semantic == pytest.approx(1.0)
    assert cfg.w_conformance == pytest.approx(1.0)
    # Deprecated visual_weight still present so old configs don't crash.
    assert hasattr(cfg, "visual_weight")


# ---------------------------------------------------------------------------
# 6. DecoderResult carries the new joint_log_posteriors field.
# ---------------------------------------------------------------------------


def test_decoder_result_includes_joint_log_posteriors():
    """joint_log_posteriors defaults to an empty list (fresh per instance)."""
    res = DecoderResult(
        candidates=[],
        scores=[],
        visual_scores=[],
        semantic_scores=[],
        confidence=0.0,
        token_usage=0,
        lattice_entropy=0.0,
        elapsed_seconds=0.0,
    )
    assert hasattr(res, "joint_log_posteriors")
    assert res.joint_log_posteriors == []
    # Mutability + independence from other instances.
    res.joint_log_posteriors.append(-4.5)
    res2 = DecoderResult(
        candidates=[],
        scores=[],
        visual_scores=[],
        semantic_scores=[],
        confidence=0.0,
        token_usage=0,
        lattice_entropy=0.0,
        elapsed_seconds=0.0,
    )
    assert res2.joint_log_posteriors == [], "default_factory must produce fresh list"
