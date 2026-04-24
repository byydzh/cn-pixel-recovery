"""Unit tests for T93 stroke log-likelihood channel plumbing.

These tests are pipeline-free — they exercise the DecoderResult
dataclass, DecodeConfig defaults, and the log-space average formula
used to combine pixel and stroke log-likelihoods.
"""

from __future__ import annotations

import math

import pytest

from cn_pixel.decode.span_decoder import DecodeConfig, DecoderResult


# ---------------------------------------------------------------------------
# 1. DecoderResult carries the new per-channel log-likelihood arrays.
# ---------------------------------------------------------------------------


def test_decoder_result_includes_log_lik_arrays():
    """Default DecoderResult must expose empty ``pixel_log_liks`` /
    ``stroke_log_liks`` lists that can be populated in-place.  This is
    the downstream contract T93 introduces and T94 will consume.
    """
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
    # New fields default to empty lists (not None).
    assert hasattr(res, "pixel_log_liks")
    assert hasattr(res, "stroke_log_liks")
    assert res.pixel_log_liks == []
    assert res.stroke_log_liks == []

    # Lists must be mutable / independent (no shared default).
    res.pixel_log_liks.append(-1.5)
    res.stroke_log_liks.append(-0.75)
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
    assert res2.pixel_log_liks == [], "default_factory must produce fresh list"
    assert res2.stroke_log_liks == []


# ---------------------------------------------------------------------------
# 2. DecodeConfig defaults match the T93 contract.
# ---------------------------------------------------------------------------


def test_stroke_channel_config_defaults():
    cfg = DecodeConfig()
    assert cfg.use_stroke_channel is True
    assert cfg.stroke_channel_sigma == pytest.approx(0.3)
    assert cfg.stroke_channel_pixel_sigma == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# 3. Interim combined visual formula: exp((pixel + stroke) / 2).
# ---------------------------------------------------------------------------


def _interim_combined_visual(
    pixel_lik: float,
    stroke_lik: float,
    stroke_active: bool,
) -> float:
    """Mirror of the pre-T94 fusion rule inside ``decode_span``.

    Keeps the formula testable without dragging in the full pipeline.
    When stroke is inactive, only the pixel channel contributes.
    """
    if stroke_active:
        combined = (pixel_lik + stroke_lik) / 2.0
    else:
        combined = pixel_lik
    return math.exp(combined)


def test_visual_score_combines_channels():
    """pixel=-1.0, stroke=-0.5, active → exp((-1.0 + -0.5)/2) = exp(-0.75)."""
    got = _interim_combined_visual(-1.0, -0.5, stroke_active=True)
    expect = math.exp(-0.75)
    assert got == pytest.approx(expect, rel=1e-12)
    # Spot-check the numeric value spec'd in the task.
    assert got == pytest.approx(0.4723665527, abs=1e-6)


def test_visual_score_stroke_inactive_falls_back_to_pixel():
    got = _interim_combined_visual(-1.0, -0.5, stroke_active=False)
    # Stroke ignored -> exp(pixel_lik).
    assert got == pytest.approx(math.exp(-1.0), rel=1e-12)


def test_visual_score_perfect_match_is_one():
    """Perfect match on both channels (log_lik=0) should give visual=1.0."""
    got = _interim_combined_visual(0.0, 0.0, stroke_active=True)
    assert got == pytest.approx(1.0, abs=1e-12)


def test_visual_score_saturated_channels_stay_bounded():
    """Both channels at the -12.5 saturation sentinel -> exp(-12.5).
    Well below 1 but > 0 (never NaN / -inf), so the multiplicative
    joint score stays finite."""
    got = _interim_combined_visual(-12.5, -12.5, stroke_active=True)
    assert got == pytest.approx(math.exp(-12.5), rel=1e-12)
    assert 0.0 < got < 1e-5
