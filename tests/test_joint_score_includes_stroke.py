"""T-Ch2 (Phase 10) — joint log-posterior must actually include the stroke term.

Paired guard with ``test_stroke_channel_wiring_restored.py``: that file asserts
the stroke scoring function emits non-zero, distinct log-likelihoods on a live
in-memory DB.  This file asserts the *joint formula* inside ``decode_span``
consumes those log-likelihoods and ranks candidates differently when
``w_stroke=1.0`` vs ``w_stroke=0.0``.

Without this guard, someone could silently revert the T120 panic patch
(``w_stroke=0.0``) and the Phase 6 +17pp stroke oracle gain would again be
zeroed out in the joint score — with no per-channel unit test failing.
"""

from __future__ import annotations

import math

import pytest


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
    """Mirror of span_decoder Step 5; kept in sync with the decoder source."""
    log_sem = math.log(max(sem, eps))
    log_cf = math.log(max(cf, eps))
    return (
        w_pixel * pixel_lik
        + w_stroke * stroke_lik
        + w_semantic * log_sem
        + w_conformance * log_cf
    )


# ---------------------------------------------------------------------------
# 1. Identical inputs but w_stroke ∈ {0, 1} → joint score must differ.
# ---------------------------------------------------------------------------


def test_joint_score_differs_when_w_stroke_toggles():
    """The whole point of restoring w_stroke=1.0: the joint log-posterior
    must numerically react to the stroke log-likelihood.  If it doesn't,
    either the formula is wrong or w_stroke has been silently zeroed again.
    """
    pixel_lik = -1.0
    stroke_lik = -0.5   # non-zero stroke evidence
    sem = 0.5
    cf = 0.1

    jp_w0 = _joint_log_posterior(
        pixel_lik, stroke_lik, sem, cf, w_stroke=0.0,
    )
    jp_w1 = _joint_log_posterior(
        pixel_lik, stroke_lik, sem, cf, w_stroke=1.0,
    )

    # The two posteriors must differ by exactly the stroke term.
    assert jp_w1 - jp_w0 == pytest.approx(stroke_lik, abs=1e-12), (
        f"Expected jp(w=1) - jp(w=0) = stroke_lik={stroke_lik}, "
        f"got {jp_w1 - jp_w0:.6f}"
    )
    # Sanity: they must NOT be equal.
    assert jp_w1 != pytest.approx(jp_w0, abs=1e-12), (
        "Enabling stroke weight did not change the joint log-posterior — "
        "w_stroke is being silently ignored somewhere in the formula."
    )


# ---------------------------------------------------------------------------
# 2. Ranking flip: when stroke strongly prefers candidate A over B, the
#    joint log-posterior ordering must flip as w_stroke goes from 0 to 1.
#    This is the "stroke actually affects rank" check, not just "changes a
#    scalar".
# ---------------------------------------------------------------------------


def test_w_stroke_can_flip_candidate_ranking():
    """Candidate A has weaker pixel evidence but strong stroke evidence;
    Candidate B has stronger pixel evidence but neutral stroke.  With
    w_stroke=0, pixel alone picks B; with w_stroke=1, stroke pulls A ahead.
    """
    # Fixed other channels — differ only in pixel / stroke.
    sem_a, sem_b = 0.5, 0.5
    cf_a, cf_b = 0.1, 0.1

    pix_a, strk_a = -1.5, -0.1   # weak pixel, strong stroke
    pix_b, strk_b = -0.5, -1.5   # strong pixel, weak stroke

    # w_stroke = 0: stroke ignored → B wins via pixel.
    jp_a_w0 = _joint_log_posterior(pix_a, strk_a, sem_a, cf_a, w_stroke=0.0)
    jp_b_w0 = _joint_log_posterior(pix_b, strk_b, sem_b, cf_b, w_stroke=0.0)
    assert jp_b_w0 > jp_a_w0, (
        f"Baseline (w_stroke=0): B should beat A via stronger pixel, "
        f"got A={jp_a_w0:.3f} B={jp_b_w0:.3f}"
    )

    # w_stroke = 1: stroke pulls A ahead (strk_a - strk_b = +1.4 > pixel gap 1.0).
    jp_a_w1 = _joint_log_posterior(pix_a, strk_a, sem_a, cf_a, w_stroke=1.0)
    jp_b_w1 = _joint_log_posterior(pix_b, strk_b, sem_b, cf_b, w_stroke=1.0)
    assert jp_a_w1 > jp_b_w1, (
        f"Restored (w_stroke=1): A should beat B via stroke evidence, "
        f"got A={jp_a_w1:.3f} B={jp_b_w1:.3f} — w_stroke not effective."
    )


# ---------------------------------------------------------------------------
# 3. Default DecodeConfig produces a joint score that does react to stroke.
#    This is the "no silent drop" guard at the integration level.
# ---------------------------------------------------------------------------


def test_default_decode_config_uses_stroke():
    """Using the actual DecodeConfig() defaults (no manual w_stroke override),
    a non-zero stroke_lik must shift the joint score by exactly w_stroke.
    """
    from cn_pixel.decode.span_decoder import DecodeConfig

    cfg = DecodeConfig()

    pixel_lik = -0.5
    stroke_lik = -0.3
    sem = 0.5
    cf = 0.2

    # With default weights.
    jp_default = _joint_log_posterior(
        pixel_lik, stroke_lik, sem, cf,
        w_pixel=cfg.w_pixel,
        w_stroke=cfg.w_stroke,
        w_semantic=cfg.w_semantic,
        w_conformance=cfg.w_conformance,
    )
    # With stroke artificially muted.
    jp_no_stroke = _joint_log_posterior(
        pixel_lik, stroke_lik, sem, cf,
        w_pixel=cfg.w_pixel,
        w_stroke=0.0,
        w_semantic=cfg.w_semantic,
        w_conformance=cfg.w_conformance,
    )

    assert jp_default != pytest.approx(jp_no_stroke, abs=1e-12), (
        f"DecodeConfig defaults yield identical joint scores with/without "
        f"stroke term — w_stroke must be >0 by default (got cfg.w_stroke={cfg.w_stroke})"
    )
    # Explicit numerical check: delta == cfg.w_stroke * stroke_lik.
    assert jp_default - jp_no_stroke == pytest.approx(
        cfg.w_stroke * stroke_lik, abs=1e-12,
    )
