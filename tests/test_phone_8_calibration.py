"""Tests for T_phone_8_calibration: per-digit log-bias on phone × bs=8 lattice.

Background: ``docs/diag_phone_8_lattice_deep_dive.md`` Q3 found systematic
per-digit bias in fingerprint NCC at r=0.455 (phone bs=8).  Specifically '4'
and '9' are over-detected as lattice winners, and '8' / '7' are
under-detected.  The fix adds an additive log-bias to the per-position
log-similarity score *before* softmax normalization in
``_build_position_prior``, narrowly scoped to (char_type='digit',
block_size=8) so every other regime (phone bs=4/6, all CJK spans, etc.) is
left strictly unchanged.

The tests below exercise:
  1. The pure helper ``_apply_phone_8_digit_calibration`` (gating + bias values).
  2. End-to-end lattice top-K reordering on a stub fingerprint DB to confirm
     the bias actually changes which character wins the top slot.
  3. No-op contracts: phone × bs=4, phone × bs=6, CJK address × bs=8 must
     all produce ranking identical to the pre-calibration code path.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from cn_pixel.decode.visual_lattice import (
    PHONE_BS8_DIGIT_BIAS,
    VisualLattice,
    _apply_phone_8_digit_calibration,
    _build_position_prior,
)
from cn_pixel.verify.char_fingerprint import CharFingerprintDB


# ---------------------------------------------------------------------------
# 1. Helper-level tests
# ---------------------------------------------------------------------------


def test_calibration_table_has_all_ten_digits() -> None:
    """All 10 ASCII digits 0-9 must appear exactly once in the bias table."""
    assert set(PHONE_BS8_DIGIT_BIAS.keys()) == set("0123456789")
    # Each value must be finite (no inf / nan from a bad source).
    for ch, b in PHONE_BS8_DIGIT_BIAS.items():
        assert np.isfinite(b), f"bias[{ch!r}] = {b} is not finite"


def test_apply_calibration_phone_bs8_digit_applies_bias() -> None:
    """Inside the (digit, bs=8) regime the bias is added to the score.

    Phase 9 v3 rolled the bias values back to 0.0 after v2 (capped ±0.4)
    still over-boosted in 30-sample eval.  The plumbing/helper/integration
    is retained for a Phase-10 per-position confidence-gated variant; here
    we only assert the helper is wired correctly and that the shipped
    table is the all-zero rollback so calibration is a strict no-op.
    """
    # Helper still routes through the table for (digit, bs=8) — but the
    # current shipped values are zeros, so the score is unchanged.
    out = _apply_phone_8_digit_calibration("4", 0.0, "digit", 8)
    assert out == pytest.approx(0.0, abs=1e-9)

    out = _apply_phone_8_digit_calibration("8", 0.0, "digit", 8)
    assert out == pytest.approx(0.0, abs=1e-9)

    # Bias is additive on the supplied score (not a replacement) — with the
    # rollback values this means the input score passes through unchanged.
    assert _apply_phone_8_digit_calibration("4", -2.5, "digit", 8) == pytest.approx(
        -2.5 + PHONE_BS8_DIGIT_BIAS["4"], abs=1e-9
    )

    # Phase 9 v3: every digit bias is exactly 0.0 (rollback).
    for ch in "0123456789":
        assert PHONE_BS8_DIGIT_BIAS[ch] == pytest.approx(0.0, abs=1e-9), (
            f"digit {ch!r} bias {PHONE_BS8_DIGIT_BIAS[ch]} expected 0.0 after rollback"
        )


def test_apply_calibration_other_block_size_is_noop() -> None:
    """phone × bs=4 and phone × bs=6 must NOT apply the bias."""
    for bs in (4, 6, 5, 10, None):
        out = _apply_phone_8_digit_calibration("4", 0.0, "digit", bs)
        assert out == 0.0, f"bs={bs} should be no-op, got {out}"


def test_apply_calibration_other_char_type_is_noop() -> None:
    """Non-digit char_type (cjk_name / cjk_address / cjk_general / unknown)
    must NOT apply the bias even when block_size=8.
    """
    for ct in ("cjk_name", "cjk_address", "cjk_general", "unknown", "mixed", None):
        out = _apply_phone_8_digit_calibration("4", 0.0, ct, 8)
        assert out == 0.0, f"char_type={ct!r} should be no-op, got {out}"


def test_apply_calibration_non_digit_char_is_noop() -> None:
    """Even with (char_type='digit', bs=8), a non-digit char (e.g. CJK that
    sneaked into a digit-typed lattice position) must not be biased."""
    for ch in ("北", "a", "+", "?", "", " "):
        out = _apply_phone_8_digit_calibration(ch, 0.0, "digit", 8)
        assert out == 0.0, f"char={ch!r} should be no-op, got {out}"


# ---------------------------------------------------------------------------
# 2. _build_position_prior reorder test
# ---------------------------------------------------------------------------


def test_build_position_prior_under_phone_bs8_calibration_is_noop() -> None:
    """Phase 9 v3: calibration is rolled back to zeros, so (digit, bs=8)
    must produce the same top-1 ordering as the control (bs=4) — i.e. the
    raw fingerprint winner '4' stays on top in both regimes.

    Plumbing path is exercised (helper + table lookup happens), but the
    additive bias is +0.0 for every digit so the resulting prior is
    byte-equivalent to the no-calibration baseline.
    """
    query_results = [
        {"char": "4", "distance": 0.10, "rank": 0},
        {"char": "8", "distance": 0.30, "rank": 1},
        {"char": "0", "distance": 0.40, "rank": 2},
        {"char": "9", "distance": 0.45, "rank": 3},
        {"char": "5", "distance": 0.50, "rank": 4},
    ]

    # ── Control: bs=4, calibration is a no-op (gate condition) ───────────
    pp_control = _build_position_prior(
        query_results, temperature=1.0, score_threshold=0.01,
        char_type="digit", block_size=4,
    )
    assert pp_control._sorted_pairs[0][0] == "4", (
        f"control (bs=4) should keep '4' on top, got {pp_control._sorted_pairs[:3]}"
    )

    # ── Fix: bs=8, plumbing fires but bias values are 0.0 → still no-op ──
    pp_fix = _build_position_prior(
        query_results, temperature=1.0, score_threshold=0.01,
        char_type="digit", block_size=8,
    )
    assert pp_fix._sorted_pairs[0][0] == "4", (
        f"fix (bs=8) with zeroed bias should keep raw winner '4' on top, "
        f"got top-3 = {pp_fix._sorted_pairs[:3]}"
    )
    # And the full ordering should match the control (zero bias = no-op).
    assert [c for c, _ in pp_fix._sorted_pairs] == [
        c for c, _ in pp_control._sorted_pairs
    ]


def test_build_position_prior_preserves_order_for_non_digit() -> None:
    """char_type='cjk_address' with bs=8 must be a strict no-op: top order
    must match the raw-distance order even if digits are present in the
    candidate pool.
    """
    query_results = [
        {"char": "4", "distance": 0.10, "rank": 0},
        {"char": "8", "distance": 0.30, "rank": 1},
        {"char": "北", "distance": 0.40, "rank": 2},
    ]

    pp_no_calib = _build_position_prior(
        query_results, temperature=1.0, score_threshold=0.01,
        char_type="cjk_address", block_size=8,
    )
    assert pp_no_calib._sorted_pairs[0][0] == "4"

    # Same distances + char_type=None should also be no-op.
    pp_none = _build_position_prior(
        query_results, temperature=1.0, score_threshold=0.01,
        char_type=None, block_size=8,
    )
    assert pp_none._sorted_pairs[0][0] == "4"


def test_build_position_prior_no_calibration_matches_legacy_normalization() -> None:
    """When calibration is inactive the rank-0 normalized score must still
    equal 1.0 (legacy contract: ``normed = raw_scores / raw_scores[0]``).
    """
    query_results = [
        {"char": "甲", "distance": 0.05, "rank": 0},
        {"char": "乙", "distance": 0.15, "rank": 1},
        {"char": "丙", "distance": 0.25, "rank": 2},
    ]
    pp = _build_position_prior(
        query_results, temperature=1.0, score_threshold=0.01,
        char_type="cjk_name", block_size=8,
    )
    top_char, top_score = pp._sorted_pairs[0]
    assert top_char == "甲"
    assert top_score == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 3. End-to-end VisualLattice integration
# ---------------------------------------------------------------------------


def _build_stub_db(charset: tuple[str, ...]) -> CharFingerprintDB:
    n = len(charset)
    grid = (3, 3)
    fingerprints = np.zeros((n, 1, grid[0] * grid[1]), dtype=np.float32)
    return CharFingerprintDB(
        font_path="stub",
        font_size=32,
        block_size=8,
        charset=charset,
        fingerprints=fingerprints,
        phase_offsets=(0,),
        neighbor_contexts=(("", ""),),
        grid_shape=grid,
        cell_size=(16, 16),
        estimated_char_width=16.0,
        estimated_char_height=16.0,
    )


def _patch_distances(monkeypatch, distance_per_char: dict[str, float]) -> None:
    """Patch query_position to return deterministic per-char distances."""
    from cn_pixel.verify import char_fingerprint as cf_mod

    def fake_query_position(
        self,
        pixelated_img,
        span_bbox,
        char_index,
        top_k=20,
        char_count=None,
        render_params=None,
        charset_prior=None,
    ):
        results = []
        for ch in self.charset:
            d = float(distance_per_char.get(ch, 1.0))
            results.append({"char": ch, "distance": d, "rank": -1})
        results.sort(key=lambda r: r["distance"])
        out = results[: max(1, min(top_k, len(results)))]
        for rank, r in enumerate(out):
            r["rank"] = rank
        return out

    monkeypatch.setattr(
        cf_mod.CharFingerprintDB, "query_position", fake_query_position
    )
    # query_all_positions must also use the patched per-position function
    # (its production form delegates to query_position internally).
    from cn_pixel.verify.char_fingerprint import CharFingerprintDB as _CFDB

    def fake_query_all_positions(
        self,
        pixelated_img,
        span_bbox,
        char_count,
        top_k=20,
        render_params=None,
        charset_priors=None,
    ):
        priors = charset_priors or [None] * char_count
        return [
            self.query_position(
                pixelated_img=pixelated_img,
                span_bbox=span_bbox,
                char_index=ci,
                top_k=top_k,
                char_count=char_count,
                render_params=render_params,
                charset_prior=priors[ci] if ci < len(priors) else None,
            )
            for ci in range(char_count)
        ]

    monkeypatch.setattr(
        cf_mod.CharFingerprintDB, "query_all_positions", fake_query_all_positions
    )


def test_lattice_top1_under_phone_bs8_calibration_is_noop(monkeypatch) -> None:
    """End-to-end (Phase 9 v3 rollback): build a 4-position lattice via
    VisualLattice.from_fingerprint_db where '4' is the raw winner.  With the
    bias values rolled back to zero, the (digit, bs=8) regime no longer
    promotes '8' — the raw winner '4' stays on top, identical to bs=4.
    """
    charset = tuple("0123456789")
    db = _build_stub_db(charset)
    # '4' is the raw winner at every position; without a positive '8' bias
    # nothing should promote '8' into the top slot.
    distances = {
        "0": 4.00,
        "1": 4.50,
        "2": 5.00,
        "3": 5.50,
        "4": 0.10,
        "5": 5.00,
        "6": 5.50,
        "7": 4.50,
        "8": 0.30,
        "9": 1.00,
    }
    _patch_distances(monkeypatch, distances)

    img = Image.new("RGB", (100, 100), "#FFFFFF")
    bbox = (0, 0, 100, 100)

    # Control: bs=4 -> calibration gate inactive -> '4' wins every position.
    lattice_ctrl = VisualLattice.from_fingerprint_db(
        db=db, pixelated_img=img, span_bbox=bbox, char_count=4, top_k=10,
        char_type="digit", block_size=4,
    )
    for pos in lattice_ctrl.positions:
        assert pos._sorted_pairs[0][0] == "4"

    # Fix: bs=8 -> plumbing fires but bias is 0.0 -> '4' still wins.
    lattice_fix = VisualLattice.from_fingerprint_db(
        db=db, pixelated_img=img, span_bbox=bbox, char_count=4, top_k=10,
        char_type="digit", block_size=8,
    )
    for pos_i, pos in enumerate(lattice_fix.positions):
        top_char = pos._sorted_pairs[0][0]
        assert top_char == "4", (
            f"position {pos_i} should keep raw winner '4' under zeroed "
            f"calibration, got top-3 = {pos._sorted_pairs[:3]}"
        )


def test_lattice_phone_bs4_unchanged_by_calibration_path(monkeypatch) -> None:
    """phone × bs=4 must produce identical lattice as the no-args call
    (calibration path inert for bs != 8).
    """
    charset = tuple("0123456789")
    db = _build_stub_db(charset)
    distances = {ch: 0.5 - 0.03 * i for i, ch in enumerate(charset)}
    _patch_distances(monkeypatch, distances)

    img = Image.new("RGB", (100, 100), "#FFFFFF")
    bbox = (0, 0, 100, 100)

    baseline = VisualLattice.from_fingerprint_db(
        db=db, pixelated_img=img, span_bbox=bbox, char_count=2, top_k=10,
    )
    with_calib = VisualLattice.from_fingerprint_db(
        db=db, pixelated_img=img, span_bbox=bbox, char_count=2, top_k=10,
        char_type="digit", block_size=4,
    )
    for pos_a, pos_b in zip(baseline.positions, with_calib.positions):
        a_pairs = pos_a._sorted_pairs
        b_pairs = pos_b._sorted_pairs
        assert [c for c, _ in a_pairs] == [c for c, _ in b_pairs]
        for (_, sa), (_, sb) in zip(a_pairs, b_pairs):
            assert sa == pytest.approx(sb, abs=1e-9)


def test_lattice_cjk_address_bs8_unchanged_by_calibration_path(monkeypatch) -> None:
    """CJK address span (char_type='cjk_address') at bs=8 must remain unchanged
    even though block_size=8 — the gate requires BOTH conditions.
    """
    charset = tuple("北京上海天津重庆广州深圳") + tuple("0123456789")
    db = _build_stub_db(charset)
    distances = {ch: 0.20 + 0.02 * i for i, ch in enumerate(charset)}
    _patch_distances(monkeypatch, distances)

    img = Image.new("RGB", (100, 100), "#FFFFFF")
    bbox = (0, 0, 100, 100)

    baseline = VisualLattice.from_fingerprint_db(
        db=db, pixelated_img=img, span_bbox=bbox, char_count=1, top_k=20,
    )
    with_addr_calib = VisualLattice.from_fingerprint_db(
        db=db, pixelated_img=img, span_bbox=bbox, char_count=1, top_k=20,
        char_type="cjk_address", block_size=8,
    )
    a_pairs = baseline.positions[0]._sorted_pairs
    b_pairs = with_addr_calib.positions[0]._sorted_pairs
    assert [c for c, _ in a_pairs] == [c for c, _ in b_pairs]
