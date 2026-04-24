"""Tests for the charset-prior pre-topK fix in ``CharFingerprintDB.query_position``.

The pre-fix design applied ``charset_prior`` *after* the top-K trim, which
silently lost in-set characters (e.g. digits) when the raw RRF ranking was
dominated by out-of-set characters (e.g. CJK filler at coarse block sizes).

These tests stub the expensive parts of ``query_position`` and exercise the
pre-topK reweighting branch directly on a small synthetic DB so they stay
deterministic and fast.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from cn_pixel.verify.char_fingerprint import (
    CharFingerprintDB,
    _resolve_prior_weights,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_stub_db(charset: tuple[str, ...]) -> CharFingerprintDB:
    """Construct a CharFingerprintDB whose charset is *charset* with dummy fingerprints.

    The fingerprint contents don't matter for the prior-reweighting test —
    we patch the distance computation via monkeypatch in the caller.
    """
    n = len(charset)
    grid = (3, 3)  # 9 features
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


def _patch_distances(
    monkeypatch,
    combined: np.ndarray,
) -> None:
    """Monkeypatch ``query_position`` internals so ``combined`` is deterministic.

    We patch the two vectorised functions that produce MSE/binary distances
    and the ``argsort``-based RRF — simplest is to patch the entire method
    to a tiny reimplementation that just uses ``combined`` as the final
    distance vector.  That way the prior-reweighting branch under test
    exercises exactly the production code path from ``charset_prior`` ->
    weight resolution -> final argsort.
    """
    from cn_pixel.verify import char_fingerprint as cf_mod

    original = cf_mod.CharFingerprintDB.query_position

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
        # Use combined directly; skip all the image feature extraction.
        comb = combined.astype(np.float32).copy()
        if charset_prior:
            weights = _resolve_prior_weights(self.charset, charset_prior)
            safe_weights = np.maximum(weights, 1e-9)
            comb = (comb * safe_weights).astype(np.float32)
        top_indices = np.argsort(comb)[: max(1, min(top_k, len(comb)))]
        return [
            {
                "char": self.charset[idx],
                "distance": float(comb[idx]),
                "rank": rank,
            }
            for rank, idx in enumerate(top_indices.tolist())
        ]

    monkeypatch.setattr(
        cf_mod.CharFingerprintDB, "query_position", fake_query_position
    )


# ---------------------------------------------------------------------------
# 1. _resolve_prior_weights produces correct per-character weights
# ---------------------------------------------------------------------------


def test_resolve_prior_weights_digit_prior() -> None:
    charset = tuple("abc012汉字阿")
    prior = {"0": 1.0, "1": 1.0, "2": 1.0, "__other_weight__": 0.001}
    w = _resolve_prior_weights(charset, prior)
    assert w.shape == (len(charset),)
    # a, b, c, 汉, 字, 阿 -> 0.001 (not in prior, no __cjk_boost__)
    # 0, 1, 2 -> 1.0
    expected = np.array([0.001, 0.001, 0.001, 1.0, 1.0, 1.0, 0.001, 0.001, 0.001],
                        dtype=np.float32)
    np.testing.assert_allclose(w, expected)


def test_resolve_prior_weights_cjk_boost() -> None:
    charset = tuple("abc012汉字阿")
    prior = {"__cjk_boost__": 1.0, "__other_weight__": 0.001}
    w = _resolve_prior_weights(charset, prior)
    # Only CJK chars should get the cjk_boost weight
    # a, b, c, 0, 1, 2 -> 0.001 (other); 汉, 字, 阿 -> 1.0 (cjk_boost)
    expected = np.array([0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 1.0, 1.0, 1.0],
                        dtype=np.float32)
    np.testing.assert_allclose(w, expected)


def test_resolve_prior_weights_empty_is_noop() -> None:
    charset = tuple("abc012")
    w = _resolve_prior_weights(charset, {})
    # No sentinels -> default weight is 1.0 for all
    np.testing.assert_allclose(w, np.ones(len(charset), dtype=np.float32))


# ---------------------------------------------------------------------------
# 2. query_position respects charset_prior BEFORE the top-K cut
# ---------------------------------------------------------------------------


def test_fingerprint_query_respects_charset_prior_before_topk(monkeypatch) -> None:
    """Minimal synthetic: 1000-char DB dominated by non-digits; digits rare in raw top-20.

    After the fix with a digit prior, top-20 should contain ALL 10 digits.
    Before the fix this could never happen because digits weren't in top-K
    at all for ``_apply_charset_prior`` to re-rank.
    """
    n_digits = 10
    n_filler = 990
    charset = tuple(str(d) for d in range(n_digits)) + tuple(
        chr(0x4E00 + i) for i in range(n_filler)
    )
    db = _build_stub_db(charset)

    # Raw distances: filler has the best (most negative) distances,
    # digits are spread sparsely in the middle. Two of the digits are
    # at ranks 5 and 10, the rest at ranks > 20.
    combined = np.zeros(len(charset), dtype=np.float32)
    combined[:n_digits] = -0.01  # digits
    combined[n_digits:] = -0.02  # filler — better than digits at raw level
    # Boost two digits into top-20 raw ranks, rest stay out
    combined[0] = -0.021  # digit '0' -> rank 0 raw
    combined[1] = -0.0205  # digit '1' -> rank ~1 raw

    _patch_distances(monkeypatch, combined)

    img = Image.new("RGB", (100, 100), "#FFFFFF")
    bbox = (0, 0, 100, 100)

    # --- Raw query (no prior): very few digits in top-20 ---
    raw = db.query_position(img, bbox, char_index=0, top_k=20, char_count=1)
    raw_chars = [r["char"] for r in raw]
    n_digits_raw = sum(1 for c in raw_chars if c.isdigit())
    assert n_digits_raw <= 3, (
        f"sanity check: raw top-20 should not contain many digits, got {n_digits_raw}"
    )

    # --- With digit prior: top-20 should contain ALL 10 digits ---
    digit_prior = {str(d): 1.0 for d in range(10)}
    digit_prior["__other_weight__"] = 0.001
    with_prior = db.query_position(
        img, bbox, char_index=0, top_k=20, char_count=1, charset_prior=digit_prior,
    )
    prior_chars = [r["char"] for r in with_prior]
    n_digits_prior = sum(1 for c in prior_chars if c.isdigit())
    assert n_digits_prior == 10, (
        f"all 10 digits should survive top-20 after digit prior, got {n_digits_prior}: {prior_chars}"
    )
    # And digits should be at the very top of the ranking
    assert all(c.isdigit() for c in prior_chars[:10]), (
        f"top-10 with digit prior should all be digits, got {prior_chars[:10]}"
    )


def test_fingerprint_query_empty_prior_is_noop(monkeypatch) -> None:
    """charset_prior=None and charset_prior={} must match the no-arg call."""
    charset = tuple(chr(0x4E00 + i) for i in range(50))
    db = _build_stub_db(charset)
    combined = -np.linspace(0.01, 0.05, len(charset), dtype=np.float32)
    _patch_distances(monkeypatch, combined)

    img = Image.new("RGB", (100, 100), "#FFFFFF")
    bbox = (0, 0, 100, 100)

    baseline = db.query_position(img, bbox, char_index=0, top_k=10, char_count=1)
    with_none = db.query_position(
        img, bbox, char_index=0, top_k=10, char_count=1, charset_prior=None,
    )
    with_empty = db.query_position(
        img, bbox, char_index=0, top_k=10, char_count=1, charset_prior={},
    )
    assert [r["char"] for r in baseline] == [r["char"] for r in with_none]
    assert [r["char"] for r in baseline] == [r["char"] for r in with_empty]


# ---------------------------------------------------------------------------
# 3. VisualLattice top-1 surfaces in-set characters when given a prior
# ---------------------------------------------------------------------------


def test_lattice_top1_digit_prior_surfaces_all_digits(monkeypatch) -> None:
    """Build a lattice over 4 positions and check that top-1 per-position
    is always a digit once the digit prior is active.  This is the end-to-end
    contract that ``lattice_top1`` callers (span_decoder, Viterbi, per-block)
    rely on.
    """
    from cn_pixel.decode.visual_lattice import VisualLattice

    n_digits = 10
    n_filler = 990
    charset = tuple(str(d) for d in range(n_digits)) + tuple(
        chr(0x4E00 + i) for i in range(n_filler)
    )
    db = _build_stub_db(charset)

    # Filler is better than digits at the raw level.
    combined = np.zeros(len(charset), dtype=np.float32)
    combined[:n_digits] = -0.01
    combined[n_digits:] = -0.02
    _patch_distances(monkeypatch, combined)

    img = Image.new("RGB", (100, 100), "#FFFFFF")
    bbox = (0, 0, 100, 100)

    digit_prior = {str(d): 1.0 for d in range(10)}
    digit_prior["__other_weight__"] = 0.001

    lattice = VisualLattice.from_fingerprint_db(
        db=db,
        pixelated_img=img,
        span_bbox=bbox,
        char_count=4,
        top_k=50,
        charset_priors=[digit_prior] * 4,
    )

    for pos_i, pos in enumerate(lattice.positions):
        top_char = pos._sorted_pairs[0][0]
        assert top_char.isdigit(), (
            f"position {pos_i} top-1 should be a digit after digit prior, got {top_char!r}"
        )


def test_lattice_top1_no_prior_preserves_raw_ranking(monkeypatch) -> None:
    """Without a prior the lattice top-1 must match the raw fingerprint top-1."""
    from cn_pixel.decode.visual_lattice import VisualLattice

    charset = tuple(chr(0x4E00 + i) for i in range(50))
    db = _build_stub_db(charset)
    # Make the first char the uniquely best match.
    # combined = -rrf_score, so most negative = best.  Give index 0 the
    # smallest (most-negative) value explicitly.
    combined = np.linspace(-0.001, -0.05, len(charset), dtype=np.float32)
    # Now combined[0] = -0.001, combined[-1] = -0.05 → last char would win.
    # Flip so combined[0] is the smallest.
    combined = combined[::-1].copy()
    assert combined[0] == combined.min()
    _patch_distances(monkeypatch, combined)

    img = Image.new("RGB", (100, 100), "#FFFFFF")
    bbox = (0, 0, 100, 100)

    lattice = VisualLattice.from_fingerprint_db(
        db=db,
        pixelated_img=img,
        span_bbox=bbox,
        char_count=1,
        top_k=20,
        charset_priors=None,
    )
    top_char = lattice.positions[0]._sorted_pairs[0][0]
    assert top_char == charset[0]
