"""Tests for T103 — per-fingerprint Otsu binarization of the DB.

Pre-T103 the DB binary fingerprint was computed via a global hard threshold
``(fingerprints > 0.15).astype(float32)``.  On pixelated DB fingerprints this
gave near-uniform "all ink" output for every digit, so the binary channel of
the RRF fusion in ``query_position`` carried zero discriminative signal.

These tests guard against silently re-introducing that bug:

  1. DB binary is not all-ink (per-character mean stays in a sane range).
  2. Different characters produce different binary fingerprints.
  3. The lazy ``@property`` caches its result (single computation per DB).
  4. Shape and dtype match the source ``fingerprints`` array.
  5. Output is binary (values strictly in {0.0, 1.0}).
  6. Matches the query path's ``_image_to_feature_binarized`` convention
     (1.0 = ink) so the RRF binary channel compares like-with-like.

The tests build a tiny on-the-fly DB over the digits charset using the system
font ``msyh.ttc`` (same font Phase 7/8 evaluation uses).  This is the same
mini-DB pattern used by ``tests/test_neighbor_candidates.py`` callers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cn_pixel.verify.char_fingerprint import CharFingerprintDB

FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


@pytest.fixture(scope="module")
def digit_db() -> CharFingerprintDB:
    """Build a small DB over digits + a couple of letters at bs=4.

    bs=4 (9x9=81 feature cells) is the workhorse block size where the binary
    channel must be discriminative — Phase 7/8 success criterion is bs=4 EM.
    bs=8 has only 25 cells per fingerprint, so visually-similar digits like
    0/6/8 may collapse to identical binary masks even with proper Otsu;
    that's an information-content limit, not a bug.  See
    ``test_binary_fingerprints_not_all_ink_bs8`` for the bs=8 regression guard.
    """
    if not Path(FONT_PATH).exists():
        pytest.skip(f"font not available: {FONT_PATH}")
    charset = tuple("0123456789ab")
    return CharFingerprintDB.build(
        font_path=FONT_PATH,
        font_size=32,
        block_size=4,
        charset=charset,
    )


@pytest.fixture(scope="module")
def digit_db_bs8() -> CharFingerprintDB:
    """Same digit DB but at bs=8 — used for the all-ink regression check
    (the original bug manifested at every bs but bs=8 is the highest pixelation
    level where bug-vs-fix is most visible)."""
    if not Path(FONT_PATH).exists():
        pytest.skip(f"font not available: {FONT_PATH}")
    return CharFingerprintDB.build(
        font_path=FONT_PATH,
        font_size=32,
        block_size=8,
        charset=tuple("0123456789"),
    )


# ---------------------------------------------------------------------------
# 1. DB binary not all-ink (the original bug)
# ---------------------------------------------------------------------------


def test_binary_fingerprints_not_all_ink(digit_db: CharFingerprintDB) -> None:
    """The bug to prevent: per-character binary mean must NOT collapse to 1.0."""
    bin_fp = digit_db.binary_fingerprints
    assert bin_fp.shape == digit_db.fingerprints.shape
    # Mean ink ratio per (char, variant) — every cell at 1.0 would be the bug.
    means = bin_fp.mean(axis=2)
    # No single (char, variant) should be fully ink or fully blank.
    assert (means < 0.99).all(), (
        f"some fingerprints are nearly all-ink (Phase 5/6 regression): "
        f"max mean={means.max():.3f}, charset={digit_db.charset}"
    )
    assert (means > 0.01).all(), (
        f"some fingerprints are nearly all-blank: min mean={means.min():.3f}"
    )
    # Globally the mean should be in a healthy mid-range — Otsu on normal
    # glyphs gives roughly ink-fraction matching the rendered character.
    overall_mean = float(means.mean())
    assert 0.1 < overall_mean < 0.7, (
        f"overall ink ratio {overall_mean:.3f} is suspicious; "
        f"hard 0.15 threshold gave ~1.0, no-ink would give ~0.0"
    )


def test_binary_fingerprints_not_all_ink_bs8(digit_db_bs8: CharFingerprintDB) -> None:
    """Same regression guard at bs=8 — pre-fix this gave every char a
    mean ink ratio of ~1.0 because pixelated DB ink density is uniformly
    above 0.15 in nearly every cell."""
    bin_fp = digit_db_bs8.binary_fingerprints
    means = bin_fp.mean(axis=2)
    overall_mean = float(means.mean())
    # The original 0.15 threshold gave ~1.0; post-fix Otsu gives ~0.4 mid-range.
    assert overall_mean < 0.85, (
        f"bs=8 binary fingerprint mean {overall_mean:.3f} is too close to 1.0 — "
        f"pre-T103 hard-threshold-0.15 regression?"
    )
    # Every char should have at least some 0 cells (background).
    assert (means < 0.99).all(), "some bs=8 fingerprints are all-ink"


# ---------------------------------------------------------------------------
# 2. Different characters get different binary fingerprints
# ---------------------------------------------------------------------------


def test_binary_fingerprints_distinguishes_digits(digit_db: CharFingerprintDB) -> None:
    """Two visually different digits must produce different binary fingerprints.

    Pre-fix the binary channel was a constant for every digit at coarse bs,
    so '0' vs '1' were bitwise identical.  Post-fix they should differ in
    a non-trivial number of cells in at least one variant.
    """
    bin_fp = digit_db.binary_fingerprints
    idx0 = digit_db.charset.index("0")
    idx1 = digit_db.charset.index("1")
    idx7 = digit_db.charset.index("7")

    # For each pair, the variant-0 binary fingerprints should differ.
    pairs = [(idx0, idx1), (idx0, idx7), (idx1, idx7)]
    for ai, bi in pairs:
        diff_cells = int(np.sum(bin_fp[ai, 0] != bin_fp[bi, 0]))
        assert diff_cells > 0, (
            f"DB binary fingerprints for {digit_db.charset[ai]!r} and "
            f"{digit_db.charset[bi]!r} are identical (binary channel useless)"
        )

    # Strong contract: '0' and '1' should differ on at least 5% of cells
    # (the binary channel needs *real* discriminative power, not just a
    # 1-cell difference).
    feat_size = bin_fp.shape[2]
    diff_01 = int(np.sum(bin_fp[idx0, 0] != bin_fp[idx1, 0]))
    assert diff_01 / feat_size >= 0.05, (
        f"'0' vs '1' binary differs on only {diff_01}/{feat_size} cells "
        f"({diff_01 / feat_size:.1%}); binary channel barely discriminative"
    )


# ---------------------------------------------------------------------------
# 3. Lazy cache works (second access reuses cached array)
# ---------------------------------------------------------------------------


def test_binary_fingerprints_lazy_cache(digit_db: CharFingerprintDB) -> None:
    # First access populates the cache, subsequent accesses must return the
    # same object (identity, not just equality).
    first = digit_db.binary_fingerprints
    second = digit_db.binary_fingerprints
    assert first is second, "binary_fingerprints should be cached after first access"
    # And the private field is in sync.
    assert digit_db._binary_fingerprints is first


# ---------------------------------------------------------------------------
# 4. Shape & dtype invariants
# ---------------------------------------------------------------------------


def test_binary_fingerprints_shape_and_dtype(digit_db: CharFingerprintDB) -> None:
    bin_fp = digit_db.binary_fingerprints
    assert bin_fp.shape == digit_db.fingerprints.shape, (
        f"shape mismatch: binary={bin_fp.shape} vs raw={digit_db.fingerprints.shape}"
    )
    assert bin_fp.dtype == np.float32


# ---------------------------------------------------------------------------
# 5. Strictly binary values
# ---------------------------------------------------------------------------


def test_binary_fingerprints_values_are_binary(digit_db: CharFingerprintDB) -> None:
    bin_fp = digit_db.binary_fingerprints
    unique_vals = np.unique(bin_fp)
    # Should only contain {0.0, 1.0} (or a subset if a glyph is all-blank,
    # but the not_all_ink test rules that out).
    assert set(unique_vals.tolist()).issubset({0.0, 1.0}), (
        f"binary fingerprints contain non-binary values: {unique_vals}"
    )


# ---------------------------------------------------------------------------
# 6. Convention matches query path (1.0 = ink)
# ---------------------------------------------------------------------------


def test_binary_fingerprints_ink_convention(digit_db: CharFingerprintDB) -> None:
    """1.0 must mean ink (dark glyph stroke), 0.0 must mean background.

    The query side ``_image_to_feature_binarized`` returns ``array / 255.0``
    where the ``255`` slot = ink (after Otsu).  If the DB convention flips,
    every binary MSE doubles in the wrong direction.

    Sanity proxy: for a typical digit, the per-character binary ink ratio
    should be roughly correlated with the per-character raw ink ratio.
    A character with more raw ink should have more 1.0 cells in binary.
    """
    bin_fp = digit_db.binary_fingerprints
    raw_fp = digit_db.fingerprints
    raw_means = raw_fp.mean(axis=(1, 2))
    bin_means = bin_fp.mean(axis=(1, 2))
    # Pearson correlation (positive means same direction = matching convention)
    corr = float(np.corrcoef(raw_means, bin_means)[0, 1])
    assert corr > 0.5, (
        f"binary ink ratio uncorrelated with raw ink ratio (corr={corr:.3f}); "
        f"likely an inverted convention (0=ink instead of 1=ink)"
    )
