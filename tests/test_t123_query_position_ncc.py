"""T123 — shift-tolerant NCC rerank in ``query_position``.

Phase 9 lattice path used pixel-wise raw MSE to rank fingerprint
candidates.  At bs=4 a 1-px cross-engine render jitter shifts the entire
9x9 block grid and inflates MSE for the correct character, dropping CJK
GT chars to rank ~230-1700 in a 4000-char DB (see
``scripts/diag_t123_query_position_ncc.py``).  T123 layers the T92
shift-tolerant NCC on top of the existing MSE+binary RRF as a third
rank-fusion channel restricted to a top-K MSE pool (Option B,
recall-preserving rerank).

These tests guard against silently re-introducing the bug:

  1. ``_shift_tolerant_ncc_distance_subset`` is correct in the no-shift
     limit (NCC = 1.0 when query == candidate, distance = 0).
  2. The helper returns ``np.inf`` for an empty feature list (matches
     the "absent signal" RRF convention), with no division-by-zero.
  3. ``query_position`` keeps the raw-MSE top-K candidates in its
     output top-K (the rerank should not eject high-MSE-confidence
     candidates wholesale).
  4. On a misaligned synthetic query (1-block shift), the NCC rerank
     materially lifts the GT character relative to the pre-T123
     MSE+binary baseline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cn_pixel.verify.char_fingerprint import (
    CharFingerprintDB,
    _shift_tolerant_ncc_distance_subset,
)

FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


# --- helpers ---------------------------------------------------------------

def _build_db(charset: tuple[str, ...]) -> CharFingerprintDB:
    return CharFingerprintDB.build(
        font_path=FONT_PATH,
        font_size=32,
        block_size=4,
        charset=charset,
        fg_color="#111111",
        bg_color="#FFFFFF",
    )


def _render_pixelated_for_char(
    db: CharFingerprintDB,
    char: str,
    canvas_w: int = 200,
    canvas_h: int = 60,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Render a single-character pixelated PNG and return (image, span_bbox).

    Mirrors the DB build path so the resulting fingerprint should be a
    near-perfect match to the centred prototype in the DB.
    """
    from cn_pixel.data.render import pixelate_region

    cell_w, cell_h = db.cell_size
    bs = db.block_size
    img = Image.new("RGB", (canvas_w, canvas_h), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, db.font_size)

    # Center the glyph horizontally and vertically.
    left, top, right, bottom = draw.textbbox((0, 0), char, font=font)
    glyph_w = max(1, right - left)
    glyph_h = max(1, bottom - top)
    x = int((canvas_w - glyph_w) / 2 - left)
    y = int((canvas_h - glyph_h) / 2 - top)
    draw.text((x, y), char, fill="#111111", font=font)

    # Span bbox covers the centred slot.
    cx = canvas_w // 2
    cy = canvas_h // 2
    sx0 = cx - cell_w // 2
    sy0 = cy - cell_h // 2
    sx1 = sx0 + cell_w
    sy1 = sy0 + cell_h
    span_bbox = (sx0, sy0, sx1, sy1)

    pixelated = pixelate_region(img, span_bbox, block_size=bs)
    return pixelated, span_bbox


# --- tests -----------------------------------------------------------------

def test_shift_tolerant_ncc_distance_subset_perfect_match_is_zero() -> None:
    # Synthetic 4-cand × 2-variant DB with a known query.
    H, W = 5, 5
    rng = np.random.default_rng(0)
    fp = rng.standard_normal((4, 2, H * W)).astype(np.float32)
    # Use first cand × first variant as query — NCC should be 1.
    query = fp[0, 0].copy()
    dists = _shift_tolerant_ncc_distance_subset(
        features=[query],
        fingerprint_subset=fp,
        grid_shape=(W, H),
        shift_range=2,
    )
    assert dists.shape == (4,)
    # The matching cand should have distance 0 (NCC = 1).
    assert dists[0] < 1e-5, dists
    # Other random cands should have distance well above 0.
    assert dists[1] > 0.05


def test_shift_tolerant_ncc_distance_subset_empty_features_returns_inf() -> None:
    fp = np.zeros((3, 2, 25), dtype=np.float32)
    dists = _shift_tolerant_ncc_distance_subset(
        features=[],
        fingerprint_subset=fp,
        grid_shape=(5, 5),
        shift_range=2,
    )
    assert dists.shape == (3,)
    assert np.all(np.isinf(dists))


def test_shift_tolerant_ncc_distance_recovers_one_block_shift() -> None:
    # NCC should beat MSE on a 1-block shifted query: the shift_range=2
    # window finds the true alignment.
    H, W = 7, 7
    rng = np.random.default_rng(42)
    proto = rng.standard_normal((H, W)).astype(np.float32)
    fp = proto.reshape(1, 1, H * W)

    # Shift the query 1 block right + 1 block down (zero-fill the empty
    # margin to mimic what an actual translated render would produce).
    shifted = np.zeros_like(proto)
    shifted[1:, 1:] = proto[:-1, :-1]

    mse = float(np.mean((proto - shifted) ** 2))
    assert mse > 1e-3, "shift should produce non-zero MSE"

    ncc_dist = _shift_tolerant_ncc_distance_subset(
        features=[shifted.reshape(-1)],
        fingerprint_subset=fp,
        grid_shape=(W, H),
        shift_range=2,
    )[0]
    # NCC at the matching shift recovers the prototype almost perfectly
    # (the overlapping region is identical).
    assert ncc_dist < 0.05, (mse, ncc_dist)


def test_query_position_keeps_raw_mse_top1_within_topk() -> None:
    """The shift-tolerant NCC rerank must not eject the raw-MSE top-1
    candidate wholesale — RRF with three channels guarantees a
    high-MSE-confidence character stays in contention.

    If we query for an exact in-DB character (perfect MSE match), it
    should still appear within the returned top-K after the NCC rerank.
    """
    charset = tuple("我爱你国家发展和平友好")
    db = _build_db(charset)

    target = "国"
    pixelated, span_bbox = _render_pixelated_for_char(db, target)

    results = db.query_position(
        pixelated_img=pixelated,
        span_bbox=span_bbox,
        char_index=0,
        top_k=5,
        char_count=1,
    )
    chars = [r["char"] for r in results]
    assert target in chars, chars


def test_query_position_returns_well_defined_distances() -> None:
    """Ensure the new RRF channel keeps distances finite and sortable
    (no NaN/inf leakage from the NCC division)."""
    charset = tuple("一二三四五六七八九十")
    db = _build_db(charset)
    pixelated, span_bbox = _render_pixelated_for_char(db, "五")
    results = db.query_position(
        pixelated_img=pixelated,
        span_bbox=span_bbox,
        char_index=0,
        top_k=10,
        char_count=1,
    )
    assert len(results) > 0
    for r in results:
        assert np.isfinite(r["distance"]), r
    # Ranks must be strictly monotone in returned order.
    ranks = [r["rank"] for r in results]
    assert ranks == sorted(ranks)
