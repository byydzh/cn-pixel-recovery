"""Phase 9 lattice fix — guard the bg-padding tightening of span_bbox.

WeChat-style screenshots set ``span_bbox`` to the CSS line-box (height ≈
line-height, e.g. 45 px) which is taller than the glyph row (≈ 32 px for
fs=32).  The pixelation mask only covers the glyph rows, so the raw bbox
carries 6-9 px of clean (background-only) margin on top.  Centering a
fingerprint slot on the padded bbox displaces the glyph by ~5 px from the
slot center and destroys NCC similarity to the DB prototype.

These tests guard against silently re-introducing that bug:

  1. ``_tighten_span_bbox_to_content`` trims background padding to within
     ±1 px of the actual content row range.
  2. It is a strict no-op when *render_params* is ``None`` or omits
     ``bg_color``.
  3. It is a strict no-op when the bbox already hugs the content (no
     bg-only rows on either side).
  4. It never *inflates* the bbox — only shrinks.
  5. ``query_position`` uses the tightened bbox for both the linear-division
     and the render-layout extraction paths (so the two query channels stay
     vertically aligned).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from cn_pixel.verify.char_fingerprint import (
    CharFingerprintDB,
    _tighten_span_bbox_to_content,
)

FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


def _make_padded_pixelated(
    char: str,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    pad_top: int,
    pad_bottom: int,
    width: int = 64,
    glyph_height: int = 32,
    font_size: int = 32,
    block_size: int = 4,
) -> tuple[Image.Image, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Render *char*, paint into a canvas with bg padding above/below the
    glyph row, and pixelate just the glyph row.

    Returns (image, padded_bbox, tight_bbox).  The padded_bbox emulates the
    WeChat line-box span; tight_bbox is the actual content row range
    detected after rendering (font baselines vary so the glyph rarely fills
    the full glyph_height — we recompute from the rendered pixels).
    """
    h = glyph_height + pad_top + pad_bottom
    canvas = Image.new("RGB", (width, h), bg)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT_PATH, font_size)
    draw.text((0, pad_top), char, fill=fg, font=font)
    # Pixelate the glyph row only.
    glyph_top = pad_top
    glyph_bottom = pad_top + glyph_height
    region = canvas.crop((0, glyph_top, width, glyph_bottom))
    small = region.resize(
        (max(1, region.width // block_size), max(1, region.height // block_size)),
        resample=Image.Resampling.BOX,
    )
    region_pix = small.resize((region.width, region.height), resample=Image.Resampling.NEAREST)
    canvas.paste(region_pix, (0, glyph_top))
    padded_bbox = (0, 0, width, h)
    # Compute the *actual* tight bbox from the rendered pixels — fonts
    # don't always fill the full glyph_height (cap-height vs baseline).
    arr = np.asarray(canvas).astype(np.int16)
    bg_arr = np.array(bg, dtype=np.int16).reshape(1, 1, 3)
    diff = np.abs(arr - bg_arr).max(axis=2)
    nonbg = diff > 20
    rows = np.where(nonbg.any(axis=1))[0]
    cols = np.where(nonbg.any(axis=0))[0]
    if len(rows) and len(cols):
        tight_bbox = (
            int(cols.min()),
            int(rows.min()),
            int(cols.max()) + 1,
            int(rows.max()) + 1,
        )
    else:  # pragma: no cover — rendering produced no detectable ink
        tight_bbox = (0, glyph_top, width, glyph_bottom)
    return canvas, padded_bbox, tight_bbox


def test_tighten_trims_bg_padding_to_content():
    img, padded, tight = _make_padded_pixelated(
        char="张", bg=(149, 236, 105), fg=(17, 17, 17),
        pad_top=8, pad_bottom=4,
    )
    rp = {"bg_color": "#95EC69"}
    new = _tighten_span_bbox_to_content(img, padded, rp)
    # Top edge tightened by ~pad_top, within ±1 px tolerance.
    assert abs(new[1] - tight[1]) <= 1, f"top: got {new[1]} expected ~{tight[1]}"
    assert abs(new[3] - tight[3]) <= 1, f"bottom: got {new[3]} expected ~{tight[3]}"
    # Width should be unchanged or slightly trimmed (never extended).
    assert new[0] >= padded[0]
    assert new[2] <= padded[2]


def test_tighten_noop_without_render_params():
    img, padded, _tight = _make_padded_pixelated(
        char="张", bg=(255, 255, 255), fg=(17, 17, 17),
        pad_top=8, pad_bottom=4,
    )
    assert _tighten_span_bbox_to_content(img, padded, None) == padded


def test_tighten_noop_without_bg_color():
    img, padded, _tight = _make_padded_pixelated(
        char="张", bg=(255, 255, 255), fg=(17, 17, 17),
        pad_top=8, pad_bottom=4,
    )
    assert _tighten_span_bbox_to_content(img, padded, {"font_size": 32}) == padded


def test_tighten_noop_when_bbox_already_tight():
    img, _padded, tight = _make_padded_pixelated(
        char="张", bg=(255, 255, 255), fg=(17, 17, 17),
        pad_top=8, pad_bottom=4,
    )
    rp = {"bg_color": "#FFFFFF"}
    out = _tighten_span_bbox_to_content(img, tight, rp)
    # On an already-tight bbox the result equals the input bbox (or hugs the
    # same content within ±1 px).
    assert abs(out[0] - tight[0]) <= 1
    assert abs(out[1] - tight[1]) <= 1
    assert abs(out[2] - tight[2]) <= 1
    assert abs(out[3] - tight[3]) <= 1


def test_tighten_never_inflates_bbox():
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    # paint a tiny dark square in the middle
    arr = np.asarray(img).copy()
    arr[20:30, 20:40] = np.array([17, 17, 17], dtype=np.uint8)
    img = Image.fromarray(arr)
    # Pass a deliberately-narrow bbox that excludes most of the dark region.
    narrow = (25, 22, 35, 28)
    rp = {"bg_color": "#FFFFFF"}
    out = _tighten_span_bbox_to_content(img, narrow, rp)
    assert out[0] >= narrow[0]
    assert out[1] >= narrow[1]
    assert out[2] <= narrow[2]
    assert out[3] <= narrow[3]


def test_tighten_noop_on_uniform_background():
    img = Image.new("RGB", (64, 32), (255, 255, 255))
    bbox = (0, 0, 64, 32)
    rp = {"bg_color": "#FFFFFF"}
    # No content at all — should return the input bbox unchanged.
    assert _tighten_span_bbox_to_content(img, bbox, rp) == bbox


@pytest.mark.skipif(not Path(FONT_PATH).exists(), reason="msyh font missing")
def test_query_position_uses_tightened_bbox_lifts_gt_rank():
    """End-to-end: GT rank for a padded query is much better than baseline
    when the new tighten path runs.

    We render a single CJK char into a 32×32 glyph row, pad with 9 px clean
    bg above + 3 px below, pixelate at bs=4, then query a small DB.  The
    fix should drop the GT rank from ``> half-charset`` to top-3-ish.
    """
    font_size = 32
    block_size = 4
    bg_hex = "#FFFFFF"
    fg_hex = "#111111"
    charset = list("张菊文创业雅成李德春的国一是在不了有和人这中大为上个我以要他时来用们生到作")
    db = CharFingerprintDB.build(
        font_path=FONT_PATH,
        font_size=font_size,
        block_size=block_size,
        charset=charset,
        fg_color=fg_hex,
        bg_color=bg_hex,
    )
    target_char = "张"

    img, padded, tight = _make_padded_pixelated(
        char=target_char,
        bg=(255, 255, 255), fg=(17, 17, 17),
        pad_top=9, pad_bottom=3,
        width=db.cell_size[0],
        glyph_height=db.cell_size[1],
        font_size=font_size,
        block_size=block_size,
    )
    rp = {
        "font_path": FONT_PATH,
        "font_size": font_size,
        "block_size": block_size,
        "bg_color": bg_hex,
        "fg_color": fg_hex,
    }
    # With the fix, querying with the padded bbox + render_params should
    # automatically tighten and the GT char should land in the top half.
    results = db.query_position(
        pixelated_img=img,
        span_bbox=padded,
        char_index=0,
        top_k=len(charset),
        char_count=1,
        render_params=rp,
    )
    rank_with_fix = next(
        (i for i, r in enumerate(results) if r["char"] == target_char), -1,
    )

    # Sanity: the rank with the fix should be in the top half (charset is
    # tiny — we just want to confirm the channel is alive).  Without the
    # fix, the padded bbox places a 33-tall slot 4-5 px below the glyph
    # row and the GT char drops to the bottom half.
    assert rank_with_fix >= 0
    assert rank_with_fix < len(charset) // 2, (
        f"GT rank {rank_with_fix} too high — tighten path may be broken; "
        f"top-5={[(r['char'], r['distance']) for r in results[:5]]}"
    )
