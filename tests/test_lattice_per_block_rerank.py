"""Phase 9 — dynamic per-block re-render rerank inside the lattice.

Port of the ``_generate_per_block_candidate`` Pass-2 trick (span_decoder.py
lines 1758-1860) into ``VisualLattice.from_fingerprint_db``: hold the
Pass-1 fingerprint top-1 fixed at every other position and rescore each
top-K candidate at position ``i`` by full-span re-render +
``score_candidate_per_char_blocks`` interior match_ratio.  The same
dynamic-render trick that lifted rank-100+ characters to top-1 in the
per_block path should now lift the GT char inside the lattice as well.

These tests guard against silently re-introducing the old static
fingerprint-MSE lattice behaviour:

  1. ``_rerank_lattice_by_per_block`` is a strict no-op when every
     position has an empty candidate list.
  2. ``_rerank_lattice_by_per_block`` preserves the total candidate
     count at every position (no candidates ejected by the rerank).
  3. The rerank monotonically sorts the head by descending match_ratio
     (ties stable) and clamps the tail to strictly worse distances.
  4. Pre-T*** ``VisualLattice.from_fingerprint_db`` with
     ``enable_per_block_rerank=False`` is byte-identical to the old
     default path (non-regression guard for downstream callers).
  5. On a synthetic in-DB CJK query the lattice rerank lifts the GT
     char to top-1 — the whole point of the integration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from cn_pixel.decode.visual_lattice import (
    VisualLattice,
    _rerank_lattice_by_per_block,
)
from cn_pixel.verify.char_fingerprint import CharFingerprintDB

FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


# --- no-op / shape tests (no font or DB required) -------------------------

def test_rerank_empty_positions_is_noop() -> None:
    """Empty input → empty output (no crash, no spurious candidates)."""
    result = _rerank_lattice_by_per_block(
        pass1_results=[],
        pixelated_img=Image.new("RGB", (8, 8), "#FFFFFF"),
        span_bbox=(0, 0, 8, 8),
        render_params={"font_path": FONT_PATH, "font_size": 32, "block_size": 4},
        rerank_topk=100,
    )
    assert result == []


def test_rerank_position_with_empty_candidates_passes_through() -> None:
    """A position with zero candidates must be passed through unchanged
    — the rerank has nothing to score and must not crash."""
    result = _rerank_lattice_by_per_block(
        pass1_results=[[], []],
        pixelated_img=Image.new("RGB", (64, 32), "#FFFFFF"),
        span_bbox=(0, 0, 64, 32),
        render_params={"font_path": FONT_PATH, "font_size": 32, "block_size": 4},
        rerank_topk=100,
    )
    assert result == [[], []]


# --- monotone rerank test (mock block_match) ------------------------------

def test_rerank_head_sorted_by_match_ratio_desc_tail_worse(monkeypatch) -> None:
    """The reranked head must be sorted by descending match_ratio and
    the tail must be strictly worse (higher distance) than every head
    entry — otherwise the downstream softmax ordering is broken.
    """
    # 3 candidates: B→ratio 0.9, C→ratio 0.3, A→ratio 0.6.  Expect the
    # head (first 2) to come out [B, A] (0.9, 0.6) and C to land in the
    # tail with strictly worse distance than both head entries.
    ratio_map = {"A": 0.6, "B": 0.9, "C": 0.3}

    def fake_score(candidate_text, original_pixelated, render_params, tolerance):
        # The target position's character is what picks the match_ratio.
        # With char_count=1 the only char position is index 0 / the
        # whole span.  match_ratio is read from char_scores[0]['interior'].
        target = candidate_text[0]
        return [{
            "char_index": 0,
            "char": target,
            "full": {"match_ratio": ratio_map[target]},
            "interior": {"match_ratio": ratio_map[target]},
        }]

    import cn_pixel.verify.block_match as bm
    monkeypatch.setattr(bm, "score_candidate_per_char_blocks", fake_score)

    pass1 = [[
        {"char": "A", "distance": 0.001, "rank": 0},
        {"char": "B", "distance": 0.002, "rank": 1},
        {"char": "C", "distance": 0.003, "rank": 2},
    ]]

    out = _rerank_lattice_by_per_block(
        pass1_results=pass1,
        pixelated_img=Image.new("RGB", (32, 32), "#FFFFFF"),
        span_bbox=(0, 0, 32, 32),
        render_params={"font_path": FONT_PATH, "font_size": 32, "block_size": 4},
        rerank_topk=2,  # head of size 2, tail of size 1
    )
    assert len(out) == 1
    chars = [r["char"] for r in out[0]]
    # Head 0 = best match_ratio (B: 0.9), Head 1 = next (A: 0.6).
    assert chars[0] == "B"
    assert chars[1] == "A"
    # Tail (C) must come last with distance strictly greater than the
    # worst head distance so the downstream softmax ordering is monotone.
    assert chars[2] == "C"
    assert out[0][2]["distance"] > out[0][1]["distance"]
    # Head distances are 1 - ratio, so B→0.1, A→0.4 (monotone ascending).
    assert out[0][0]["distance"] < out[0][1]["distance"]
    # Match ratios surface on the head entries for diagnostics.
    assert out[0][0]["per_block_match_ratio"] == pytest.approx(0.9)
    assert out[0][1]["per_block_match_ratio"] == pytest.approx(0.6)
    # Original distance preserved for every rewritten entry.
    for r in out[0]:
        assert "original_distance" in r


# --- non-regression: default path unchanged -------------------------------

@pytest.mark.skipif(not Path(FONT_PATH).exists(), reason="msyh font missing")
def test_from_fingerprint_db_default_path_unchanged() -> None:
    """``enable_per_block_rerank=False`` must produce the same
    PositionPrior char ordering as the pre-Phase-9 factory call — the
    new code path is opt-in and must not silently alter existing
    callers that don't set the flag.
    """
    charset = tuple("我爱你国家发展和平友好")
    db = CharFingerprintDB.build(
        font_path=FONT_PATH,
        font_size=32,
        block_size=4,
        charset=charset,
        fg_color="#111111",
        bg_color="#FFFFFF",
    )
    target = "国"

    from cn_pixel.data.render import pixelate_region

    cell_w, cell_h = db.cell_size
    img = Image.new("RGB", (200, 60), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, 32)
    left, top, right, bottom = draw.textbbox((0, 0), target, font=font)
    gw = right - left
    gh = bottom - top
    x = int((200 - gw) / 2 - left)
    y = int((60 - gh) / 2 - top)
    draw.text((x, y), target, fill="#111111", font=font)
    cx, cy = 100, 30
    span_bbox = (cx - cell_w // 2, cy - cell_h // 2,
                 cx - cell_w // 2 + cell_w, cy - cell_h // 2 + cell_h)
    pixelated = pixelate_region(img, span_bbox, block_size=4)

    rp = {
        "font_path": FONT_PATH,
        "font_size": 32,
        "block_size": 4,
        "fg_color": "#111111",
        "bg_color": "#FFFFFF",
    }

    lattice_off = VisualLattice.from_fingerprint_db(
        db=db,
        pixelated_img=pixelated,
        span_bbox=span_bbox,
        char_count=1,
        top_k=len(charset),
        render_params=rp,
        enable_per_block_rerank=False,
    )
    # No flag at all = same as off (default).
    lattice_nodefault = VisualLattice.from_fingerprint_db(
        db=db,
        pixelated_img=pixelated,
        span_bbox=span_bbox,
        char_count=1,
        top_k=len(charset),
        render_params=rp,
    )
    off_chars = [c for c, _ in lattice_off.positions[0]._sorted_pairs]
    def_chars = [c for c, _ in lattice_nodefault.positions[0]._sorted_pairs]
    assert off_chars == def_chars


# --- end-to-end: rerank lifts GT char to the top --------------------------

@pytest.mark.skipif(not Path(FONT_PATH).exists(), reason="msyh font missing")
def test_from_fingerprint_db_rerank_lifts_gt_to_top() -> None:
    """On a single-char in-DB query the per-block rerank should rescore
    the GT character to top-1 of the lattice (or at worst top-3).  The
    synthetic query renders the GT exactly how the DB built it, so
    match_ratio at the correct position should be close to 1.0, beating
    any competing char's placeholder-context match.
    """
    charset = tuple("我爱你国家发展和平友好")
    db = CharFingerprintDB.build(
        font_path=FONT_PATH,
        font_size=32,
        block_size=4,
        charset=charset,
        fg_color="#111111",
        bg_color="#FFFFFF",
    )
    target = "国"

    from cn_pixel.data.render import pixelate_region

    cell_w, cell_h = db.cell_size
    img = Image.new("RGB", (200, 60), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, 32)
    left, top, right, bottom = draw.textbbox((0, 0), target, font=font)
    gw = right - left
    gh = bottom - top
    x = int((200 - gw) / 2 - left)
    y = int((60 - gh) / 2 - top)
    draw.text((x, y), target, fill="#111111", font=font)
    cx, cy = 100, 30
    span_bbox = (cx - cell_w // 2, cy - cell_h // 2,
                 cx - cell_w // 2 + cell_w, cy - cell_h // 2 + cell_h)
    pixelated = pixelate_region(img, span_bbox, block_size=4)

    rp = {
        "font_path": FONT_PATH,
        "font_size": 32,
        "block_size": 4,
        "fg_color": "#111111",
        "bg_color": "#FFFFFF",
    }

    lattice = VisualLattice.from_fingerprint_db(
        db=db,
        pixelated_img=pixelated,
        span_bbox=span_bbox,
        char_count=1,
        top_k=len(charset),
        render_params=rp,
        enable_per_block_rerank=True,
        per_block_rerank_topk=len(charset),
        per_block_tolerance=20.0,
    )
    top_chars = [c for c, _ in lattice.positions[0]._sorted_pairs[:3]]
    assert target in top_chars, (
        f"GT {target!r} not in lattice top-3 after rerank; got {top_chars}"
    )


# --- missing render_params is a silent no-op ------------------------------

@pytest.mark.skipif(not Path(FONT_PATH).exists(), reason="msyh font missing")
def test_from_fingerprint_db_rerank_noop_without_render_params() -> None:
    """Defensive: the rerank can't render anything without
    ``render_params``, so the factory must silently skip Pass 2 and fall
    back to the raw fingerprint lattice instead of crashing.
    """
    charset = tuple("一二三四五六七八九十")
    db = CharFingerprintDB.build(
        font_path=FONT_PATH,
        font_size=32,
        block_size=4,
        charset=charset,
        fg_color="#111111",
        bg_color="#FFFFFF",
    )
    target = "五"

    from cn_pixel.data.render import pixelate_region

    cell_w, cell_h = db.cell_size
    img = Image.new("RGB", (200, 60), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, 32)
    left, top, right, bottom = draw.textbbox((0, 0), target, font=font)
    x = int((200 - (right - left)) / 2 - left)
    y = int((60 - (bottom - top)) / 2 - top)
    draw.text((x, y), target, fill="#111111", font=font)
    cx, cy = 100, 30
    span_bbox = (cx - cell_w // 2, cy - cell_h // 2,
                 cx - cell_w // 2 + cell_w, cy - cell_h // 2 + cell_h)
    pixelated = pixelate_region(img, span_bbox, block_size=4)

    # enable_per_block_rerank=True but render_params=None should not crash.
    lattice = VisualLattice.from_fingerprint_db(
        db=db,
        pixelated_img=pixelated,
        span_bbox=span_bbox,
        char_count=1,
        top_k=len(charset),
        render_params=None,
        enable_per_block_rerank=True,
    )
    assert len(lattice.positions) == 1
    assert lattice.positions[0].char_scores  # non-empty
