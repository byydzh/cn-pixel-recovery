"""T-Ch2 (Phase 10) — stroke channel wiring restoration regression tests.

Background
----------
The Phase 9 channel audit (see ``notebooks/19_channel_architecture_audit.ipynb``
Ch2 section) found that ``stroke_log_lik`` was identically 0 across all 2648
candidates in the 210-sample P-path trace dump.  Root cause was a two-layer
wiring bug:

  1. ``scripts/eval_wechat_pipeline.py`` only built ``stroke_db`` when the
     CLI flag ``--use-stroke`` was set (which toggles the Phase 6 T55
     *candidate-injection* channel).  Phase 9 runs did not pass that flag,
     so ``stroke_db=None`` reached ``decode_span`` and the Phase 7 T93
     log-likelihood channel short-circuited to ``stroke_log_lik=0.0`` for
     every candidate (see ``decode_span`` Step 4 ``stroke_channel_active``
     check).
  2. ``DecodeConfig.w_stroke`` was set to ``0.0`` in T120 as a symptom patch
     when the stroke channel was seen to produce only zeros.  Even if layer
     (1) had been fixed, the joint log-posterior would have ignored the
     stroke term.

The fix restores ``w_stroke=1.0`` (Phase 7 T94 design default) and builds
``stroke_db`` in the eval script whenever ``use_stroke_channel`` is on —
independent of the T55 candidate-injection flag.

These tests pin the behaviour so neither half of the wiring bug can silently
come back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cn_pixel.decode.span_decoder import DecodeConfig
from cn_pixel.verify.char_fingerprint import CharFingerprintDB
from cn_pixel.verify.stroke_features import (
    StrokeFeatureDB,
    score_candidate_stroke_log_likelihood,
)
from cn_pixel.data.render import render_single_line, pixelate_region


FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


# ---------------------------------------------------------------------------
# Shared fixtures — tiny in-memory fingerprint + stroke DB over 3 CJK chars.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_fp_db() -> CharFingerprintDB:
    if not Path(FONT_PATH).exists():
        pytest.skip(f"font not available: {FONT_PATH}")
    # Pick three visually distinct CJK characters so stroke similarities span
    # a real range (not three near-duplicates that collapse to similar vectors).
    charset = ("解", "张", "菊")
    return CharFingerprintDB.build(
        font_path=FONT_PATH,
        font_size=32,
        block_size=4,
        charset=charset,
    )


@pytest.fixture(scope="module")
def tiny_stroke_db(tiny_fp_db: CharFingerprintDB) -> StrokeFeatureDB:
    return StrokeFeatureDB.build_multivariant_from_fingerprint_db(tiny_fp_db)


def _render_pixelated_for(
    fp_db: CharFingerprintDB,
    text: str,
    block_size: int,
) -> tuple[Image.Image, tuple[int, int, int, int], dict]:
    """Render *text* and pixelate its glyph region — returns (img, bbox, render_params).

    The bbox is the pixelated span; ``render_params`` matches the contract
    expected by the stroke scoring helper (``font_path`` / ``font_size`` /
    ``block_size`` / ``span_bbox`` / ``template_text`` / ``mask_start`` /
    ``mask_end``).
    """
    from cn_pixel.data.render import RenderConfig

    config = RenderConfig(
        font_path=fp_db.font_path,
        font_size=fp_db.font_size,
        bg_color=fp_db.bg_color,
        text_color=fp_db.fg_color,
    )
    render = render_single_line(text=text, config=config)
    img = render.image
    left, top, right, bottom = render.text_bbox
    pixelated = pixelate_region(img, (left, top, right, bottom), block_size=block_size)
    render_params = {
        "font_path": fp_db.font_path,
        "font_size": fp_db.font_size,
        "block_size": block_size,
        "bg_color": fp_db.bg_color,
        "fg_color": fp_db.fg_color,
        "template_text": text,
        "mask_start": 0,
        "mask_end": len(text),
        "span_bbox": [left, top, right, bottom],
    }
    return pixelated, (left, top, right, bottom), render_params


# ---------------------------------------------------------------------------
# 1. DecodeConfig default: stroke channel weight must be 1.0 (T-Ch2 restore).
# ---------------------------------------------------------------------------


def test_w_stroke_default_is_one():
    """Phase 10 T-Ch2 restored w_stroke=1.0 (Phase 7 T94 design).  If someone
    silently drops it back to 0.0 to paper over a channel regression, this
    guard fails."""
    cfg = DecodeConfig()
    assert cfg.w_stroke == pytest.approx(1.0), (
        "w_stroke must be 1.0 (Phase 7 T94 design default); "
        "do not drop to 0.0 as a workaround — fix the wiring instead."
    )
    # Sister switch — the T93 log-lik channel must be on by default too,
    # otherwise stroke_db would be built but never consulted.
    assert cfg.use_stroke_channel is True


# ---------------------------------------------------------------------------
# 2. Score function produces non-zero log-liks and >1 distinct values over
#    a small 3-char charset when fed a real pixelated image.  This is the
#    direct regression guard against "stroke_log_lik ≡ 0 for every candidate".
# ---------------------------------------------------------------------------


def test_stroke_log_lik_nonzero_and_distinct(tiny_fp_db, tiny_stroke_db):
    """A live stroke_db + real pixelated query image must yield log-liks
    that vary per candidate (else the channel carries no information)."""
    pixelated, span_bbox, render_params = _render_pixelated_for(
        tiny_fp_db, "解张菊", block_size=4,
    )

    log_liks: list[float] = []
    sims: list[float] = []
    for cand in ("解", "张", "菊"):
        # Single-character scoring: match position 0 of the full pixelated span.
        # score_candidate_stroke_log_likelihood needs the *span* bbox so we give
        # it the single-char slice of the full span.
        char_width = (span_bbox[2] - span_bbox[0]) / 3.0
        pos0_bbox = (
            int(span_bbox[0]),
            int(span_bbox[1]),
            int(span_bbox[0] + char_width),
            int(span_bbox[3]),
        )
        per_cand_params = {
            **render_params,
            "span_bbox": list(pos0_bbox),
            "mask_start": 0,
            "mask_end": 1,
        }
        out = score_candidate_stroke_log_likelihood(
            candidate=cand,
            pixelated_img=pixelated,
            render_params=per_cand_params,
            stroke_db=tiny_stroke_db,
            fp_db=tiny_fp_db,
            noise_sigma=0.3,
            span_bbox=pos0_bbox,
        )
        log_liks.append(float(out["log_likelihood"]))
        sims.append(float(out["stroke_similarity"]))

    # Regression guard: no candidate should hit log_lik==0 if the DB and the
    # pixelated image both carry real stroke signal.  The previous bug made
    # *every* candidate emit 0.0 — this test catches any revival of that path.
    assert not all(abs(x) < 1e-12 for x in log_liks), (
        f"stroke_log_lik all zero across candidates: {log_liks} "
        f"(sim={sims}) — wiring bug is back"
    )
    # At least 2 distinct log_lik values across the 3 distinct characters:
    # if they all collapse to the same value, the function is not using
    # per-candidate DB lookup (another failure mode the audit flagged).
    distinct = {round(x, 6) for x in log_liks}
    assert len(distinct) >= 2, (
        f"stroke_log_lik produced only {len(distinct)} distinct value(s) "
        f"across 3 different candidates: {log_liks}"
    )


# ---------------------------------------------------------------------------
# 3. GT candidate must win against wrong candidates on the stroke channel
#    alone (sim closer to 1 → log_lik closer to 0).  This is the "stroke
#    channel carries signal" sanity check — if GT doesn't come out on top,
#    the feature or the DB is broken.
# ---------------------------------------------------------------------------


def test_stroke_log_lik_ranks_gt_top_on_distinct_chars(tiny_fp_db, tiny_stroke_db):
    pixelated, span_bbox, render_params = _render_pixelated_for(
        tiny_fp_db, "解张菊", block_size=4,
    )

    char_width = (span_bbox[2] - span_bbox[0]) / 3.0
    ranks: list[int] = []
    for pos, gt_char in enumerate(("解", "张", "菊")):
        pos_bbox = (
            int(span_bbox[0] + pos * char_width),
            int(span_bbox[1]),
            int(span_bbox[0] + (pos + 1) * char_width),
            int(span_bbox[3]),
        )
        per_cand_params = {
            **render_params,
            "span_bbox": list(pos_bbox),
            "mask_start": pos,
            "mask_end": pos + 1,
        }
        scores: dict[str, float] = {}
        for cand in ("解", "张", "菊"):
            out = score_candidate_stroke_log_likelihood(
                candidate=cand,
                pixelated_img=pixelated,
                render_params=per_cand_params,
                stroke_db=tiny_stroke_db,
                fp_db=tiny_fp_db,
                noise_sigma=0.3,
                span_bbox=pos_bbox,
            )
            scores[cand] = float(out["log_likelihood"])
        # Rank of GT char (0 = best, higher log_lik = better).
        sorted_cands = sorted(scores.items(), key=lambda kv: -kv[1])
        rank = [c for c, _ in sorted_cands].index(gt_char)
        ranks.append(rank)

    # Sanity: on 3 visually-distinct chars + a controlled render, GT should
    # at least make top-2 on every position.  (Top-1 on all three would be
    # too strict for bs=4 with only 16-D gradient features — allow rank 1.)
    assert max(ranks) <= 1, (
        f"GT stroke rank too deep on distinct chars: ranks={ranks} — "
        f"stroke feature has no discriminative signal"
    )
