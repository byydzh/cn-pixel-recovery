"""Smoke test for per-block matching integration (_generate_per_block_candidate + score_candidate_per_block).

NO LLM/VLM calls. Tests only the visual per-block matching path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project src to path
SRC = str(Path(__file__).resolve().parent.parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from PIL import Image

from cn_pixel.verify.char_fingerprint import CharFingerprintDB
from cn_pixel.verify.block_match import score_candidate_per_block
from cn_pixel.decode.span_decoder import _generate_per_block_candidate

# Paths
PROJECT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT / "data" / "cache" / "char_fingerprint" / "msyh_font28_block3_fg111111_bgFFFFFF_charset3000_task33.npz"
JSONL_PATH = PROJECT / "data" / "synthetic" / "formal_v2_semantic" / "test_b3_short.jsonl"


def load_samples(path: Path, n: int = 3) -> list[dict]:
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            samples.append(json.loads(line))
            if len(samples) >= n:
                break
    return samples


def build_render_params(sample: dict) -> dict:
    return {
        "font_path": sample["font_path"],
        "font_size": sample["font_size"],
        "block_size": sample["block_size"],
        "bg_color": "#FFFFFF",
        "fg_color": "#111111",
        "template_text": sample["text"],
        "mask_start": sample["mask_start"],
        "mask_end": sample["mask_end"],
        "span_bbox": list(sample["span_bbox"]),
    }


def main():
    print("=" * 70)
    print("SMOKE TEST: Per-block matching integration")
    print("=" * 70)

    # Load fingerprint DB
    print(f"\nLoading fingerprint DB from:\n  {DB_PATH}")
    db = CharFingerprintDB.load(DB_PATH)
    print(f"  charset size = {len(db.charset)}, block_size = {db.block_size}")

    # Load samples
    print(f"\nLoading samples from:\n  {JSONL_PATH}")
    samples = load_samples(JSONL_PATH, n=3)
    print(f"  Loaded {len(samples)} samples")

    n_correct = 0
    n_total = len(samples)

    for i, sample in enumerate(samples):
        sid = sample["id"]
        text = sample["text"]
        ms = sample["mask_start"]
        me = sample["mask_end"]
        gt_span = text[ms:me]
        char_count = me - ms
        span_bbox = tuple(sample["span_bbox"])

        # Load pixelated image
        pix_path = PROJECT / sample["pixelated_image"]
        pix_img = Image.open(pix_path).convert("RGB")

        render_params = build_render_params(sample)

        print(f"\n{'─' * 70}")
        print(f"Sample {i+1}/{n_total}  id={sid}")
        print(f"  GT span      : '{gt_span}' (len={char_count})")
        print(f"  span_bbox    : {span_bbox}")
        print(f"  mask_range   : [{ms}, {me})")

        # ── Test 1: _generate_per_block_candidate ──
        print(f"\n  [1] _generate_per_block_candidate(top_k=200, tolerance=3.0) ...")
        pb_candidate = _generate_per_block_candidate(
            fingerprint_db=db,
            pixelated_img=pix_img,
            span_bbox=span_bbox,
            char_count=char_count,
            render_params=render_params,
            top_k=200,
            tolerance=3.0,
        )
        match = pb_candidate == gt_span
        if match:
            n_correct += 1
        print(f"  Per-block candidate : '{pb_candidate}'")
        print(f"  GT span             : '{gt_span}'")
        print(f"  Match               : {'YES' if match else 'NO'}")

        # ── Test 2: score_candidate_per_block on GT ──
        print(f"\n  [2] score_candidate_per_block(GT span) ...")
        gt_scores = score_candidate_per_block(
            candidate_text=gt_span,
            original_pixelated=pix_img,
            render_params=render_params,
            tolerance=3.0,
        )
        print(f"  GT match_ratio      : {gt_scores['match_ratio']:.4f}")
        print(f"  GT max_block_error  : {gt_scores['max_block_error']:.2f}")
        print(f"  GT mean_block_error : {gt_scores['mean_block_error']:.2f}")
        print(f"  GT n_matching/total : {gt_scores['n_matching']}/{gt_scores['n_total']}")

        # ── Test 3: score_candidate_per_block on per-block candidate ──
        if pb_candidate and pb_candidate != gt_span:
            print(f"\n  [3] score_candidate_per_block(per-block candidate) ...")
            pb_scores = score_candidate_per_block(
                candidate_text=pb_candidate,
                original_pixelated=pix_img,
                render_params=render_params,
                tolerance=3.0,
            )
            print(f"  PB match_ratio      : {pb_scores['match_ratio']:.4f}")
            print(f"  PB max_block_error  : {pb_scores['max_block_error']:.2f}")
            print(f"  PB mean_block_error : {pb_scores['mean_block_error']:.2f}")

    # Summary
    print(f"\n{'=' * 70}")
    print(f"SUMMARY: {n_correct}/{n_total} per-block candidates match GT exactly")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
