#!/usr/bin/env python
"""Run current production pipeline (length-fix architecture) on synthetic data.

Adapter wrapper around `scripts/eval_wechat_pipeline.py` — monkey-patches the
sample loader so synthetic-schema metadata (`text`/`masked_text`) gets mapped
into the WeChat schema (`full_message`/`ground_truth`) the eval expects. The
rest of the pipeline (decode_span / VLM length-fix / lattice / joint scoring)
runs unchanged.

Purpose: Phase 1-7 era benchmarked on synthetic data (Phase 5 reported 88.4%
Hybrid baseline EM, Phase 6 reported 87.4% bs=4 ceiling). Phase 7+ shifted to
WeChat real screenshots and the eval entrypoint became wechat-specific. This
wrapper lets us spot-check that the current length-fix architecture still
behaves on the synthetic benchmark (non-regression check before submission).

Default benchmark: `data/synthetic/blocksize_4/` (200 samples, bs=4, font=28),
the canonical Phase 6 baseline.

Usage:
  python scripts/eval_synthetic_pipeline.py \\
    --metadata data/synthetic/blocksize_4/metadata.jsonl \\
    --concurrency 4 \\
    --llm-cache-mode record \\
    --llm-cache-path results/synthetic/cache/blocksize_4.jsonl \\
    --output results/synthetic/eval_blocksize_4.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def adapt_synthetic_sample(s: dict) -> dict:
    """Map synthetic-schema sample → wechat-pipeline expected schema."""
    pix = s["pixelated_image"].replace("\\", "/")
    # Synthetic blocksize_* uses absolute Windows paths; formal_v2_* uses
    # repo-relative. Normalize to repo-relative when possible.
    if pix.startswith("D:/cityu") or pix.startswith("/D:/cityu"):
        # strip leading absolute prefix
        marker = "Project/"
        idx = pix.find(marker)
        if idx >= 0:
            pix = pix[idx + len(marker):]
    return {
        "id": s["id"],
        "source": "synthetic",
        "clear_image": s.get("clear_image", "").replace("\\", "/"),
        "pixelated_image": pix,
        "full_message": s["text"],
        "ground_truth": s["masked_text"],
        "mask_start": int(s["mask_start"]),
        "mask_end": int(s["mask_end"]),
        "span_bbox": list(s["span_bbox"]),
        "block_size": int(s["block_size"]),
        # Generic CJK type → eval VLM prompt uses "中文字" branch (no phone digit special).
        # Synthetic comments_real corpus is general Chinese text, no phone digit spans.
        "span_type": "cjk",
        "bg_color": "#FFFFFF",
        "surrounding_text_bboxes": [],
        "context_messages": [],
    }


def load_synthetic_as_wechat(metadata_path, limit: int | None = None) -> list[dict]:
    """Drop-in replacement for eval_wechat_pipeline.load_wechat_samples."""
    samples: list[dict] = []
    with open(metadata_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(adapt_synthetic_sample(json.loads(line)))
    if limit:
        samples = samples[:limit]
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run length-fix pipeline on synthetic data via wechat-eval adapter",
    )
    parser.add_argument(
        "--metadata", type=str,
        default="data/synthetic/blocksize_4/metadata.jsonl",
        help="Synthetic metadata.jsonl path (relative to project root). "
             "Default = blocksize_4 (Phase 6 baseline).",
    )
    parser.add_argument("--mode", default="oracle", choices=["oracle", "blind"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--llm-cache-mode", default="off",
                        choices=["off", "record", "replay"])
    parser.add_argument("--llm-cache-path", default=None)
    parser.add_argument("--llm-cache-allow-miss", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--dump-traces", action="store_true")
    args = parser.parse_args()

    import eval_wechat_pipeline as ewp

    # Monkey-patch loader + metadata constant so eval_wechat_pipeline.main()
    # picks up synthetic samples via the adapter.
    ewp.load_wechat_samples = load_synthetic_as_wechat
    ewp.WECHAT_METADATA = args.metadata

    # Re-build sys.argv for ewp.main()'s argparse
    out = args.output or f"results/synthetic/eval_{Path(args.metadata).parent.name}.json"
    cache_path = args.llm_cache_path or f"results/synthetic/cache/{Path(args.metadata).parent.name}.jsonl"

    # Make sure output + cache dirs exist
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)

    sys.argv = [
        "eval_wechat_pipeline.py",
        "--mode", args.mode,
        "--concurrency", str(args.concurrency),
        "--output", out,
        "--llm-cache-mode", args.llm_cache_mode,
    ]
    if args.limit is not None:
        sys.argv += ["--limit", str(args.limit)]
    if args.llm_cache_mode != "off":
        sys.argv += ["--llm-cache-path", cache_path]
        if args.llm_cache_allow_miss:
            sys.argv += ["--llm-cache-allow-miss"]
    if args.dump_traces:
        sys.argv += ["--dump-traces"]

    print(f"[Synthetic Adapter] metadata={args.metadata}")
    print(f"[Synthetic Adapter] output={out}")
    print(f"[Synthetic Adapter] delegating to eval_wechat_pipeline.main() with: {' '.join(sys.argv[1:])}")
    ewp.main()


if __name__ == "__main__":
    main()
