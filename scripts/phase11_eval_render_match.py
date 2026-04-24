"""Phase 11 - Run full 210 eval with render-matched lattice.

Monkey-patches CharFingerprintDB.query_all_positions to use MAX-SIM across
N pre-built render-config DBs (PIL msyh/msyhl/msyhbd/simhei/simsun x font_sizes).
The rest of the pipeline (LLM rate, conformance, Viterbi, joint score) runs
unchanged but on a much-improved per-position candidate pool.

Hypothesis: with GT pushed from rank 1043 -> top-50/100 by render-matching,
the existing "dead" channels (LLM rate, bigram Viterbi, conformance) regain
discriminative power on the small pool, lifting Total EM substantially.

Usage:
  python scripts/phase11_eval_render_match.py \\
    --llm-cache-mode replay \\
    --llm-cache-path results/phase7_wechat/cache/phase11_baseline_210.jsonl \\
    --llm-cache-allow-miss \\
    --output results/phase7_wechat/eval_phase11_render_match_210.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

WIN_FONT_DIR = "C:/Windows/Fonts"
DB_CELL = (34, 33)
DEFAULT_CHARSET_NPZ = PROJECT_ROOT / "data" / "cache" / "char_fingerprint" / "msyh_font32_block4_fg111111_bgFFFFFF_charset4000_auto.npz"


def apply_mosaic(img, block_size):
    w, h = img.size
    sw = max(1, w // block_size); sh = max(1, h // block_size)
    return img.resize((sw, sh), Image.Resampling.NEAREST).resize((w, h), Image.Resampling.NEAREST)


def to_gray_arr(img, target):
    return np.asarray(img.convert("L").resize(target, Image.Resampling.NEAREST), dtype=np.float32) / 255.0


def ncc_vec(query, db):
    q = query - query.mean()
    d = db - db.mean(axis=1, keepdims=True)
    qn = np.linalg.norm(q) + 1e-9
    dn = np.linalg.norm(d, axis=1) + 1e-9
    return (d @ q) / (qn * dn)


def pil_render_char(char, font, cell_size, fg=(17, 17, 17), bg=(255, 255, 255)):
    cw, ch = cell_size
    img = Image.new("RGB", (cw, ch), bg)
    draw = ImageDraw.Draw(img)
    left, top, right, bottom = draw.textbbox((0, 0), char, font=font)
    w = right - left; h = bottom - top
    x = (cw - w) // 2 - left; y = (ch - h) // 2 - top
    draw.text((x, y), char, fill=fg, font=font)
    return img


def build_pix_db(charset, font_path, font_size, cell=DB_CELL, bs=4, fsz=(9, 9)):
    font = ImageFont.truetype(font_path, font_size)
    feats = np.zeros((len(charset), fsz[0] * fsz[1]), dtype=np.float32)
    for i, c in enumerate(charset):
        clean = pil_render_char(c, font, cell)
        pix = apply_mosaic(clean, bs)
        feats[i] = to_gray_arr(pix, fsz).flatten()
    return feats


def load_charset(npz_path):
    data = np.load(npz_path)
    return [str(c) for c in data["charset"]]


class RenderMatchEngine:
    def __init__(self, charset, configs, block_size=4, feature_size=(9, 9)):
        self.charset = list(charset)
        self.configs = configs
        self.feature_size = feature_size
        self.block_size = block_size
        print(f"[RenderMatch] Building {len(configs)} config DBs ...")
        t0 = time.time()
        dbs = []
        for fn, fp, fs in configs:
            dbs.append(build_pix_db(self.charset, fp, fs, cell=DB_CELL,
                                    bs=block_size, fsz=feature_size))
        self.DBS = np.stack(dbs)
        print(f"[RenderMatch] DBS shape {self.DBS.shape}, build {time.time()-t0:.1f}s")

    def query_position_features(self, q_feat):
        sims = np.zeros((len(self.configs), len(self.charset)), dtype=np.float32)
        for c_idx in range(len(self.configs)):
            sims[c_idx] = ncc_vec(q_feat, self.DBS[c_idx])
        return sims.max(axis=0)

    def query_all_positions(
        self,
        pixelated_img,
        span_bbox,
        char_count,
        top_k=100,
        render_params=None,
        charset_priors=None,
    ):
        """Drop-in replacement for CharFingerprintDB.query_all_positions.
        Uses MAX-SIM across render configs instead of single-DB NCC.
        """
        if isinstance(pixelated_img, (str, Path)):
            img = Image.open(pixelated_img).convert("RGB")
        else:
            img = pixelated_img.convert("RGB")
        x1, y1, x2, y2 = [int(v) for v in span_bbox]
        char_w = (x2 - x1) / max(1, char_count)
        results = []
        for pos in range(char_count):
            cx1 = int(x1 + pos * char_w); cx2 = int(x1 + (pos + 1) * char_w)
            crop = img.crop((cx1, y1, cx2, y2))
            q_feat = to_gray_arr(crop, self.feature_size).flatten()
            max_sim = self.query_position_features(q_feat)
            distances = 1.0 - max_sim
            order = np.argsort(distances)[:top_k]
            prior = charset_priors[pos] if (charset_priors and pos < len(charset_priors)) else None
            entries = []
            for idx in order:
                ch = self.charset[idx]
                d = float(distances[idx])
                if prior:
                    weight = prior.get(ch, prior.get("__other_weight__", 1.0))
                    cjk_boost = prior.get("__cjk_boost__", 1.0)
                    if ch and "\u4e00" <= ch <= "\u9fff":
                        weight = weight * cjk_boost
                    if weight > 0:
                        d_adj = d / max(weight, 1e-6)
                    else:
                        d_adj = d * 1e6
                    entries.append({"char": ch, "distance": d_adj, "original_distance": d})
                else:
                    entries.append({"char": ch, "distance": d})
            if prior:
                entries.sort(key=lambda e: e["distance"])
            results.append(entries)
        return results


def patch_pipeline(engine, mode="union"):
    """Patch lattice query.

    mode='replace': fully replace lattice with render-match (high churn)
    mode='union':   keep baseline lattice top-K + append render-match unique chars
                    with synthesized distances slightly worse than baseline's worst.
                    Preserves baseline scoring scale, adds recall.
    """
    from cn_pixel.verify import char_fingerprint as _cf

    original_query_all = _cf.CharFingerprintDB.query_all_positions

    def patched_query(self, pixelated_img, span_bbox, char_count, top_k=20,
                      render_params=None, charset_priors=None):
        if mode == "replace":
            return engine.query_all_positions(
                pixelated_img=pixelated_img, span_bbox=span_bbox,
                char_count=char_count, top_k=top_k,
                render_params=render_params, charset_priors=charset_priors,
            )
        # union mode
        baseline = original_query_all(
            self, pixelated_img=pixelated_img, span_bbox=span_bbox,
            char_count=char_count, top_k=top_k,
            render_params=render_params, charset_priors=charset_priors,
        )
        rm = engine.query_all_positions(
            pixelated_img=pixelated_img, span_bbox=span_bbox,
            char_count=char_count, top_k=top_k,
            render_params=render_params, charset_priors=charset_priors,
        )
        out = []
        for pos_idx in range(char_count):
            base_entries = baseline[pos_idx] if pos_idx < len(baseline) else []
            rm_entries = rm[pos_idx] if pos_idx < len(rm) else []
            base_chars = {e["char"] for e in base_entries}
            base_max_dist = max((e["distance"] for e in base_entries), default=1.0)
            merged = list(base_entries)
            # Append render-match unique chars with synthesized distance
            # slightly worse than baseline worst (preserves baseline ranking)
            offset_step = 1e-6
            for i, e in enumerate(rm_entries):
                if e["char"] in base_chars:
                    continue
                merged.append({
                    "char": e["char"],
                    "distance": base_max_dist + offset_step * (i + 1),
                    "original_distance": e.get("distance", 0.0),
                    "from_render_match": True,
                })
            out.append(merged)
        return out

    _cf.CharFingerprintDB.query_all_positions = patched_query
    print(f"[RenderMatch] Patched CharFingerprintDB.query_all_positions (mode={mode})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-charset-npz", default=str(DEFAULT_CHARSET_NPZ))
    parser.add_argument("--font-sizes", type=int, nargs="+",
                        default=[26, 28, 30, 32, 34, 36])
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--feature-size", type=int, nargs=2, default=[9, 9])
    parser.add_argument("--mode", default="oracle", choices=["blind", "oracle"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--llm-cache-mode", default="replay",
                        choices=["off", "record", "replay"])
    parser.add_argument("--llm-cache-path", default=None)
    parser.add_argument("--llm-cache-allow-miss", action="store_true")
    parser.add_argument("--output", default=str(
        PROJECT_ROOT / "results" / "phase7_wechat" / "eval_phase11_render_match_210.json"))
    parser.add_argument("--dump-traces", action="store_true")
    parser.add_argument("--patch-mode", default="union",
                        choices=["replace", "union"],
                        help="replace = full lattice replacement (v1, high churn); union = baseline top-K + append render-match unique chars (preserves baseline scoring)")
    args = parser.parse_args()

    charset = load_charset(args.db_charset_npz)
    pil_fonts = [
        ("msyh", f"{WIN_FONT_DIR}/msyh.ttc"),
        ("msyhl", f"{WIN_FONT_DIR}/msyhl.ttc"),
        ("msyhbd", f"{WIN_FONT_DIR}/msyhbd.ttc"),
        ("simhei", f"{WIN_FONT_DIR}/simhei.ttf"),
        ("simsun", f"{WIN_FONT_DIR}/simsun.ttc"),
    ]
    configs = [(fn, fp, fs) for fn, fp in pil_fonts for fs in args.font_sizes]

    engine = RenderMatchEngine(
        charset=charset, configs=configs,
        block_size=args.block_size, feature_size=tuple(args.feature_size),
    )
    patch_pipeline(engine, mode=args.patch_mode)

    sys.argv = [
        "eval_wechat_pipeline.py",
        "--mode", args.mode,
        "--concurrency", str(args.concurrency),
        "--output", args.output,
        "--llm-cache-mode", args.llm_cache_mode,
    ]
    if args.limit is not None:
        sys.argv += ["--limit", str(args.limit)]
    if args.llm_cache_path:
        sys.argv += ["--llm-cache-path", args.llm_cache_path]
    if args.llm_cache_allow_miss:
        sys.argv += ["--llm-cache-allow-miss"]
    if args.dump_traces:
        sys.argv += ["--dump-traces"]

    print(f"[RenderMatch] Delegating to eval_wechat_pipeline with: {' '.join(sys.argv[1:])}")

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import eval_wechat_pipeline
    eval_wechat_pipeline.main()


if __name__ == "__main__":
    main()
