#!/usr/bin/env python
"""Baseline: VLM free-form OCR only (no pipeline, no length-fix).

For each WeChat sample, call VLM once with the production type-aware prompt,
take the raw response (with basic regex extraction), compare to GT.

Reports:
  - EM: raw VLM output == GT exactly
  - EM_truncated: truncate/pad VLM output to char_count, then compare
  - CharAcc on both variants

Used by the final demo notebook to show the gap between naive VLM OCR and the
length-fix pipeline (which does 28.6% on the same 210 samples).

Cost: 210 VLM calls, ~5-10 min at concurrency=4.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from PIL import Image


def load_env() -> dict[str, str]:
    env = {}
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if ":" in line:
                    k, _, v = line.partition(":")
                elif "=" in line:
                    k, _, v = line.partition("=")
                else:
                    continue
                env[k.strip()] = v.strip()
    return env


def image_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


_CC = r"[\u4e00-\u9fff\u3400-\u4dbf0-9A-Za-z\uff10-\uff19\uff21-\uff3a\uff41-\uff5a]"


def extract_best(raw: str) -> str:
    """Best-effort extraction of candidate string from raw VLM output.

    Same extraction logic as `eval_wechat_pipeline.extract_vlm_answer` but
    WITHOUT the length-fix per-position decomposition — just returns the
    longest matching-charset run (or quoted content).
    """
    raw = re.sub(r"<think>.*?(</think>\s*|$)", "", raw, flags=re.DOTALL).strip()
    if not raw:
        return ""
    for pat in [r"「([^」]+)」", r"【([^】]+)】", r"\u201c([^\u201d]+)\u201d", r'"([^"]+)"']:
        m = re.search(pat, raw)
        if m and m.group(1).strip():
            return m.group(1).strip()
    runs = re.findall(_CC + r"+", raw)
    if runs:
        return max(runs, key=len).strip()
    return "".join(re.findall(_CC, raw)).strip()


def build_prompt(span_type: str, char_count: int, ctx_before: str, ctx_after: str) -> str:
    if span_type == "phone":
        line_desc = "数字"; char_desc = "数字（0-9）"; out_unit = "数字"
    else:
        line_desc = "中文文字"; char_desc = "中文字"; out_unit = "字"
    return (
        f"这张图片是一行{line_desc}，其中有{char_count}个{char_desc}被像素化（马赛克）遮挡。\n"
        f"遮挡前的文字为：{ctx_before}{'□' * char_count}{ctx_after}\n"
        f"请通过观察图中像素化区域的颜色和形状，辨认被遮挡的{char_count}个{char_desc}。\n"
        f"只输出你认为最可能的{char_count}个{out_unit}，不要解释。"
    )


def char_acc(pred: str, gt: str) -> float:
    if not gt:
        return 1.0 if not pred else 0.0
    n = min(len(pred), len(gt))
    hit = sum(1 for a, b in zip(pred[:n], gt[:n]) if a == b)
    return hit / len(gt)


def run_one(s: dict, vlm_client, model: str, sem: threading.Semaphore) -> dict:
    from cn_pixel.lm.call_cache import cached_chat_completions_create

    sid = s["id"]
    gt = s["ground_truth"]
    span_type = s.get("span_type", "unknown")
    char_count = s["mask_end"] - s["mask_start"]
    ctx_before = s["full_message"][: s["mask_start"]]
    ctx_after = s["full_message"][s["mask_end"]:]

    pix = (PROJECT_ROOT / s["pixelated_image"].replace("\\", "/"))
    img = Image.open(pix).convert("RGB")
    prompt = build_prompt(span_type, char_count, ctx_before, ctx_after)
    b64 = image_b64(img)

    raw = ""
    for attempt in range(3):
        try:
            with sem:
                resp = cached_chat_completions_create(
                    vlm_client, model=model,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": prompt},
                        ],
                    }],
                    temperature=0.3, max_tokens=100,
                )
            raw = resp.choices[0].message.content or ""
            break
        except Exception as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                raw = f"ERROR: {type(e).__name__}: {e}"

    extracted = extract_best(raw)
    # Variant 1: strict EM — raw extracted string compared as-is
    em_strict = int(extracted == gt)
    # Variant 2: truncated — take first char_count chars (or pad with _ if short)
    truncated = extracted[:char_count] if len(extracted) >= char_count else extracted.ljust(char_count, "_")
    em_trunc = int(truncated == gt)

    return {
        "sample_id": sid,
        "span_type": span_type,
        "block_size": s.get("block_size"),
        "char_count": char_count,
        "gt": gt,
        "vlm_raw": raw[:300],
        "vlm_extracted": extracted,
        "vlm_truncated": truncated,
        "em_strict": em_strict,
        "em_truncated": em_trunc,
        "char_acc_strict": char_acc(extracted, gt),
        "char_acc_truncated": char_acc(truncated, gt),
        "length_match": int(len(extracted) == char_count),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="data/wechat_screenshots/metadata.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--llm-cache-mode", default="record",
                        choices=["off", "record", "replay"])
    parser.add_argument("--llm-cache-path", default="results/phase7_wechat/cache/baseline_vlm_only.jsonl")
    parser.add_argument("--llm-cache-allow-miss", action="store_true")
    parser.add_argument("--output", default="results/phase7_wechat/baseline_vlm_only_210.json")
    args = parser.parse_args()

    env = load_env()
    api_key = env.get("POE_API", "")
    proxy = env.get("HTTP_PROXY", "http://127.0.0.1:22307")
    api_base = "https://api.poe.com/v1"
    model = "gemini-3-flash"
    if not api_key:
        print("ERROR: POE_API not set")
        sys.exit(1)

    import httpx, openai
    http_client = httpx.Client(proxy=proxy, timeout=httpx.Timeout(120.0)) if proxy else None
    vlm_client = openai.OpenAI(api_key=api_key, base_url=api_base, http_client=http_client)

    # LLM cache
    if args.llm_cache_mode != "off":
        from cn_pixel.lm.call_cache import CallCache, set_active_cache
        cache_path = Path(args.llm_cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache = CallCache(mode=args.llm_cache_mode, path=cache_path,
                          fail_on_miss=not args.llm_cache_allow_miss)
        set_active_cache(cache)
        print(f"cache: {args.llm_cache_mode} {cache_path}")

    samples: list[dict] = []
    with open(PROJECT_ROOT / args.metadata, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    if args.limit:
        samples = samples[:args.limit]
    print(f"loaded {len(samples)} samples")

    sem = threading.Semaphore(args.concurrency)
    rows: list[dict] = []
    t0 = time.time()
    try:
        from tqdm import tqdm
        pbar = tqdm(total=len(samples), ncols=80)
    except ImportError:
        pbar = None

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = {ex.submit(run_one, s, vlm_client, model, sem): s for s in samples}
        for fut in as_completed(futures):
            try:
                rows.append(fut.result())
            except Exception as e:
                sid = futures[fut]["id"]
                rows.append({"sample_id": sid, "error": str(e)})
            if pbar is not None:
                pbar.update(1)
    if pbar is not None:
        pbar.close()

    elapsed = time.time() - t0
    rows.sort(key=lambda r: str(r.get("sample_id", "")))
    valid = [r for r in rows if "error" not in r]
    n = len(valid)

    from collections import defaultdict
    def agg(rs):
        nn = len(rs)
        if nn == 0:
            return {"n": 0}
        return {
            "n": nn,
            "em_strict": sum(r["em_strict"] for r in rs),
            "em_strict_pct": round(100.0 * sum(r["em_strict"] for r in rs) / nn, 1),
            "em_truncated": sum(r["em_truncated"] for r in rs),
            "em_truncated_pct": round(100.0 * sum(r["em_truncated"] for r in rs) / nn, 1),
            "length_match": sum(r["length_match"] for r in rs),
            "length_match_pct": round(100.0 * sum(r["length_match"] for r in rs) / nn, 1),
        }

    print(f"\nelapsed: {elapsed:.1f}s")
    print("=== Overall ===")
    for k, v in agg(valid).items():
        print(f"  {k}: {v}")

    by_t = defaultdict(list)
    for r in valid:
        by_t[r["span_type"]].append(r)
    print("\n=== By span_type ===")
    for t in sorted(by_t.keys()):
        print(f"  [{t}] {agg(by_t[t])}")

    by_bs = defaultdict(list)
    for r in valid:
        by_bs[r["block_size"]].append(r)
    print("\n=== By block_size ===")
    for b in sorted(by_bs.keys()):
        print(f"  [bs={b}] {agg(by_bs[b])}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({
            "config": {"model": model, "n_samples": len(rows), "elapsed": round(elapsed, 1)},
            "summary": {
                "overall": agg(valid),
                "by_span_type": {t: agg(rs) for t, rs in by_t.items()},
                "by_block_size": {str(b): agg(rs) for b, rs in by_bs.items()},
            },
            "per_sample": rows,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {args.output}")


if __name__ == "__main__":
    main()
