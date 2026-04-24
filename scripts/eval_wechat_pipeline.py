#!/usr/bin/env python
"""End-to-end pipeline evaluation on WeChat screenshot dataset.

Runs the full decode pipeline (visual lattice -> LLM proposal -> visual verification)
on the synthetic WeChat conversation screenshot dataset.

Key differences from eval_real_screenshots.py:
  - Metadata format: full_message, mask_start, mask_end, ground_truth, span_type
  - Context IS available (context_before + context_after derived from full_message)
  - Fixed font_size=32 (Chromium 16px CSS at 2x device scale)
  - Fixed block_size from metadata (typically 6)
  - Summary by span_type instead of r_target

Usage:
    python scripts/eval_wechat_pipeline.py
    python scripts/eval_wechat_pipeline.py --limit 30
    python scripts/eval_wechat_pipeline.py --limit 10 --visual-weight 0.3
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
import statistics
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

import numpy as np
from PIL import Image

from cn_pixel.decode.span_decoder import DecodeConfig, decode_span
from cn_pixel.detect.mosaic_detector import detect_mosaic_regions
from cn_pixel.detect.param_estimator import estimate_render_params
from cn_pixel.lm.proposer import Proposer, ProposalResult, ProposerConfig
from cn_pixel.verify.char_fingerprint import CharFingerprintDB
from cn_pixel.verify.stroke_features import StrokeFeatureDB
from cn_pixel.decode.bigram_lm import BigramLM

try:
    from tqdm import tqdm  # type: ignore
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

try:
    import openai  # type: ignore
    _OPENAI_TRANSIENT: tuple = (
        openai.RateLimitError,
        openai.APIConnectionError,
        openai.APITimeoutError,
        openai.InternalServerError,
    )
except Exception:
    _OPENAI_TRANSIENT = tuple()

# Transient exceptions that trigger retry with exponential backoff.
# Explicitly NOT catching generic Exception — only known network/API transients.
TRANSIENT_EXCEPTIONS: tuple = (
    ConnectionError,
    TimeoutError,
    OSError,  # covers ConnectionResetError, BrokenPipeError etc.
) + _OPENAI_TRANSIENT


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
DEFAULT_FONT_SIZE = 32  # Chromium 16px CSS at 2x device scale
DEFAULT_FG_COLOR = "#111111"
DEFAULT_BG_COLOR = "#FFFFFF"

WECHAT_METADATA = "data/wechat_screenshots/metadata.jsonl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_env() -> dict[str, str]:
    """Load .env file (colon-separated key: value format)."""
    env = {}
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if ":" in line:
                    key, _, value = line.partition(":")
                    env[key.strip()] = value.strip()
                elif "=" in line:
                    key, _, value = line.partition("=")
                    env[key.strip()] = value.strip()
    return env


def load_or_build_db(
    font_path: str,
    font_size: int,
    block_size: int,
    fg_color: str = DEFAULT_FG_COLOR,
    bg_color: str = DEFAULT_BG_COLOR,
    cache: dict | None = None,
) -> CharFingerprintDB:
    """Load cached fingerprint DB or build from scratch."""
    cache_dir = PROJECT_ROOT / "data" / "cache" / "char_fingerprint"
    key = (font_path, font_size, block_size, fg_color, bg_color)
    if cache and key in cache:
        return cache[key]

    font_name = Path(font_path).stem
    fg_slug = fg_color.replace("#", "").upper()
    bg_slug = bg_color.replace("#", "").upper()
    pattern = f"{font_name}_font{font_size}_block{block_size}_fg{fg_slug}_bg{bg_slug}_charset*.npz"
    matches = sorted(cache_dir.glob(pattern), key=lambda p: p.name)
    if matches:
        db = CharFingerprintDB.load(matches[-1])
    else:
        print(f"  Building fingerprint DB: {font_name} font{font_size} block{block_size} ...")
        db = CharFingerprintDB.build(
            font_path=font_path,
            font_size=font_size,
            block_size=block_size,
            fg_color=fg_color,
            bg_color=bg_color,
        )
        target = (
            cache_dir
            / f"{font_name}_font{font_size}_block{block_size}_fg{fg_slug}_bg{bg_slug}_charset4000_auto.npz"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        db.save(target)
    if cache is not None:
        cache[key] = db
    return db


# ---------------------------------------------------------------------------
# VLM OCR helpers (from eval_phase6_baseline.py)
# ---------------------------------------------------------------------------

def extract_vlm_answer(raw: str, expected_len: int) -> tuple[str, list[str]]:
    """Parse VLM raw text into (full_string, per_position_hints).

    Architectural separation (2026-04-23): length is structural (always
    expected_len, derived from span_bbox/char_count), not VLM-determined.

    Returns:
        full_string: ``len == expected_len`` clean string for direct
            candidate injection (T74 gate). Empty string if VLM output
            cannot produce exactly expected_len chars.
        per_position_hints: list of length ``expected_len``. Each entry
            is either a single-char str (VLM identified this position) or
            ``""`` (no VLM hint here). Used as multiplicative boost in
            lattice charset_priors per position. When VLM gives a partial
            answer (e.g. 3 digits when 4 expected), the first 3 positions
            get hints and the last is empty — much better than the legacy
            "coerce to length and inject as full cand" path which silently
            polluted pre_candidates with wrong-length junk.
    """
    raw = re.sub(r"<think>.*?(</think>\s*|$)", "", raw, flags=re.DOTALL).strip()
    if not raw:
        return "", [""] * expected_len

    _CC = r'[\u4e00-\u9fff\u3400-\u4dbf0-9A-Za-z\uff10-\uff19\uff21-\uff3a\uff41-\uff5a]'

    # 1. Quoted content
    primary = ""
    for pattern in [r'「([^」]+)」', r'【([^】]+)】', r'\u201c([^\u201d]+)\u201d', r'"([^"]+)"']:
        m = re.search(pattern, raw)
        if m:
            content = m.group(1).strip()
            if content:
                primary = content
                break

    # 2. Largest matching-charset run if no quoted content found
    if not primary:
        runs = re.findall(_CC + r'+', raw)
        # Prefer exact-length match
        exact = [r for r in runs if len(r) == expected_len]
        if exact:
            primary = exact[0]
        elif runs:
            # Pick longest run (could be < or > expected_len)
            primary = max(runs, key=len)

    # 3. Fallback: all matching chars concatenated
    if not primary:
        all_c = re.findall(_CC, raw)
        primary = "".join(all_c)

    primary = primary.strip()
    if not primary:
        return "", [""] * expected_len

    # Build full_string + per_position_hints
    if len(primary) == expected_len:
        full_string = primary
        per_pos = list(primary)
    elif len(primary) > expected_len:
        # VLM gave too many chars — take first N as both full string and per-pos
        full_string = primary[:expected_len]
        per_pos = list(full_string)
    else:
        # VLM gave fewer chars than expected — DO NOT coerce to full_string
        # (architectural fix: don't pollute pre_candidates with wrong-length junk).
        # Use what we have as left-aligned per-position hints.
        full_string = ""
        per_pos = list(primary) + [""] * (expected_len - len(primary))

    return full_string, per_pos


def image_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def vlm_ocr(vlm_client, vlm_model, full_img, ctx_before, ctx_after, char_count, span_type="unknown", max_retries=3):
    """Get VLM candidate for pixelated span recovery.

    span_type drives charset assumption in the prompt. The legacy prompt
    hard-coded "中文字" which old Poe gemini-3-flash treated leniently
    (returned digits anyway for phone), but newer snapshots take it
    literally and produce Chinese refusal text ("我不知道") or random
    Chinese for phone spans — empirically observed Apr 2026.
    """
    b64 = image_to_base64(full_img)
    if span_type == "phone":
        line_desc = "数字"
        char_desc = "数字（0-9）"
        out_unit = "数字"
    else:
        line_desc = "中文文字"
        char_desc = "中文字"
        out_unit = "字"
    prompt = (
        f"这张图片是一行{line_desc}，其中有{char_count}个{char_desc}被像素化（马赛克）遮挡。\n"
        f"遮挡前的文字为：{ctx_before}{'□' * char_count}{ctx_after}\n"
        f"请通过观察图中像素化区域的颜色和形状，辨认被遮挡的{char_count}个{char_desc}。\n"
        f"只输出你认为最可能的{char_count}个{out_unit}，不要解释。"
    )
    from cn_pixel.lm.call_cache import cached_chat_completions_create

    for attempt in range(max_retries):
        try:
            response = cached_chat_completions_create(
                vlm_client,
                model=vlm_model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }],
                temperature=0.3,
                max_tokens=100,
            )
            raw = response.choices[0].message.content or ""
            tokens = getattr(response.usage, "total_tokens", 0) if response.usage else 0
            full_str, per_pos = extract_vlm_answer(raw, char_count)
            return (full_str, per_pos, tokens)
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return ("", [""] * char_count, 0)


def build_vlm_client(api_base, api_key, proxy):
    import httpx, openai
    http_client = httpx.Client(proxy=proxy, timeout=httpx.Timeout(120.0)) if proxy else None
    return openai.OpenAI(api_key=api_key, base_url=api_base, http_client=http_client)


def load_wechat_samples(
    metadata_path: Path,
    limit: int | None = None,
) -> list[dict]:
    """Load WeChat screenshot metadata JSONL."""
    samples = []
    with open(metadata_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    if limit:
        samples = samples[:limit]
    return samples


def compute_char_accuracy(predicted: str, ground_truth: str) -> float:
    """Character-level accuracy."""
    if not ground_truth:
        return 1.0 if not predicted else 0.0
    if len(predicted) != len(ground_truth):
        min_len = min(len(predicted), len(ground_truth))
        matches = sum(1 for a, b in zip(predicted[:min_len], ground_truth[:min_len]) if a == b)
        return matches / len(ground_truth)
    return sum(1 for a, b in zip(predicted, ground_truth) if a == b) / len(ground_truth)


# ---------------------------------------------------------------------------
# Thread-safety wrappers
# ---------------------------------------------------------------------------

class ThreadSafeProposer:
    """Wrap a Proposer so that each propose() call is serialized through a
    semaphore (to cap network concurrency against the API provider) and the
    mutable cumulative-token counters are guarded by a lock.

    Exposes the exact same ``propose``/``token_usage``/``reset_usage`` and
    ``config`` surface as the underlying Proposer so the decoder sees no
    behavioral change.
    """

    def __init__(self, proposer: Proposer, api_semaphore: threading.Semaphore) -> None:
        self._proposer = proposer
        self._api_semaphore = api_semaphore
        self._stat_lock = threading.Lock()

    @property
    def config(self):
        return self._proposer.config

    def propose(self, prompt: str) -> ProposalResult:
        # Network-bound call: serialize via semaphore to cap concurrent API hits.
        # We call the underlying client directly so the cumulative counters —
        # which are the only mutable shared state on Proposer — are updated
        # under our own lock, avoiding a race on _cumulative_tokens/calls.
        from cn_pixel.lm.call_cache import cached_chat_completions_create

        with self._api_semaphore:
            response = cached_chat_completions_create(
                self._proposer._client,
                model=self._proposer.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._proposer.config.temperature,
                max_tokens=self._proposer.config.max_tokens_per_call,
            )

        from cn_pixel.lm.proposer import _strip_think_tags  # local import

        raw_content = response.choices[0].message.content or ""
        text = _strip_think_tags(raw_content)
        tokens = 0
        if response.usage:
            tokens = response.usage.total_tokens or 0

        with self._stat_lock:
            self._proposer._cumulative_tokens += tokens
            self._proposer._cumulative_calls += 1

        return ProposalResult(text=text, token_usage=tokens)

    def token_usage(self) -> dict[str, int]:
        with self._stat_lock:
            return {
                "total_tokens": self._proposer._cumulative_tokens,
                "total_calls": self._proposer._cumulative_calls,
            }

    def reset_usage(self) -> None:
        with self._stat_lock:
            self._proposer._cumulative_tokens = 0
            self._proposer._cumulative_calls = 0


# ---------------------------------------------------------------------------
# Per-sample evaluator (pure function, thread-safe)
# ---------------------------------------------------------------------------

def eval_one_sample(sample: dict, ctx: dict, api_semaphore: threading.Semaphore) -> dict:
    """Evaluate one sample. Thread-safe given shared read-only ctx + semaphore.

    Returns the result dict that would previously have been appended to
    ``per_sample`` in the sequential loop. ``ctx`` must contain:
      proposer, decode_config, font_path, default_font_size, mode,
      db_cache, db_cache_lock, bigram_lm, stroke_db_cache, stroke_db_lock,
      vlm_client, vlm_model.
    """
    proposer: Proposer = ctx["proposer"]
    decode_config: DecodeConfig = ctx["decode_config"]
    font_path: str = ctx["font_path"]
    default_font_size: int = ctx["default_font_size"]
    mode: str = ctx["mode"]
    db_cache: dict = ctx["db_cache"]
    db_cache_lock: threading.Lock = ctx["db_cache_lock"]
    bigram_lm = ctx.get("bigram_lm")
    stroke_db_cache: dict | None = ctx.get("stroke_db_cache")
    stroke_db_lock: threading.Lock = ctx["stroke_db_lock"]
    vlm_client = ctx.get("vlm_client")
    vlm_model: str = ctx.get("vlm_model", "")

    sample_id = sample["id"]
    full_message = sample["full_message"]
    ground_truth = sample["ground_truth"]
    mask_start = sample["mask_start"]
    mask_end = sample["mask_end"]
    span_type = sample.get("span_type", "unknown")

    context_before = full_message[:mask_start]
    context_after = full_message[mask_end:]

    pix_rel = sample["pixelated_image"].replace("\\", "/")
    pix_path = PROJECT_ROOT / pix_rel
    if not pix_path.exists():
        return {
            "sample_id": sample_id,
            "span_type": span_type,
            "error": f"image not found: {pix_path}",
        }

    pixelated_img = Image.open(pix_path).convert("RGB")

    # Determine render params ------------------------------------------------
    if mode == "blind":
        span_bbox = tuple(sample["span_bbox"])
        from cn_pixel.detect.mosaic_detector import _repixelation_residual
        residuals = []
        for bs_candidate in range(3, 13):
            r = _repixelation_residual(
                np.asarray(pixelated_img), span_bbox, bs_candidate,
            )
            if r is not None:
                residuals.append((r, bs_candidate))
        if residuals:
            residuals.sort(key=lambda x: x[0])
            estimated_bs = residuals[0][1]
        else:
            estimated_bs = 4
        surrounding = sample.get("surrounding_text_bboxes", [])
        params = estimate_render_params(pixelated_img, span_bbox, surrounding)
        block_size = estimated_bs
        font_size = params["font_size"]
        fg_color = params["fg_color"]
        bg_color = params["bg_color"]
        char_count = params["estimated_char_count"]
    else:
        block_size = sample["block_size"]
        font_size = default_font_size
        fg_color = DEFAULT_FG_COLOR
        bg_color = sample.get("bg_color", DEFAULT_BG_COLOR)
        span_bbox = tuple(sample["span_bbox"])
        char_count = mask_end - mask_start

    # Load/build fingerprint DB under a lock so concurrent threads don't
    # both build the same DB twice (disk/cpu wasteful but not unsafe).
    db_key = (font_path, font_size, block_size, fg_color, bg_color)
    try:
        with db_cache_lock:
            if db_key in db_cache:
                db = db_cache[db_key]
            else:
                db = load_or_build_db(
                    font_path=font_path,
                    font_size=font_size,
                    block_size=block_size,
                    fg_color=fg_color,
                    bg_color=bg_color,
                    cache=db_cache,
                )
    except Exception as e:
        return {
            "sample_id": sample_id,
            "span_type": span_type,
            "error": f"DB load/build failed: {e}",
        }

    render_params = {
        "font_path": font_path,
        "font_size": font_size,
        "block_size": block_size,
        "bg_color": bg_color,
        "fg_color": fg_color,
        "template_text": full_message,
        "mask_start": mask_start,
        "mask_end": mask_end,
        "span_bbox": list(span_bbox),
    }

    try:
        # VLM OCR — wrap network call in semaphore
        # Architectural separation (2026-04-23): VLM returns BOTH a full-string
        # candidate (only if length matches char_count) AND per-position hints
        # (length=char_count, "" for positions VLM didn't identify). Length is
        # structural (char_count), never trusted from VLM output.
        vlm_cand = ""
        vlm_per_pos: list[str] = [""] * char_count
        if vlm_client:
            with api_semaphore:
                vlm_cand, vlm_per_pos, _ = vlm_ocr(
                    vlm_client, vlm_model, pixelated_img,
                    context_before, context_after, char_count,
                    span_type=span_type,
                )

        # Stroke DB — build per (font_size, block_size) under lock
        # T-Ch2 (Phase 10): decoupled from use_stroke_features.  Previously this
        # was gated only on ``use_stroke_features`` (Phase 6 T55 candidate
        # injection), so the Phase 7 T93 log-likelihood channel silently
        # received ``stroke_db=None`` → stroke_log_lik ≡ 0 across 2648/2648
        # candidates in the 210-sample Phase 9 trace.  Now we also build when
        # ``use_stroke_channel`` is on (the decoder's T93 channel switch), so
        # both subsystems get a live stroke_db.
        stroke_db = None
        stroke_needed = (
            decode_config.use_stroke_features or decode_config.use_stroke_channel
        )
        if stroke_needed and stroke_db_cache is not None:
            sk = (font_size, block_size)
            with stroke_db_lock:
                if sk in stroke_db_cache:
                    stroke_db = stroke_db_cache[sk]
                else:
                    stroke_db = StrokeFeatureDB.build_multivariant_from_fingerprint_db(db)
                    stroke_db_cache[sk] = stroke_db

        # decode_span() internally calls proposer.propose() which is
        # semaphore+lock-guarded by ThreadSafeProposer.
        result = decode_span(
            fingerprint_db=db,
            pixelated_img=pixelated_img,
            span_bbox=span_bbox,
            char_count=char_count,
            context_before=context_before,
            context_after=context_after,
            render_params=render_params,
            proposer=proposer,
            config=decode_config,
            extra_candidates=[vlm_cand] if vlm_cand else None,
            extra_per_pos_hints=vlm_per_pos,
            bigram_lm=bigram_lm,
            stroke_db=stroke_db,
        )

        top1 = result.candidates[0] if result.candidates else ""
        em = 1 if top1 == ground_truth else 0
        char_acc = compute_char_accuracy(top1, ground_truth)

        result_record = {
            "sample_id": sample_id,
            "span_type": span_type,
            "block_size": block_size,
            "char_count": char_count,
            "context_before": context_before,
            "context_after": context_after,
            "ground_truth": ground_truth,
            "prediction": top1,
            "exact_match": em,
            "char_accuracy": round(char_acc, 4),
            "candidates": result.candidates,
            "scores": [round(s, 4) for s in result.scores],
            "token_usage": result.token_usage,
            "latency": round(result.elapsed_seconds, 3),
        }

        # T104: pass debug trace out-of-band via a sentinel key; main()
        # strips it before writing the summary JSON and writes each trace
        # to its own file under results/phase7_wechat/debug_traces/.
        if result.debug_trace is not None:
            result_record["_debug_trace"] = result.debug_trace

        if mode == "blind":
            result_record["estimated_params"] = {
                "block_size": block_size,
                "font_size": font_size,
                "fg_color": fg_color,
                "bg_color": bg_color,
                "char_count": char_count,
                "span_bbox": list(span_bbox),
            }
            result_record["gt_params"] = {
                "block_size": sample["block_size"],
                "font_size": 32,
                "bg_color": sample.get("bg_color", "#FFFFFF"),
                "span_bbox": sample["span_bbox"],
                "char_count": sample["mask_end"] - sample["mask_start"],
            }

        return result_record

    except Exception as e:
        return {
            "sample_id": sample_id,
            "span_type": span_type,
            "ground_truth": ground_truth,
            "error": str(e),
        }


def eval_one_sample_with_retry(
    sample: dict,
    ctx: dict,
    api_semaphore: threading.Semaphore,
    max_retries: int = 3,
    backoff_base: float = 2.0,
) -> dict:
    """Wrap eval_one_sample in an exponential-backoff retry for transient
    network errors. Only retries TRANSIENT_EXCEPTIONS; other errors bubble
    up and are caught inside eval_one_sample as an error-tagged result dict.
    """
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return eval_one_sample(sample, ctx, api_semaphore)
        except TRANSIENT_EXCEPTIONS as e:
            last_err = e
            if attempt == max_retries - 1:
                break
            sleep_s = backoff_base ** attempt + random.random()
            time.sleep(sleep_s)
    # Final failure after exhausting retries — return an error-tagged record
    # so the sample is not dropped silently.
    return {
        "sample_id": sample.get("id"),
        "span_type": sample.get("span_type", "unknown"),
        "ground_truth": sample.get("ground_truth", ""),
        "error": f"transient_retries_exhausted: {type(last_err).__name__}: {last_err}",
    }


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_wechat_pipeline(
    samples: list[dict],
    proposer: Proposer,
    decode_config: DecodeConfig,
    font_path: str,
    default_font_size: int,
    mode: str = "oracle",
    db_cache: dict | None = None,
    bigram_lm: BigramLM | None = None,
    stroke_db_cache: dict | None = None,
    vlm_client=None,
    vlm_model: str = "",
    concurrency: int = 4,
    retry_max: int = 3,
    retry_backoff: float = 2.0,
) -> list[dict]:
    """Evaluate all WeChat samples, return per-sample results list.

    Args:
        mode: 'oracle' uses GT params from metadata; 'blind' estimates all
              params from the image using Phase 3 detection modules.
        default_font_size: Font size from CLI (used in oracle mode).
        bigram_lm: Bigram language model for Viterbi decoding.
        stroke_db_cache: Cache for stroke feature DBs keyed by (font_size, block_size).
        vlm_client: OpenAI-compatible client for VLM OCR.
        vlm_model: Model name for VLM OCR.
    """

    # Concurrency-aware orchestration.
    # - api_semaphore caps in-flight network calls (LLM + VLM) across threads.
    # - ThreadSafeProposer serializes proposer.propose() (network + mutable
    #   cumulative-token counters) through semaphore + lock.
    # - db_cache and stroke_db_cache are guarded by their own locks so concurrent
    #   threads don't double-build the same DB.
    if db_cache is None:
        db_cache = {}

    api_semaphore = threading.Semaphore(concurrency)
    safe_proposer = ThreadSafeProposer(proposer, api_semaphore)

    ctx = {
        "proposer": safe_proposer,
        "decode_config": decode_config,
        "font_path": font_path,
        "default_font_size": default_font_size,
        "mode": mode,
        "db_cache": db_cache,
        "db_cache_lock": threading.Lock(),
        "bigram_lm": bigram_lm,
        "stroke_db_cache": stroke_db_cache,
        "stroke_db_lock": threading.Lock(),
        "vlm_client": vlm_client,
        "vlm_model": vlm_model,
    }

    # Header
    print(
        f"\n{'#':>4} | {'Type':^8} | {'BS':>3} | {'Len':>3} | "
        f"{'GT':^14} | {'Pred':^14} | {'EM':^3} | {'Acc':^6} | {'Tok':>5} | {'T':>5}"
    )
    print("-" * 95)

    per_sample: list[dict] = []
    print_lock = threading.Lock()
    completed = 0
    total = len(samples)

    # Optional tqdm progress bar; falls back to periodic stdout print.
    if _HAS_TQDM:
        pbar = tqdm(total=total, desc=f"eval (conc={concurrency})", ncols=80)
    else:
        pbar = None

    def _render_row(idx_display: int, record: dict) -> None:
        span_type = record.get("span_type", "unknown")
        if "error" in record:
            bs = record.get("block_size", "?")
            cc = record.get("char_count", "?")
            print(f"{idx_display:>4} | {span_type:^8} | {str(bs):>3} | "
                  f"{str(cc):>3} | ERROR: {record['error']}")
            return
        gt = record.get("ground_truth", "")
        pred = record.get("prediction", "")
        gt_display = gt[:6] + ".." if len(gt) > 6 else gt
        pred_display = pred[:6] + ".." if len(pred) > 6 else pred
        em = record.get("exact_match", 0)
        char_acc = record.get("char_accuracy", 0.0)
        print(
            f"{idx_display:>4} | {span_type:^8} | {record.get('block_size', '?'):>3} | "
            f"{record.get('char_count', '?'):>3} | "
            f"{gt_display:^14} | {pred_display:^14} | "
            f"{'Y' if em else 'N':^3} | {char_acc:>5.1%} | "
            f"{record.get('token_usage', 0):>5} | "
            f"{record.get('latency', 0.0):>4.1f}s"
        )

    # Sequential fast-path when concurrency == 1 preserves ordering/identity
    # behavior for easy comparison with the pre-refactor script.
    if concurrency <= 1:
        for idx, sample in enumerate(samples):
            record = eval_one_sample_with_retry(
                sample, ctx, api_semaphore,
                max_retries=retry_max, backoff_base=retry_backoff,
            )
            per_sample.append(record)
            _render_row(idx + 1, record)
            if pbar is not None:
                pbar.update(1)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(
                    eval_one_sample_with_retry,
                    s, ctx, api_semaphore, retry_max, retry_backoff,
                ): s
                for s in samples
            }
            for fut in as_completed(futures):
                try:
                    record = fut.result()
                except Exception as e:
                    # Should only happen for non-transient errors that weren't
                    # caught inside eval_one_sample — tag the sample and keep going.
                    s = futures[fut]
                    record = {
                        "sample_id": s.get("id"),
                        "span_type": s.get("span_type", "unknown"),
                        "ground_truth": s.get("ground_truth", ""),
                        "error": f"worker_exception: {type(e).__name__}: {e}",
                    }
                with print_lock:
                    per_sample.append(record)
                    completed += 1
                    _render_row(completed, record)
                    if pbar is not None:
                        pbar.update(1)
                    elif completed % max(1, total // 20) == 0:
                        print(f"[progress] {completed}/{total}")

    if pbar is not None:
        pbar.close()

    # Deterministic order independent of concurrency.
    per_sample.sort(key=lambda r: str(r.get("sample_id", "")))
    return per_sample


def build_summary_by_type(per_sample: list[dict]) -> dict[str, dict]:
    """Aggregate per-sample results by span_type."""
    type_groups: dict[str, dict] = {}

    for s in per_sample:
        if "error" in s:
            continue
        span_type = s.get("span_type", "unknown")
        if span_type not in type_groups:
            type_groups[span_type] = {"em": 0, "total": 0, "char_accs": [], "tokens": [], "latencies": []}
        g = type_groups[span_type]
        g["em"] += s["exact_match"]
        g["total"] += 1
        g["char_accs"].append(s["char_accuracy"])
        g["tokens"].append(s.get("token_usage", 0))
        g["latencies"].append(s.get("latency", 0))

    summary = {}
    for type_key in sorted(type_groups.keys()):
        g = type_groups[type_key]
        n = g["total"]
        summary[type_key] = {
            "em": g["em"],
            "total": n,
            "em_pct": round(100.0 * g["em"] / n, 2) if n > 0 else 0.0,
            "avg_char_acc": round(statistics.mean(g["char_accs"]), 4) if g["char_accs"] else 0.0,
            "avg_tokens": round(statistics.mean(g["tokens"]), 1) if g["tokens"] else 0.0,
            "avg_latency": round(statistics.mean(g["latencies"]), 3) if g["latencies"] else 0.0,
        }

    return summary


def build_summary_by_blocksize(per_sample: list[dict]) -> dict[str, dict]:
    """Aggregate per-sample results by block_size."""
    bs_groups: dict[int, dict] = {}
    for s in per_sample:
        if "error" in s:
            continue
        bs = s.get("block_size", 0)
        if bs not in bs_groups:
            bs_groups[bs] = {"em": 0, "total": 0, "char_accs": []}
        g = bs_groups[bs]
        g["em"] += s["exact_match"]
        g["total"] += 1
        g["char_accs"].append(s["char_accuracy"])
    summary = {}
    for bs in sorted(bs_groups.keys()):
        g = bs_groups[bs]
        n = g["total"]
        summary[str(bs)] = {
            "em": g["em"],
            "total": n,
            "em_pct": round(100.0 * g["em"] / n, 2) if n > 0 else 0.0,
            "avg_char_acc": round(statistics.mean(g["char_accs"]), 4) if g["char_accs"] else 0.0,
        }
    return summary


def print_summary_table(summary_by_type: dict[str, dict]) -> None:
    """Print a per-type summary table."""
    print(f"\n{'='*75}")
    print("SUMMARY BY span_type")
    print(f"{'='*75}")
    print(f"{'span_type':>12} | {'N':>4} | {'EM':>4} | {'EM%':>7} | {'CharAcc':>8} | {'Tok':>6} | {'Lat':>6}")
    print(f"{chr(9472)*75}")

    total_em = 0
    total_n = 0
    all_char_accs = []

    for type_key, s in sorted(summary_by_type.items()):
        print(
            f"{type_key:>12} | {s['total']:>4} | {s['em']:>4} | "
            f"{s['em_pct']:>6.1f}% | {s['avg_char_acc']:>7.1%} | "
            f"{s['avg_tokens']:>6.0f} | {s['avg_latency']:>5.2f}s"
        )
        total_em += s["em"]
        total_n += s["total"]
        all_char_accs.extend([s["avg_char_acc"]] * s["total"])

    if total_n > 0:
        overall_em_pct = 100.0 * total_em / total_n
        overall_char_acc = statistics.mean(all_char_accs) if all_char_accs else 0.0
        print(f"{chr(9472)*75}")
        print(
            f"{'OVERALL':>12} | {total_n:>4} | {total_em:>4} | "
            f"{overall_em_pct:>6.1f}% | {overall_char_acc:>7.1%} |"
        )


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline evaluation on WeChat screenshot dataset"
    )
    parser.add_argument(
        "--mode", type=str, choices=["blind", "oracle"], default="oracle",
        help="Evaluation mode: 'blind' (auto param estimation) or 'oracle' (GT params from metadata).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max samples to evaluate (for quick testing).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSON path. Default: results/phase7_wechat/eval_pipeline.json",
    )
    parser.add_argument(
        "--font-path", type=str, default=DEFAULT_FONT_PATH,
        help="Font path for rendering (default: msyh.ttc).",
    )
    parser.add_argument(
        "--font-size", type=int, default=DEFAULT_FONT_SIZE,
        help="Font size for rendering (default: 32 = 2x CSS 16px).",
    )
    parser.add_argument(
        "--n-candidates", type=int, default=5,
        help="Number of LLM candidates.",
    )
    parser.add_argument(
        "--visual-weight", type=float, default=0.5,
        help="Visual weight in joint scoring.",
    )
    parser.add_argument(
        "--use-viterbi", type=lambda x: x.lower() in ("true", "1", "yes"), default=True,
        help="Enable Viterbi decoding (default: True).",
    )
    parser.add_argument(
        "--use-per-block", type=lambda x: x.lower() in ("true", "1", "yes"), default=True,
        help="Enable per-block matching (default: True).",
    )
    parser.add_argument(
        "--api-base", type=str, default=None,
        help="LLM API base URL override.",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="LLM model name override.",
    )
    parser.add_argument(
        "--proxy", type=str, default=None,
        help="HTTP proxy for API calls.",
    )
    parser.add_argument(
        "--use-stroke", action="store_true",
        help="Enable stroke feature fusion (default: off).",
    )
    parser.add_argument(
        "--stroke-top-k", type=int, default=500,
        help="Stroke feature candidates per position.",
    )
    parser.add_argument(
        "--w-stroke", type=float, default=None,
        help="Override DecodeConfig.w_stroke (stroke log-lik weight in the "
             "joint posterior). Default: use DecodeConfig default (1.0). "
             "Useful for ranking-layer control runs under a fixed cache.",
    )
    parser.add_argument(
        "--per-block-top-k", type=int, default=2000,
        help="Fingerprint pre-filter size for per-block candidate.",
    )
    parser.add_argument(
        "--concurrency", type=int, default=4,
        help="Number of concurrent worker threads for per-sample eval. "
             "Caps in-flight LLM+VLM API calls via a semaphore. "
             "Set 1 for sequential behavior identical to the pre-refactor script.",
    )
    parser.add_argument(
        "--retry-max", type=int, default=3,
        help="Max retries for transient API errors (429, 5xx, network). Default 3.",
    )
    parser.add_argument(
        "--retry-backoff", type=float, default=2.0,
        help="Exponential backoff base for retries, in seconds. Default 2.0.",
    )
    parser.add_argument(
        "--dump-traces", action="store_true",
        help="T104: enable per-sample debug trace collection and dump each "
             "DecoderResult.debug_trace to "
             "results/phase7_wechat/debug_traces/<output_stem>/<sample_id>.json. "
             "Useful for post-hoc diagnosis without re-running LLM.",
    )
    parser.add_argument(
        "--llm-cache-mode", choices=["off", "record", "replay"], default="off",
        help="Phase 10 T-A-INFRA: record or replay all LLM+VLM chat.completions "
             "calls. 'record' appends every live API response to "
             "--llm-cache-path. 'replay' feeds responses from that file, "
             "bypassing the network (fail-fast on cache miss). 'off' is the "
             "legacy behavior. Use record then replay to compare source-level "
             "changes against the same candidate pool.",
    )
    parser.add_argument(
        "--llm-cache-path", type=str, default=None,
        help="Path to the record/replay jsonl file. Required when "
             "--llm-cache-mode is record or replay. Default path is "
             "results/phase7_wechat/cache/<timestamp>.jsonl.",
    )
    parser.add_argument(
        "--llm-cache-allow-miss", action="store_true",
        help="In replay mode, fall back to a live API call on cache miss "
             "(default: fail fast). Only use for debugging a partially-"
             "populated cache; breaks replay determinism.",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load WeChat metadata
    # ------------------------------------------------------------------
    metadata_path = PROJECT_ROOT / WECHAT_METADATA
    if not metadata_path.exists():
        print(f"ERROR: WeChat metadata not found: {metadata_path}")
        sys.exit(1)

    samples = load_wechat_samples(metadata_path, limit=args.limit)
    print(f"Loaded {len(samples)} WeChat samples")

    if not samples:
        print("ERROR: No samples to evaluate.")
        sys.exit(1)

    # Show span_type distribution
    type_counts: dict[str, int] = {}
    for s in samples:
        t = s.get("span_type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"span_type distribution: {type_counts}")

    # ------------------------------------------------------------------
    # Load API config from .env
    # ------------------------------------------------------------------
    env = load_env()
    api_base = args.api_base or "https://api.poe.com/v1"
    api_key = env.get("POE_API", "")
    model = args.model or "gemini-3-flash"
    proxy = args.proxy or env.get("HTTP_PROXY", "http://127.0.0.1:22307")

    if not api_key:
        print("ERROR: POE_API key not found in .env")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Build proposer
    # ------------------------------------------------------------------
    proposer_config = ProposerConfig(
        api_base=api_base,
        model=model,
        api_key=api_key,
        temperature=0.7,
        max_tokens_per_call=400,
        proxy_url=proxy,
    )
    proposer = Proposer(proposer_config)
    print(f"Proposer: {model} via {api_base} (proxy: {proxy})")

    # ------------------------------------------------------------------
    # Decode config (matching Phase 6 eval_phase6_baseline.py)
    # ------------------------------------------------------------------
    _decode_kwargs = dict(
        n_candidates=args.n_candidates,
        visual_weight=args.visual_weight,
        use_viterbi=args.use_viterbi,
        viterbi_beam_width=10,
        viterbi_lm_weight=1.0,
        viterbi_emission_temp=50.0,
        use_per_block=args.use_per_block,
        block_match_tolerance=20.0,
        per_block_top_k=args.per_block_top_k,
        use_stroke_features=args.use_stroke,
        stroke_top_k=args.stroke_top_k,
        enable_debug_trace=bool(args.dump_traces),
    )
    if args.w_stroke is not None:
        _decode_kwargs["w_stroke"] = float(args.w_stroke)
    decode_config = DecodeConfig(**_decode_kwargs)
    print(
        f"DecodeConfig: n_cand={decode_config.n_candidates}, vis_w={decode_config.visual_weight}, "
        f"viterbi={decode_config.use_viterbi}, per_block={decode_config.use_per_block}, "
        f"stroke={decode_config.use_stroke_features}"
    )
    print(f"Font: {args.font_path}, font_size={args.font_size}")
    print(f"Mode: {args.mode}")

    # ------------------------------------------------------------------
    # Load bigram LM (required for Viterbi)
    # ------------------------------------------------------------------
    bigram_lm = None
    if args.use_viterbi:
        lm_path = PROJECT_ROOT / "data" / "cache" / "bigram_lm.json"
        if lm_path.exists():
            bigram_lm = BigramLM.load(lm_path)
            print(f"Bigram LM: {bigram_lm.vocab_size} vocab")
        else:
            bigram_lm = BigramLM.build_from_jsonl_dir(PROJECT_ROOT / "data")
            bigram_lm.save(lm_path)
            print(f"Bigram LM: built ({bigram_lm.vocab_size} vocab)")

    # ------------------------------------------------------------------
    # Build VLM client (for extra_candidates)
    # ------------------------------------------------------------------
    vlm_client = build_vlm_client(api_base, api_key, proxy)
    print(f"VLM client: {model} via {api_base}")

    # ------------------------------------------------------------------
    # Phase 10 T-A-INFRA: LLM / VLM response cache (record or replay)
    # ------------------------------------------------------------------
    llm_cache = None
    if args.llm_cache_mode != "off":
        from cn_pixel.lm.call_cache import CallCache, set_active_cache
        if args.llm_cache_path:
            cache_path = Path(args.llm_cache_path)
        else:
            cache_root = PROJECT_ROOT / "results" / "phase7_wechat" / "cache"
            cache_root.mkdir(parents=True, exist_ok=True)
            cache_path = cache_root / f"{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        llm_cache = CallCache(
            mode=args.llm_cache_mode,
            path=cache_path,
            fail_on_miss=not args.llm_cache_allow_miss,
        )
        set_active_cache(llm_cache)
        print(
            f"LLM cache: mode={args.llm_cache_mode} path={cache_path} "
            f"fail_on_miss={llm_cache.fail_on_miss}"
        )

    # ------------------------------------------------------------------
    # Run evaluation
    # ------------------------------------------------------------------
    db_cache: dict = {}
    stroke_db_cache: dict = {}
    t0 = time.time()

    print(
        f"Concurrency: {args.concurrency} (retry_max={args.retry_max}, "
        f"retry_backoff={args.retry_backoff}s)"
    )

    per_sample = evaluate_wechat_pipeline(
        samples=samples,
        proposer=proposer,
        decode_config=decode_config,
        font_path=args.font_path,
        default_font_size=args.font_size,
        mode=args.mode,
        db_cache=db_cache,
        bigram_lm=bigram_lm,
        stroke_db_cache=stroke_db_cache,
        vlm_client=vlm_client,
        vlm_model=model,
        concurrency=args.concurrency,
        retry_max=args.retry_max,
        retry_backoff=args.retry_backoff,
    )

    elapsed = time.time() - t0
    print(f"\nTotal evaluation time: {elapsed:.1f}s")

    # Phase 10 T-A-INFRA: surface cache stats so record/replay usage is obvious.
    if llm_cache is not None:
        stats = llm_cache.stats()
        print(
            f"LLM cache stats: mode={llm_cache.mode} "
            f"hits={stats['mode_hits']} misses={stats['mode_misses']} "
            f"records_written={stats['records_written']}"
        )

    # ------------------------------------------------------------------
    # Build summary
    # ------------------------------------------------------------------
    summary_by_type = build_summary_by_type(per_sample)
    summary_by_blocksize = build_summary_by_blocksize(per_sample)
    print_summary_table(summary_by_type)

    # ------------------------------------------------------------------
    # Determine output path
    # ------------------------------------------------------------------
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = PROJECT_ROOT / "results" / "phase7_wechat" / f"eval_pipeline_{args.mode}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # T104: dump per-sample debug traces (if any) into a sibling dir,
    # then strip ``_debug_trace`` from per_sample records so the main
    # summary JSON stays slim.
    # ------------------------------------------------------------------
    debug_trace_dir: Path | None = None
    if args.dump_traces:
        trace_dir = (
            PROJECT_ROOT / "results" / "phase7_wechat"
            / "debug_traces" / output_path.stem
        )
        trace_dir.mkdir(parents=True, exist_ok=True)
        debug_trace_dir = trace_dir
        n_dumped = 0
        for rec in per_sample:
            trace = rec.pop("_debug_trace", None)
            if trace is None:
                continue
            sid = str(rec.get("sample_id") or "unknown")
            # Defensively sanitize sample_id for filename use.
            safe_sid = re.sub(r"[^\w\-.]+", "_", sid)
            trace_file = trace_dir / f"{safe_sid}.json"
            with open(trace_file, "w", encoding="utf-8") as tf:
                json.dump(trace, tf, ensure_ascii=False, indent=2)
            n_dumped += 1
        print(f"Dumped {n_dumped} debug traces -> {trace_dir}")
    else:
        # Defensive: strip ``_debug_trace`` even if the flag is off so a
        # mismatched DecodeConfig doesn't leak a giant dict into the JSON.
        for rec in per_sample:
            rec.pop("_debug_trace", None)

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    output_data = {
        "config": {
            "mode": args.mode,
            "dataset": "wechat_screenshots",
            "limit": args.limit,
            "font_path": args.font_path,
            "font_size": args.font_size,
            "model": model,
            "api_base": api_base,
            "decode_config": {
                "n_candidates": decode_config.n_candidates,
                "visual_weight": decode_config.visual_weight,
                "use_viterbi": decode_config.use_viterbi,
                "viterbi_beam_width": decode_config.viterbi_beam_width,
                "viterbi_lm_weight": decode_config.viterbi_lm_weight,
                "viterbi_emission_temp": decode_config.viterbi_emission_temp,
                "use_per_block": decode_config.use_per_block,
                "block_match_tolerance": decode_config.block_match_tolerance,
                "per_block_top_k": decode_config.per_block_top_k,
                "use_stroke_features": decode_config.use_stroke_features,
                "stroke_top_k": decode_config.stroke_top_k,
            },
            "bigram_lm_loaded": bigram_lm is not None,
            "vlm_enabled": True,
            "concurrency": args.concurrency,
            "retry_max": args.retry_max,
            "retry_backoff": args.retry_backoff,
            "total_samples": len(samples),
            "total_time_seconds": round(elapsed, 1),
            "timestamp": time.strftime("%Y%m%d_%H%M%S"),
            "debug_trace_dir": str(debug_trace_dir) if debug_trace_dir else None,
            "llm_cache": (
                {
                    "mode": llm_cache.mode,
                    "path": str(llm_cache.path),
                    "fail_on_miss": llm_cache.fail_on_miss,
                    "stats": llm_cache.stats(),
                }
                if llm_cache is not None
                else {"mode": "off"}
            ),
        },
        "summary_by_type": summary_by_type,
        "summary_by_blocksize": summary_by_blocksize,
        "per_sample": per_sample,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
