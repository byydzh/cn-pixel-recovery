"""Per-block exact matching for pixelated text recovery.

Treats each mosaic block as an independent constraint: a candidate must match
ALL blocks within tolerance, not just on average.  This gives much stronger
discriminative power than MSE-based comparison.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

from ..data.render import RenderConfig, estimate_span_bbox, pixelate_region, render_single_line

DEFAULT_BG_COLOR = "#FFFFFF"
DEFAULT_FG_COLOR = "#111111"


# ---------------------------------------------------------------------------
# 1. extract_block_grid
# ---------------------------------------------------------------------------

def extract_block_grid(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    block_size: int,
) -> np.ndarray:
    """Extract mosaic block average colours from an image region.

    Mirrors the internal BOX-downscale step of ``pixelate_region``:
      crop at *bbox* -> resize to (W//bs, H//bs) via BOX averaging.

    Returns
    -------
    np.ndarray
        Shape ``(grid_h, grid_w, 3)`` float32, values in [0, 255].
    """
    left, top, right, bottom = bbox
    left = max(0, left)
    top = max(0, top)
    right = min(image.width, right)
    bottom = min(image.height, bottom)
    if right <= left or bottom <= top:
        return np.empty((0, 0, 3), dtype=np.float32)

    region = image.crop((left, top, right, bottom))
    small_w = max(1, region.width // block_size)
    small_h = max(1, region.height // block_size)
    small = region.resize((small_w, small_h), resample=Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. per_block_match_score
# ---------------------------------------------------------------------------

def per_block_match_score(
    query_grid: np.ndarray,
    candidate_grid: np.ndarray,
    tolerance: float = 3.0,
) -> dict[str, float | int]:
    """Compare two block grids per-block using L-infinity per block.

    Parameters
    ----------
    query_grid, candidate_grid : np.ndarray
        Shape ``(H, W, 3)`` float32.
    tolerance : float
        Maximum allowed L-inf channel difference per block.

    Returns
    -------
    dict with keys:
        match_ratio   – fraction of blocks within tolerance
        max_block_error – largest per-block L-inf error
        mean_block_error – mean of per-block L-inf errors
        n_matching    – number of blocks within tolerance
        n_total       – total number of blocks compared
    """
    if query_grid.shape != candidate_grid.shape:
        raise ValueError(
            f"Grid shapes must match: {query_grid.shape} vs {candidate_grid.shape}"
        )
    if query_grid.size == 0:
        return {
            "match_ratio": 1.0,
            "max_block_error": 0.0,
            "mean_block_error": 0.0,
            "n_matching": 0,
            "n_total": 0,
        }

    # Per-block L-inf = max absolute channel difference
    diff = np.abs(query_grid - candidate_grid)           # (H, W, 3)
    block_linf = diff.max(axis=-1)                       # (H, W)

    n_total = int(block_linf.size)
    matching = block_linf <= tolerance
    n_matching = int(matching.sum())

    return {
        "match_ratio": n_matching / n_total if n_total > 0 else 1.0,
        "max_block_error": float(block_linf.max()),
        "mean_block_error": float(block_linf.mean()),
        "n_matching": n_matching,
        "n_total": n_total,
    }


# ---------------------------------------------------------------------------
# 3. char_block_range
# ---------------------------------------------------------------------------

def char_block_range(
    char_bbox: tuple[int, int, int, int],
    span_bbox: tuple[int, int, int, int],
    block_size: int,
) -> tuple[int, int, int, int]:
    """Map a character pixel bbox to block-index range within the span grid.

    Returns ``(bl, bt, br, bb)`` – block column/row indices such that
    ``grid[bt:bb, bl:br]`` covers the character.

    Interior blocks (fully within the character, no neighbour bleeding)
    can be obtained as ``grid[bt:bb, bl+1:br-1]``.
    """
    sl, st, sr, sb = span_bbox
    cl, ct, cr, cb = char_bbox

    bl = (cl - sl) / block_size
    bt = (ct - st) / block_size
    br = (cr - sl) / block_size
    bb = (cb - st) / block_size

    # floor for left/top, ceil for right/bottom – covers all touched blocks
    bl = max(0, int(math.floor(bl)))
    bt = max(0, int(math.floor(bt)))
    br = int(math.ceil(br))
    bb = int(math.ceil(bb))

    return bl, bt, br, bb


# ---------------------------------------------------------------------------
# helpers – build full text & render config from render_params
# ---------------------------------------------------------------------------

def _build_full_text(candidate_text: str, render_params: Mapping[str, Any]) -> str:
    template = render_params.get("template_text") or render_params.get("text", "")
    mask_start = render_params.get("mask_start")
    mask_end = render_params.get("mask_end")
    if template and mask_start is not None and mask_end is not None:
        s, e = int(mask_start), int(mask_end)
        return f"{template[:s]}{candidate_text}{template[e:]}"
    return candidate_text


def _build_render_config(render_params: Mapping[str, Any], img_width: int) -> RenderConfig:
    fg = str(render_params.get("fg_color", render_params.get("text_color", DEFAULT_FG_COLOR)))
    bg = str(render_params.get("bg_color", DEFAULT_BG_COLOR))
    return RenderConfig(
        font_path=str(render_params["font_path"]),
        font_size=int(render_params["font_size"]),
        line_width=img_width,
        text_color=fg,
        bg_color=bg,
    )


def _pil_to_real_affine(
    render_params: Mapping[str, Any],
    char_bboxes: tuple[tuple[int, int, int, int] | None, ...],
) -> tuple[float, float, float, float] | None:
    """Compute affine mapping from PIL layout coords to Chromium screenshot coords.

    Uses the masked character range in both coordinate systems as anchor points.

    Returns ``(scale_x, scale_y, offset_x, offset_y)`` such that::

        real_x = offset_x + pil_x * scale_x
        real_y = offset_y + pil_y * scale_y

    Returns *None* when the mapping cannot be established.
    """
    span_bbox_raw = render_params.get("span_bbox")
    ms = render_params.get("mask_start")
    me = render_params.get("mask_end")
    if span_bbox_raw is None or ms is None or me is None:
        return None

    ms, me = int(ms), int(me)
    real_left, real_top = int(span_bbox_raw[0]), int(span_bbox_raw[1])
    real_right, real_bottom = int(span_bbox_raw[2]), int(span_bbox_raw[3])

    pil_mask_bboxes = [
        char_bboxes[i]
        for i in range(ms, min(me, len(char_bboxes)))
        if char_bboxes[i] is not None
    ]
    if not pil_mask_bboxes:
        return None

    pil_left = min(b[0] for b in pil_mask_bboxes)
    pil_top = min(b[1] for b in pil_mask_bboxes)
    pil_right = max(b[2] for b in pil_mask_bboxes)
    pil_bottom = max(b[3] for b in pil_mask_bboxes)

    pil_w = max(1, pil_right - pil_left)
    pil_h = max(1, pil_bottom - pil_top)
    real_w = max(1, real_right - real_left)
    real_h = max(1, real_bottom - real_top)

    scale_x = real_w / pil_w
    scale_y = real_h / pil_h
    offset_x = real_left - pil_left * scale_x
    offset_y = real_top - pil_top * scale_y

    return scale_x, scale_y, offset_x, offset_y


def _map_bbox(
    bbox: tuple[int, int, int, int],
    affine: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """Map a PIL bbox to Chromium coordinates using an affine transform."""
    scale_x, scale_y, offset_x, offset_y = affine
    left, top, right, bottom = bbox
    return (
        int(round(offset_x + left * scale_x)),
        int(round(offset_y + top * scale_y)),
        int(round(offset_x + right * scale_x)),
        int(round(offset_y + bottom * scale_y)),
    )


def _render_and_paste(
    full_text: str,
    config: RenderConfig,
    target_width: int,
    target_height: int,
    render_params: Mapping[str, Any] | None = None,
) -> Image.Image:
    """Render text and paste onto a canvas matching original image dimensions.

    When *render_params* contains ``span_bbox``, ``mask_start`` and
    ``mask_end``, the PIL-rendered text is affine-mapped so that the masked
    character range aligns exactly with the Chromium ``span_bbox`` coordinates.
    """
    rendered = render_single_line(full_text, config)
    img = rendered.image

    if render_params is not None:
        affine = _pil_to_real_affine(render_params, rendered.char_bboxes)
        if affine is not None:
            scale_x, scale_y, offset_x, offset_y = affine
            new_w = max(1, int(round(img.width * scale_x)))
            new_h = max(1, int(round(img.height * scale_y)))
            resized = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
            paste_x = int(round(offset_x))
            paste_y = int(round(offset_y))
            canvas = Image.new("RGB", (target_width, target_height), config.bg_color)
            canvas.paste(resized, (paste_x, paste_y))
            return canvas

    # Fallback: no coordinate alignment possible
    if img.width == target_width and img.height == target_height:
        return img
    canvas = Image.new("RGB", (target_width, target_height), config.bg_color)
    crop_box = (0, 0, min(img.width, target_width), min(img.height, target_height))
    canvas.paste(img.crop(crop_box), (0, 0))
    return canvas


def _resolve_span_bbox(
    render_params: Mapping[str, Any],
) -> tuple[int, int, int, int]:
    """Return span_bbox from render_params (list or tuple)."""
    bbox = render_params["span_bbox"]
    return (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))


def _load_image(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as handle:
        return handle.convert("RGB")


# ---------------------------------------------------------------------------
# 4. score_candidate_per_block
# ---------------------------------------------------------------------------

def score_candidate_per_block(
    candidate_text: str,
    original_pixelated: Image.Image | str | Path,
    render_params: Mapping[str, Any],
    tolerance: float = 3.0,
) -> dict[str, float | int]:
    """Full-span per-block scoring.

    Constructs the full text from template + candidate, renders it,
    pixelates the span region, and compares block grids.
    """
    original = _load_image(original_pixelated)
    block_size = int(render_params["block_size"])
    span_bbox = _resolve_span_bbox(render_params)
    config = _build_render_config(render_params, original.width)

    full_text = _build_full_text(candidate_text, render_params)

    # Render candidate (affine-aligned to span_bbox)
    canvas = _render_and_paste(full_text, config, original.width, original.height, render_params)

    # Pixelate the span region on the candidate
    candidate_pix = pixelate_region(canvas, span_bbox, block_size)

    # Extract block grids from both
    query_grid = extract_block_grid(original, span_bbox, block_size)
    cand_grid = extract_block_grid(candidate_pix, span_bbox, block_size)

    return per_block_match_score(query_grid, cand_grid, tolerance)


# ---------------------------------------------------------------------------
# 5. score_candidate_per_char_blocks
# ---------------------------------------------------------------------------

def score_candidate_per_char_blocks(
    candidate_text: str,
    original_pixelated: Image.Image | str | Path,
    render_params: Mapping[str, Any],
    tolerance: float = 3.0,
) -> list[dict[str, Any]]:
    """Per-character per-block scoring.

    For each character in the masked span, extracts that character's block
    range from the span grid and compares only those blocks.  Also provides
    an *interior-only* score that excludes boundary block columns (avoids
    neighbour bleeding).
    """
    # T75: verify mask_end contract before we do any expensive rendering.
    # If caller supplied mask_end in render_params, it must match
    # (mask_start + len(candidate_text)); otherwise the caller built
    # render_params for a different candidate length and downstream per-char
    # bookkeeping will silently be wrong. Warn (don't abort) because the
    # recompute below still produces a correct mask_end for this candidate.
    mask_start = int(render_params.get("mask_start", 0))
    mask_end_in = render_params.get("mask_end")
    expected_mask_end = mask_start + len(candidate_text)
    if mask_end_in is not None and int(mask_end_in) != expected_mask_end:
        logger.warning(
            "T75: mask_end mismatch in score_candidate_per_char_blocks: "
            "render_params['mask_end']=%s vs mask_start(%s)+len(candidate_text)(%s)=%s; "
            "using recomputed value",
            int(mask_end_in), mask_start, len(candidate_text), expected_mask_end,
        )
    mask_end = expected_mask_end

    original = _load_image(original_pixelated)
    block_size = int(render_params["block_size"])
    span_bbox = _resolve_span_bbox(render_params)
    config = _build_render_config(render_params, original.width)

    full_text = _build_full_text(candidate_text, render_params)

    # Render candidate + pixelate (affine-aligned to span_bbox)
    canvas = _render_and_paste(full_text, config, original.width, original.height, render_params)
    candidate_pix = pixelate_region(canvas, span_bbox, block_size)

    # Full span block grids
    query_grid = extract_block_grid(original, span_bbox, block_size)
    cand_grid = extract_block_grid(candidate_pix, span_bbox, block_size)
    grid_h, grid_w = query_grid.shape[:2]

    # Get character bboxes via layout + affine mapping
    rendered_sample = render_single_line(full_text, config)
    char_bboxes = rendered_sample.char_bboxes
    affine = _pil_to_real_affine(render_params, char_bboxes)

    results: list[dict[str, Any]] = []
    for i, ci in enumerate(range(mask_start, mask_end)):
        char = candidate_text[i]
        cbbox = char_bboxes[ci] if ci < len(char_bboxes) else None
        if cbbox is None:
            results.append({
                "char_index": i,
                "char": char,
                "full": {"match_ratio": 1.0, "max_block_error": 0.0, "mean_block_error": 0.0, "n_matching": 0, "n_total": 0},
                "interior": {"match_ratio": 1.0, "max_block_error": 0.0, "mean_block_error": 0.0, "n_matching": 0, "n_total": 0},
            })
            continue

        # Map PIL char bbox to Chromium coordinates
        if affine is not None:
            cbbox = _map_bbox(cbbox, affine)

        bl, bt, br, bb = char_block_range(cbbox, span_bbox, block_size)
        # Clamp to grid
        bl = max(0, min(bl, grid_w))
        bt = max(0, min(bt, grid_h))
        br = max(0, min(br, grid_w))
        bb = max(0, min(bb, grid_h))

        # Full character block range
        q_sub = query_grid[bt:bb, bl:br]
        c_sub = cand_grid[bt:bb, bl:br]
        full_score = per_block_match_score(q_sub, c_sub, tolerance)

        # Interior: exclude left and right boundary columns
        int_bl = bl + 1
        int_br = br - 1
        if int_bl < int_br:
            q_int = query_grid[bt:bb, int_bl:int_br]
            c_int = cand_grid[bt:bb, int_bl:int_br]
            int_score = per_block_match_score(q_int, c_int, tolerance)
        else:
            int_score = {
                "match_ratio": 1.0,
                "max_block_error": 0.0,
                "mean_block_error": 0.0,
                "n_matching": 0,
                "n_total": 0,
            }

        results.append({
            "char_index": i,
            "char": char,
            "block_range": (bl, bt, br, bb),
            "full": full_score,
            "interior": int_score,
        })

    return results


# ---------------------------------------------------------------------------
# 6. rerank_candidates_by_blocks
# ---------------------------------------------------------------------------

def rerank_candidates_by_blocks(
    candidates: Sequence[str],
    original_pixelated: Image.Image | str | Path,
    render_params: Mapping[str, Any],
    tolerance: float = 3.0,
) -> list[tuple[str, dict[str, float | int]]]:
    """Score each candidate by per-block matching and return sorted best-first.

    Sorting key: match_ratio descending, then mean_block_error ascending.
    """
    original = _load_image(original_pixelated)
    scored: list[tuple[str, dict[str, float | int]]] = []
    for cand in candidates:
        result = score_candidate_per_block(
            cand, original, render_params, tolerance
        )
        scored.append((cand, result))

    scored.sort(key=lambda x: (-x[1]["match_ratio"], x[1]["mean_block_error"]))
    return scored


# ---------------------------------------------------------------------------
# 7. Shift-tolerant NCC + log-likelihood  (T92)
# ---------------------------------------------------------------------------

def _ncc_flat(x: np.ndarray, y: np.ndarray) -> float:
    """Normalised cross-correlation of two equal-size arrays (flattened).

    Returns 0.0 when either input has zero standard deviation (degenerate
    constant region — NCC is undefined and we must not divide by zero).
    """
    if x.size == 0 or y.size == 0 or x.size != y.size:
        return 0.0
    xf = x.astype(np.float64).ravel()
    yf = y.astype(np.float64).ravel()
    xm = xf - xf.mean()
    ym = yf - yf.mean()
    sx = float(np.sqrt((xm * xm).sum()))
    sy = float(np.sqrt((ym * ym).sum()))
    if sx == 0.0 or sy == 0.0:
        return 0.0
    ncc = float((xm * ym).sum() / (sx * sy))
    # Clamp to [-1, 1] against fp rounding error.
    if ncc > 1.0:
        return 1.0
    if ncc < -1.0:
        return -1.0
    return ncc


def shift_tolerant_ncc(
    query_grid: np.ndarray,
    candidate_grid: np.ndarray,
    shift_range: int = 2,
) -> tuple[float, tuple[int, int]]:
    """Max NCC over an integer ``(dx, dy)`` shift window on block grids.

    For each ``(dx, dy)`` in ``[-shift_range, shift_range]^2`` we shift
    ``candidate_grid`` by ``(dx, dy)`` and compute NCC on the overlapping
    region (both sides cropped so shapes align).  Returns the best NCC and
    the winning shift.

    The shift acts on *block grid* coordinates, so ``dx=1`` corresponds to a
    sub-pixel shift of one block in pixel space — the natural unit for
    tolerating cross-engine rendering jitter of a block or so.
    """
    if query_grid.ndim != 3 or candidate_grid.ndim != 3:
        return 0.0, (0, 0)
    H, W = query_grid.shape[:2]
    if candidate_grid.shape[:2] != (H, W):
        return 0.0, (0, 0)
    if H == 0 or W == 0:
        return 0.0, (0, 0)

    # Cap shift_range at grid - 1 (can't shift further than the grid allows).
    max_r = max(0, min(shift_range, H - 1, W - 1))

    best_ncc = -2.0  # strictly below any valid NCC in [-1, 1]
    best_shift = (0, 0)

    for dy in range(-max_r, max_r + 1):
        # Rows to keep in query (qy) and candidate (cy) so both address
        # the same underlying region after a dy shift of the candidate.
        if dy >= 0:
            qy_s, qy_e = dy, H
            cy_s, cy_e = 0, H - dy
        else:
            qy_s, qy_e = 0, H + dy
            cy_s, cy_e = -dy, H

        for dx in range(-max_r, max_r + 1):
            if dx >= 0:
                qx_s, qx_e = dx, W
                cx_s, cx_e = 0, W - dx
            else:
                qx_s, qx_e = 0, W + dx
                cx_s, cx_e = -dx, W

            if qy_e <= qy_s or qx_e <= qx_s:
                continue

            q_view = query_grid[qy_s:qy_e, qx_s:qx_e, :]
            c_view = candidate_grid[cy_s:cy_e, cx_s:cx_e, :]
            ncc = _ncc_flat(q_view, c_view)
            if ncc > best_ncc:
                best_ncc = ncc
                best_shift = (dx, dy)

    if best_ncc < -1.0:  # loop never ran (shouldn't happen given early returns)
        return 0.0, (0, 0)
    return best_ncc, best_shift


def ncc_log_likelihood(
    query_grid: np.ndarray,
    candidate_grid: np.ndarray,
    shift_range: int = 2,
    noise_sigma: float = 0.2,
) -> dict[str, Any]:
    """Shift-tolerant NCC + Gaussian log-likelihood on two block grids.

    Returns a dict with ``ncc``, ``best_shift``, ``log_likelihood`` and
    legacy-compat ``match_ratio``.  This helper is grid-level: use
    :func:`score_candidate_per_block_ncc` for the full render + pixelate
    pipeline.
    """
    ncc, best_shift = shift_tolerant_ncc(query_grid, candidate_grid, shift_range)
    sigma = max(float(noise_sigma), 1e-6)
    log_lik = (ncc - 1.0) / (2.0 * sigma * sigma)
    match_ratio = (ncc + 1.0) / 2.0
    return {
        "ncc": float(ncc),
        "best_shift": (int(best_shift[0]), int(best_shift[1])),
        "log_likelihood": float(log_lik),
        "match_ratio": float(match_ratio),
        "noise_sigma": float(sigma),
    }


def score_candidate_per_block_ncc(
    candidate_text: str,
    original_pixelated: Image.Image | str | Path,
    render_params: Mapping[str, Any],
    shift_range: int = 2,
    noise_sigma: float = 0.2,
) -> dict[str, Any]:
    """Shift-tolerant NCC + log-likelihood similarity (T92).

    Mirrors the pipeline of :func:`score_candidate_per_block` (affine-aware
    render, pixelate, extract block grids) but replaces the hard-threshold
    L-inf per-block count with a continuous normalised cross-correlation
    score that tolerates small ``(dx, dy)`` shifts in block-grid space.

    Parameters
    ----------
    candidate_text : str
        Masked-span candidate text.
    original_pixelated : PIL.Image.Image | str | Path
        Query pixelated image (or a path to it).
    render_params : Mapping
        Render parameters, same contract as :func:`score_candidate_per_block`
        (``font_path``, ``font_size``, ``block_size``, ``span_bbox``,
        ``mask_start``, ``mask_end``, optional colours / template).
    shift_range : int, default 2
        Search ``(dx, dy) in [-shift_range, shift_range]^2`` on the block
        grid.  Two blocks covers the observed cross-engine jitter with margin.
    noise_sigma : float, default 0.2
        Gaussian noise scale for the log-likelihood
        ``log p(obs | cand) = (ncc - 1) / (2 * sigma^2)``.  sigma=0.2 gives
        log_lik in ``[-12.5, 0]`` for ncc in ``[0, 1]``.

    Returns
    -------
    dict
        ``ncc`` : float in ``[-1, 1]`` — max NCC over the shift window.
        ``best_shift`` : ``(dx, dy)`` that maximised NCC.
        ``log_likelihood`` : float in ``(-inf, 0]`` — Gaussian log-lik.
        ``match_ratio`` : float in ``[0, 1]`` — ``(ncc + 1) / 2`` for legacy
            callers (kept on the return contract during the T94 transition).
        ``noise_sigma`` : echoes the ``noise_sigma`` actually used.
        ``n_total`` : number of overlapping blocks at the best shift.
    """
    original = _load_image(original_pixelated)
    block_size = int(render_params["block_size"])
    span_bbox = _resolve_span_bbox(render_params)
    config = _build_render_config(render_params, original.width)

    full_text = _build_full_text(candidate_text, render_params)

    # Render candidate (affine-aligned to span_bbox)
    canvas = _render_and_paste(full_text, config, original.width, original.height, render_params)

    # Pixelate the span region on the candidate
    candidate_pix = pixelate_region(canvas, span_bbox, block_size)

    # Extract block grids from both
    query_grid = extract_block_grid(original, span_bbox, block_size)
    cand_grid = extract_block_grid(candidate_pix, span_bbox, block_size)

    # Guard: if either grid is empty, return neutral/very-low scores.
    if query_grid.size == 0 or cand_grid.size == 0 or query_grid.shape != cand_grid.shape:
        sigma = max(float(noise_sigma), 1e-6)
        return {
            "ncc": 0.0,
            "best_shift": (0, 0),
            "log_likelihood": (0.0 - 1.0) / (2.0 * sigma * sigma),
            "match_ratio": 0.5,
            "noise_sigma": float(sigma),
            "n_total": 0,
        }

    result = ncc_log_likelihood(
        query_grid, cand_grid,
        shift_range=shift_range, noise_sigma=noise_sigma,
    )
    result["n_total"] = int(query_grid.shape[0] * query_grid.shape[1])
    return result
