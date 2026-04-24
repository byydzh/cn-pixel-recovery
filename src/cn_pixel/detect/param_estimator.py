from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
)
DEFAULT_FG_COLOR = "#111111"
DEFAULT_BG_COLOR = "#FFFFFF"


def estimate_render_params(
    image: Image.Image | str | Path,
    mosaic_bbox: Sequence[int],
    surrounding_text_bboxes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    target_bbox = _normalize_bbox(mosaic_bbox)
    target_width = max(1, target_bbox[2] - target_bbox[0])
    target_height = max(1, target_bbox[3] - target_bbox[1])
    parsed_neighbors = _prepare_neighbors(surrounding_text_bboxes, target_bbox)

    font_size = _weighted_quantile(
        [(item["font_size"], item["weight"]) for item in parsed_neighbors if item["font_size"] is not None],
        fallback=max(10, round(target_height * 0.9)),
    )
    line_height = _weighted_quantile(
        [(item["line_height"], item["weight"]) for item in parsed_neighbors if item["line_height"] is not None],
        fallback=max(font_size, round(target_height * 1.25)),
    )
    fg_color = _weighted_color(
        [(item["fg_color"], item["weight"]) for item in parsed_neighbors if item["fg_color"] is not None],
        fallback=DEFAULT_FG_COLOR,
    )
    bg_color = _sample_background_color(image, target_bbox)

    observed_char_width = _weighted_quantile(
        [(item["char_width"], item["weight"]) for item in parsed_neighbors if item["char_width"] is not None],
        fallback=max(1.0, font_size * 0.95),
    )
    observed_char_width = max(float(observed_char_width), float(font_size) * 0.95)
    estimated_char_count = estimate_char_count(
        mosaic_bbox=target_bbox,
        estimated_font_size=font_size,
        estimated_char_width=observed_char_width,
    )
    line_spacing = max(0, round(line_height - font_size))

    return {
        "font_path": _default_font_path(),
        "font_size": int(font_size),
        "line_height": int(line_height),
        "line_spacing": int(line_spacing),
        "fg_color": str(fg_color),
        "bg_color": str(bg_color),
        "estimated_char_width": float(observed_char_width),
        "estimated_char_count": int(estimated_char_count),
        "span_bbox": tuple(int(value) for value in target_bbox),
    }


def estimate_char_count(
    mosaic_bbox: Sequence[int],
    estimated_font_size: int,
    estimated_char_width: float | None = None,
) -> int:
    left, top, right, bottom = _normalize_bbox(mosaic_bbox)
    width = max(1, right - left)
    char_width = float(estimated_char_width) if estimated_char_width is not None else max(1.0, estimated_font_size * 0.95)
    return max(1, int(round(width / max(1.0, char_width))))


def _prepare_neighbors(
    surrounding_text_bboxes: Sequence[Mapping[str, Any]],
    target_bbox: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    target_cx = (target_bbox[0] + target_bbox[2]) / 2.0
    target_cy = (target_bbox[1] + target_bbox[3]) / 2.0
    target_height = max(1.0, float(target_bbox[3] - target_bbox[1]))
    items: list[dict[str, Any]] = []
    for raw in surrounding_text_bboxes:
        bbox = raw.get("bbox")
        if bbox is None:
            continue
        bbox = _normalize_bbox(bbox)
        if bbox == target_bbox:
            continue
        text = str(raw.get("text", "")).strip()
        if not text:
            continue
        font_size = _parse_px(raw.get("font_size"))
        line_height = _parse_px(raw.get("line_height"))
        fg_color = _parse_color(raw.get("color"))
        char_count = _normalized_char_count(text)
        width = max(1.0, float(bbox[2] - bbox[0]))
        char_width = width / max(1, char_count)

        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        dx = abs(cx - target_cx)
        dy = abs(cy - target_cy)
        vertical_overlap = max(0.0, min(target_bbox[3], bbox[3]) - max(target_bbox[1], bbox[1]))
        overlap_ratio = vertical_overlap / min(target_height, max(1.0, float(bbox[3] - bbox[1])))
        same_row_bonus = 3.0 if overlap_ratio >= 0.5 else 1.0
        weight = same_row_bonus / (1.0 + dx / max(40.0, target_height * 4.0) + dy / max(12.0, target_height))

        items.append(
            {
                "bbox": bbox,
                "text": text,
                "font_size": font_size,
                "line_height": line_height,
                "fg_color": fg_color,
                "char_width": float(char_width),
                "weight": float(weight),
            }
        )
    items.sort(key=lambda item: float(item["weight"]), reverse=True)
    return items[:24]


def _sample_background_color(
    image: Image.Image | str | Path,
    bbox: tuple[int, int, int, int],
    block_size: int = 4,
    render_offset: int = 0,
) -> str:
    """Estimate the effective background color for fingerprint DB building.

    Samples the brightest pixel blocks *inside* the pixelated region to
    capture the actual background as rendered (including anti-aliasing
    effects from pixelation). Falls back to surrounding strip sampling
    if the internal region is too small.

    Parameters
    ----------
    render_offset : int
        Per-channel offset applied to the sampled bg_color. Default 0.
        Only useful for real browser screenshots where PIL rendering
        differs from browser rendering. For PIL-rendered data (task16b),
        should be 0.
    """
    if isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    else:
        pil_image = Image.open(image).convert("RGB")
    array = np.asarray(pil_image, dtype=np.uint8)
    x1, y1, x2, y2 = bbox

    # --- Method A: sample brightest blocks inside the pixelated region ---
    region = array[y1:y2, x1:x2]
    h, w = region.shape[:2] if region.ndim >= 2 else (0, 0)
    rgb = None

    if h >= block_size and w >= block_size:
        block_colors: list[np.ndarray] = []
        for by in range(0, h, block_size):
            for bx in range(0, w, block_size):
                cy = min(by + block_size // 2, h - 1)
                cx = min(bx + block_size // 2, w - 1)
                block_colors.append(region[cy, cx])
        if len(block_colors) >= 4:
            block_arr = np.array(block_colors, dtype=np.float64)
            luminances = block_arr.mean(axis=1)
            threshold_idx = max(1, int(len(luminances) * 0.7))
            brightest_indices = np.argsort(luminances)[threshold_idx:]
            brightest_pixels = block_arr[brightest_indices]
            rgb = np.median(brightest_pixels, axis=0)

    # --- Fallback: sample surrounding strips ---
    if rgb is None:
        pad = max(4, round(min(x2 - x1, y2 - y1) * 0.3))
        strips: list[np.ndarray] = []
        if y1 > 0:
            strips.append(array[max(0, y1 - pad) : y1, x1:x2])
        if y2 < array.shape[0]:
            strips.append(array[y2 : min(array.shape[0], y2 + pad), x1:x2])
        if x1 > 0:
            strips.append(array[y1:y2, max(0, x1 - pad) : x1])
        if x2 < array.shape[1]:
            strips.append(array[y1:y2, x2 : min(array.shape[1], x2 + pad)])
        strips = [strip.reshape(-1, 3) for strip in strips if strip.size > 0]
        if not strips:
            return DEFAULT_BG_COLOR
        pixels = np.concatenate(strips, axis=0)
        rgb = np.median(pixels, axis=0)

    # --- Apply render offset calibration ---
    rgb = np.clip(rgb + render_offset, 0, 255)
    return _rgb_to_hex(rgb)


def _weighted_quantile(values: Sequence[tuple[float, float]], *, fallback: float) -> int:
    if not values:
        return int(round(fallback))
    ordered = sorted((float(value), float(weight)) for value, weight in values if weight > 0)
    total_weight = sum(weight for _, weight in ordered)
    threshold = total_weight / 2.0
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return int(round(value))
    return int(round(ordered[-1][0]))


def _weighted_color(values: Sequence[tuple[str, float]], *, fallback: str) -> str:
    if not values:
        return fallback
    ordered = sorted(
        ((str(value).upper(), float(weight)) for value, weight in values if weight > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    if not ordered:
        return fallback
    return ordered[0][0]


def _parse_px(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text == "normal":
        return None
    if text.endswith("px"):
        text = text[:-2]
    try:
        return int(round(float(text)))
    except ValueError:
        return None


def _parse_color(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text == "transparent" or text.startswith("rgba(0, 0, 0, 0"):
        return None
    if text.startswith("#"):
        return text.upper()
    if text.startswith("rgb"):
        start = text.find("(")
        end = text.find(")")
        if start == -1 or end == -1:
            return None
        parts = [part.strip() for part in text[start + 1 : end].split(",")]
        if len(parts) < 3:
            return None
        try:
            rgb = [float(parts[0]), float(parts[1]), float(parts[2])]
        except ValueError:
            return None
        return _rgb_to_hex(rgb)
    return None


def _hex_to_rgb(value: str) -> tuple[int, int, int] | None:
    text = value.strip().lstrip("#")
    if len(text) != 6:
        return None
    try:
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    except ValueError:
        return None


def _offset_hex_color(hex_color: str, offset: int) -> str:
    """Apply a per-channel offset to a hex color string, clamped to [0, 255]."""
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    r = max(0, min(255, r + offset))
    g = max(0, min(255, g + offset))
    b = max(0, min(255, b + offset))
    return f"#{r:02X}{g:02X}{b:02X}"


def _rgb_to_hex(rgb: Sequence[float]) -> str:
    channels = [int(np.clip(round(float(channel)), 0, 255)) for channel in rgb[:3]]
    return "#{:02X}{:02X}{:02X}".format(*channels)


def _normalize_bbox(bbox: Sequence[int]) -> tuple[int, int, int, int]:
    left, top, right, bottom = (int(value) for value in bbox)
    return left, top, right, bottom


def _normalized_char_count(text: str) -> int:
    normalized = "".join(char for char in text if not char.isspace())
    return max(1, len(normalized))


def _default_font_path() -> str:
    for path in DEFAULT_FONT_CANDIDATES:
        if path.exists():
            return str(path)
    raise FileNotFoundError("No default system font found for Task 18 estimation.")
