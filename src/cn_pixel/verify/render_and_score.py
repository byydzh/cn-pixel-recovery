from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..data.render import RenderConfig, estimate_span_bbox, pixelate_region, render_single_line

DEFAULT_BG_COLOR = "#FFFFFF"
DEFAULT_FG_COLOR = "#111111"


def rerender_candidate(
    text: str,
    font_path: str,
    font_size: int,
    img_width: int,
    img_height: int,
    fg_color: str,
    bg_color: str,
) -> Image.Image:
    config = RenderConfig(
        font_path=font_path,
        font_size=font_size,
        line_width=img_width,
        text_color=fg_color,
        bg_color=bg_color,
    )
    rendered = render_single_line(text, config).image
    canvas = Image.new("RGB", (img_width, img_height), bg_color)
    crop_box = (0, 0, min(rendered.width, img_width), min(rendered.height, img_height))
    canvas.paste(rendered.crop(crop_box), (0, 0))
    return canvas


def pixelate(
    img: Image.Image,
    block_size: int,
    bbox: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    target_bbox = bbox or (0, 0, img.width, img.height)
    return pixelate_region(img, target_bbox, block_size=block_size)


def score_mse(original_pixelated: Image.Image, candidate_pixelated: Image.Image) -> float:
    _ensure_same_size(original_pixelated, candidate_pixelated)
    original = _image_to_array(original_pixelated)
    candidate = _image_to_array(candidate_pixelated)
    return float(np.mean((original - candidate) ** 2))


def score_ssim(original_pixelated: Image.Image, candidate_pixelated: Image.Image) -> float:
    _ensure_same_size(original_pixelated, candidate_pixelated)
    original = _image_to_grayscale_array(original_pixelated)
    candidate = _image_to_grayscale_array(candidate_pixelated)

    mu_x = original.mean()
    mu_y = candidate.mean()
    sigma_x = float(np.mean((original - mu_x) ** 2))
    sigma_y = float(np.mean((candidate - mu_y) ** 2))
    sigma_xy = float(np.mean((original - mu_x) * (candidate - mu_y)))

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    if denominator == 0.0:
        return 1.0 if np.array_equal(original, candidate) else 0.0
    return float(numerator / denominator)


def score_zero_mean_mse(original_pixelated: Image.Image, candidate_pixelated: Image.Image) -> float:
    _ensure_same_size(original_pixelated, candidate_pixelated)
    original = _image_to_array(original_pixelated)
    candidate = _image_to_array(candidate_pixelated)
    centered_original = original - original.mean(axis=(0, 1), keepdims=True)
    centered_candidate = candidate - candidate.mean(axis=(0, 1), keepdims=True)
    return float(np.mean((centered_original - centered_candidate) ** 2))


def score_cosine_distance(original_pixelated: Image.Image, candidate_pixelated: Image.Image) -> float:
    _ensure_same_size(original_pixelated, candidate_pixelated)
    original = _image_to_array(original_pixelated)
    candidate = _image_to_array(candidate_pixelated)
    centered_original = original - original.mean(axis=(0, 1), keepdims=True)
    centered_candidate = candidate - candidate.mean(axis=(0, 1), keepdims=True)
    original_vector = centered_original.ravel()
    candidate_vector = centered_candidate.ravel()
    denominator = np.linalg.norm(original_vector) * np.linalg.norm(candidate_vector)
    if denominator <= 1e-6:
        return 1.0
    cosine_similarity = np.dot(original_vector, candidate_vector) / denominator
    return float(1.0 - cosine_similarity)


def score_candidate(
    text: str,
    original_pixelated_img: Image.Image | str | Path,
    render_params: Mapping[str, Any],
) -> dict[str, float | None]:
    original = _load_image(original_pixelated_img)
    img_width = int(render_params.get("img_width", original.width))
    img_height = int(render_params.get("img_height", original.height))
    fg_color = str(render_params.get("fg_color", render_params.get("text_color", DEFAULT_FG_COLOR)))
    bg_color = str(render_params.get("bg_color", DEFAULT_BG_COLOR))
    full_text = _resolve_render_text(text, render_params)

    rerendered = rerender_candidate(
        text=full_text,
        font_path=str(render_params["font_path"]),
        font_size=int(render_params["font_size"]),
        img_width=img_width,
        img_height=img_height,
        fg_color=fg_color,
        bg_color=bg_color,
    )
    span_bbox = _resolve_span_bbox(full_text, render_params, img_width)
    candidate_pixelated = pixelate(rerendered, int(render_params["block_size"]), bbox=span_bbox)
    return {
        "mse": score_mse(original, candidate_pixelated),
        "ssim": score_ssim(original, candidate_pixelated),
        "zero_mean_mse": score_zero_mean_mse(original, candidate_pixelated),
        "cosine_distance": score_cosine_distance(original, candidate_pixelated),
    }


def score_candidate_crop(
    original_pixelated_img: Image.Image | str | Path,
    candidate_pixelated_img: Image.Image,
    bbox: tuple[int, int, int, int],
) -> dict[str, float | None]:
    original = _load_image(original_pixelated_img)
    crop_box = _sanitize_bbox(bbox, original.width, original.height)
    original_crop = original.crop(crop_box)
    candidate_crop = candidate_pixelated_img.crop(crop_box)
    return {
        "mse": score_mse(original_crop, candidate_crop),
        "ssim": score_ssim(original_crop, candidate_crop),
        "zero_mean_mse": score_zero_mean_mse(original_crop, candidate_crop),
        "cosine_distance": score_cosine_distance(original_crop, candidate_crop),
    }


def score_candidate_prefix(
    prefix_text: str,
    original_pixelated_img: Image.Image | str | Path,
    render_params: Mapping[str, Any],
) -> dict[str, float | tuple[int, int, int, int] | None]:
    original = _load_image(original_pixelated_img)
    if not prefix_text:
        return {"mse": 0.0, "ssim": 1.0, "zero_mean_mse": 0.0, "cosine_distance": 0.0, "bbox": None}

    img_width = int(render_params.get("img_width", original.width))
    img_height = int(render_params.get("img_height", original.height))
    fg_color = str(render_params.get("fg_color", render_params.get("text_color", DEFAULT_FG_COLOR)))
    bg_color = str(render_params.get("bg_color", DEFAULT_BG_COLOR))
    partial_text = _resolve_prefix_render_text(prefix_text, render_params)

    rerendered = rerender_candidate(
        text=partial_text,
        font_path=str(render_params["font_path"]),
        font_size=int(render_params["font_size"]),
        img_width=img_width,
        img_height=img_height,
        fg_color=fg_color,
        bg_color=bg_color,
    )
    prefix_bbox = _resolve_prefix_bbox(prefix_text, partial_text, render_params, img_width)
    candidate_pixelated = pixelate(rerendered, int(render_params["block_size"]), bbox=prefix_bbox)
    crop_scores = score_candidate_crop(original, candidate_pixelated, prefix_bbox)
    crop_scores["bbox"] = prefix_bbox
    return crop_scores


def _load_image(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as handle:
        return handle.convert("RGB")


def _ensure_same_size(original: Image.Image, candidate: Image.Image) -> None:
    if original.size != candidate.size:
        raise ValueError(f"Image sizes must match, got {original.size} vs {candidate.size}")


def _image_to_array(image: Image.Image) -> np.ndarray:
    rgb = image.convert("RGB")
    return np.asarray(rgb, dtype=np.float32)


def _image_to_grayscale_array(image: Image.Image) -> np.ndarray:
    rgb = _image_to_array(image)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _resolve_render_text(text: str, render_params: Mapping[str, Any]) -> str:
    template_text = render_params.get("template_text")
    mask_start = render_params.get("mask_start")
    mask_end = render_params.get("mask_end")
    candidate_is_span = bool(render_params.get("candidate_is_span", template_text is not None))

    if candidate_is_span and template_text is not None and mask_start is not None and mask_end is not None:
        start = int(mask_start)
        end = int(mask_end)
        return f"{template_text[:start]}{text}{template_text[end:]}"
    return text


def _resolve_prefix_render_text(prefix_text: str, render_params: Mapping[str, Any]) -> str:
    template_text = render_params.get("template_text")
    mask_start = render_params.get("mask_start")
    candidate_is_span = bool(render_params.get("candidate_is_span", template_text is not None))
    if candidate_is_span and template_text is not None and mask_start is not None:
        start = int(mask_start)
        return f"{template_text[:start]}{prefix_text}"
    return prefix_text


def _resolve_span_bbox(
    full_text: str,
    render_params: Mapping[str, Any],
    img_width: int,
) -> tuple[int, int, int, int] | None:
    mask_start = render_params.get("mask_start")
    mask_end = render_params.get("mask_end")
    if mask_start is not None and mask_end is not None:
        config = RenderConfig(
            font_path=str(render_params["font_path"]),
            font_size=int(render_params["font_size"]),
            line_width=img_width,
            text_color=str(render_params.get("fg_color", render_params.get("text_color", DEFAULT_FG_COLOR))),
            bg_color=str(render_params.get("bg_color", DEFAULT_BG_COLOR)),
        )
        return estimate_span_bbox(full_text, int(mask_start), int(mask_end), config)

    span_bbox = render_params.get("span_bbox")
    if span_bbox is None:
        return None
    left, top, right, bottom = span_bbox
    return int(left), int(top), int(right), int(bottom)


def _resolve_prefix_bbox(
    prefix_text: str,
    partial_text: str,
    render_params: Mapping[str, Any],
    img_width: int,
) -> tuple[int, int, int, int]:
    mask_start = render_params.get("mask_start")
    if mask_start is None:
        span_bbox = render_params.get("span_bbox")
        if span_bbox is None:
            raise ValueError("render_params must include mask_start or span_bbox for prefix scoring")
        left, top, right, bottom = span_bbox
        return int(left), int(top), int(right), int(bottom)

    config = RenderConfig(
        font_path=str(render_params["font_path"]),
        font_size=int(render_params["font_size"]),
        line_width=img_width,
        text_color=str(render_params.get("fg_color", render_params.get("text_color", DEFAULT_FG_COLOR))),
        bg_color=str(render_params.get("bg_color", DEFAULT_BG_COLOR)),
        line_spacing=int(render_params.get("line_spacing", 8)),
    )
    start = int(mask_start)
    end = start + len(prefix_text)
    return estimate_span_bbox(partial_text, start, end, config)


def _sanitize_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    left = max(0, min(int(left), width))
    top = max(0, min(int(top), height))
    right = max(left + 1, min(int(right), width))
    bottom = max(top + 1, min(int(bottom), height))
    return left, top, right, bottom
