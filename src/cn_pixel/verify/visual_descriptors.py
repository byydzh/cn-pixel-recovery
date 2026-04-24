from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def extract_position_descriptor(
    pixelated_img: Image.Image | str | Path,
    span_bbox: tuple[int, int, int, int] | list[int],
    char_index: int,
    char_count: int,
    block_size: int,
) -> dict[str, Any]:
    if char_count < 1:
        raise ValueError("char_count must be >= 1")
    if not 0 <= char_index < char_count:
        raise ValueError("char_index out of range")

    span_grid = extract_span_block_grid(pixelated_img, span_bbox, block_size)
    char_grid = split_span_grid(span_grid, char_count)[char_index]
    return _describe_grid(char_grid, index=char_index + 1)


def extract_span_descriptor(
    pixelated_img: Image.Image | str | Path,
    span_bbox: tuple[int, int, int, int] | list[int],
    char_count: int,
    block_size: int,
) -> dict[str, Any]:
    if char_count < 1:
        raise ValueError("char_count must be >= 1")

    span_grid = extract_span_block_grid(pixelated_img, span_bbox, block_size)
    char_grids = split_span_grid(span_grid, char_count)
    positions = [_describe_grid(grid, index=index + 1) for index, grid in enumerate(char_grids)]
    density_pattern = "-".join(str(item["density"]) for item in positions)
    structure_pattern = "-".join(str(item["structure"]) for item in positions)
    darkness_pattern = "-".join(str(item["darkness"]) for item in positions)
    mean_darkness = [float(np.mean(grid)) for grid in char_grids]
    contrasts = [
        round(abs(mean_darkness[index] - mean_darkness[index + 1]), 3)
        for index in range(len(mean_darkness) - 1)
    ]
    return {
        "char_count": char_count,
        "positions": positions,
        "density_pattern": density_pattern,
        "structure_pattern": structure_pattern,
        "darkness_pattern": darkness_pattern,
        "contrast_pattern": contrasts,
        "description_lines": format_descriptor_lines(positions, density_pattern, structure_pattern, darkness_pattern),
    }


def format_descriptor_lines(
    positions: list[dict[str, Any]],
    density_pattern: str,
    structure_pattern: str,
    darkness_pattern: str,
) -> list[str]:
    lines = []
    for position in positions:
        lines.append(
            f"第{position['index']}字：笔画密度{position['density_cn']}，"
            f"结构{position['structure_cn']}，明暗{position['darkness_cn']}，"
            f"对称度{position['symmetry']:.2f}"
        )
    lines.append(f"整体密度模式：{density_pattern}")
    lines.append(f"整体结构模式：{structure_pattern}")
    lines.append(f"整体明暗模式：{darkness_pattern}")
    return lines


def score_descriptor_match(
    query_descriptor: dict[str, Any],
    candidate_descriptor: dict[str, Any],
) -> float:
    query_positions = list(query_descriptor.get("positions", []))
    candidate_positions = list(candidate_descriptor.get("positions", []))
    if len(query_positions) != len(candidate_positions) or not query_positions:
        return 0.0

    position_scores = [
        _score_position_match(query, candidate)
        for query, candidate in zip(query_positions, candidate_positions, strict=False)
    ]
    pattern_score = 0.0
    for key in ("density_pattern", "structure_pattern", "darkness_pattern"):
        if query_descriptor.get(key) == candidate_descriptor.get(key):
            pattern_score += 1.0
    contrast_query = list(query_descriptor.get("contrast_pattern", []))
    contrast_candidate = list(candidate_descriptor.get("contrast_pattern", []))
    contrast_score = _score_numeric_sequence(contrast_query, contrast_candidate)

    return (
        0.70 * float(np.mean(position_scores))
        + 0.20 * (pattern_score / 3.0)
        + 0.10 * contrast_score
    )


def score_position_descriptor_match(
    query_descriptor: dict[str, Any],
    candidate_descriptor: dict[str, Any],
) -> float:
    return _score_position_match(query_descriptor, candidate_descriptor)


def extract_span_block_grid(
    pixelated_img: Image.Image | str | Path,
    span_bbox: tuple[int, int, int, int] | list[int],
    block_size: int,
) -> np.ndarray:
    image = _load_image(pixelated_img)
    left, top, right, bottom = [int(value) for value in span_bbox]
    crop = image.crop((left, top, right, bottom)).convert("L")
    if crop.width <= 0 or crop.height <= 0:
        raise ValueError("span_bbox is empty")

    grid_w = max(1, crop.width // block_size)
    grid_h = max(1, crop.height // block_size)
    pooled = crop.resize((grid_w, grid_h), resample=Image.Resampling.BOX)
    grid = np.asarray(pooled, dtype=np.float32) / 255.0
    darkness = 1.0 - grid
    return darkness


def split_span_grid(span_grid: np.ndarray, char_count: int) -> list[np.ndarray]:
    height, width = span_grid.shape
    boundaries = np.linspace(0, width, char_count + 1)
    grids: list[np.ndarray] = []
    for index in range(char_count):
        left = int(math.floor(boundaries[index]))
        right = int(math.floor(boundaries[index + 1]))
        if right <= left:
            right = min(width, left + 1)
        if right <= left:
            left = max(0, width - 1)
            right = width
        grids.append(span_grid[:, left:right])
    return grids


def _describe_grid(grid: np.ndarray, index: int) -> dict[str, Any]:
    mean_darkness = float(np.mean(grid))
    darkness_label = _bucket_darkness(mean_darkness)
    density_label = _bucket_density(grid)
    symmetry = _compute_symmetry(grid)
    structure_label = _infer_structure(grid, mean_darkness, symmetry)
    edge_pattern = _compute_edge_pattern(grid)
    return {
        "index": index,
        "density": density_label,
        "density_cn": _density_to_cn(density_label),
        "structure": structure_label,
        "structure_cn": _structure_to_cn(structure_label),
        "darkness": darkness_label,
        "darkness_cn": _darkness_to_cn(darkness_label),
        "symmetry": round(symmetry, 3),
        "edge_pattern": edge_pattern,
        "mean_darkness": round(mean_darkness, 3),
        "description": (
            f"笔画密度{_density_to_cn(density_label)}，结构{_structure_to_cn(structure_label)}，"
            f"明暗{_darkness_to_cn(darkness_label)}"
        ),
    }


def _bucket_density(grid: np.ndarray) -> str:
    dark_ratio = float(np.mean(grid >= 0.45))
    if dark_ratio >= 0.42:
        return "high"
    if dark_ratio >= 0.20:
        return "medium"
    return "low"


def _bucket_darkness(mean_darkness: float) -> str:
    if mean_darkness >= 0.58:
        return "dark"
    if mean_darkness >= 0.28:
        return "mixed"
    return "light"


def _compute_symmetry(grid: np.ndarray) -> float:
    flipped = np.fliplr(grid)
    diff = float(np.mean(np.abs(grid - flipped)))
    return max(0.0, min(1.0, 1.0 - diff))


def _infer_structure(grid: np.ndarray, mean_darkness: float, symmetry: float) -> str:
    rows, cols = grid.shape
    center = grid[max(0, rows // 4) : max(1, rows - rows // 4), max(0, cols // 4) : max(1, cols - cols // 4)]
    center_mean = float(np.mean(center)) if center.size else mean_darkness
    top_mean = float(np.mean(grid[: max(1, rows // 2), :]))
    bottom_mean = float(np.mean(grid[min(rows - 1, rows // 2) :, :]))
    left_mean = float(np.mean(grid[:, : max(1, cols // 2)]))
    right_mean = float(np.mean(grid[:, min(cols - 1, cols // 2) :]))
    border_values = np.concatenate([grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1]])
    border_mean = float(np.mean(border_values))
    vertical_diff = abs(left_mean - right_mean)
    horizontal_diff = abs(top_mean - bottom_mean)
    std_value = float(np.std(grid))

    if border_mean > center_mean + 0.12 and symmetry >= 0.72:
        return "enclosed"
    if vertical_diff >= horizontal_diff + 0.08:
        return "left-right"
    if horizontal_diff >= vertical_diff + 0.08:
        return "top-bottom"
    if mean_darkness < 0.42 and std_value < 0.18:
        return "simple"
    return "mixed"


def _compute_edge_pattern(grid: np.ndarray) -> dict[str, float]:
    return {
        "top": round(float(np.mean(grid[0, :])), 3),
        "bottom": round(float(np.mean(grid[-1, :])), 3),
        "left": round(float(np.mean(grid[:, 0])), 3),
        "right": round(float(np.mean(grid[:, -1])), 3),
    }


def _score_position_match(query: dict[str, Any], candidate: dict[str, Any]) -> float:
    density_score = _score_ordered_label(query.get("density", ""), candidate.get("density", ""), ("low", "medium", "high"))
    darkness_score = _score_ordered_label(query.get("darkness", ""), candidate.get("darkness", ""), ("light", "mixed", "dark"))
    structure_score = 1.0 if query.get("structure") == candidate.get("structure") else 0.0
    symmetry_score = max(0.0, 1.0 - abs(float(query.get("symmetry", 0.0)) - float(candidate.get("symmetry", 0.0))))
    edge_score = _score_edge_pattern(
        query.get("edge_pattern", {}),
        candidate.get("edge_pattern", {}),
    )
    return (
        0.25 * density_score
        + 0.20 * darkness_score
        + 0.25 * structure_score
        + 0.15 * symmetry_score
        + 0.15 * edge_score
    )


def _score_ordered_label(left: str, right: str, ordering: tuple[str, ...]) -> float:
    if left == right:
        return 1.0
    try:
        distance = abs(ordering.index(left) - ordering.index(right))
    except ValueError:
        return 0.0
    if distance == 1:
        return 0.5
    return 0.0


def _score_edge_pattern(left: dict[str, Any], right: dict[str, Any]) -> float:
    if not left or not right:
        return 0.0
    keys = ("top", "bottom", "left", "right")
    diffs = [
        abs(float(left.get(key, 0.0)) - float(right.get(key, 0.0)))
        for key in keys
    ]
    return max(0.0, 1.0 - float(np.mean(diffs)))


def _score_numeric_sequence(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    diffs = [abs(float(a) - float(b)) for a, b in zip(left, right, strict=False)]
    return max(0.0, 1.0 - float(np.mean(diffs)))


def _density_to_cn(label: str) -> str:
    return {"high": "高", "medium": "中", "low": "低"}[label]


def _structure_to_cn(label: str) -> str:
    mapping = {
        "enclosed": "封闭方正",
        "left-right": "左右结构",
        "top-bottom": "上下结构",
        "simple": "简单笔画",
        "mixed": "混合结构",
    }
    return mapping[label]


def _darkness_to_cn(label: str) -> str:
    return {"dark": "偏暗", "mixed": "中等", "light": "偏亮"}[label]


def _load_image(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as handle:
        return handle.convert("RGB")
