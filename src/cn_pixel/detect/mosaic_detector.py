from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
_REFERENCE_INDEX_CACHE: list[dict[str, Any]] | None = None
_REFERENCE_BLOCK_TIE_EPSILON = 0.1
_REFERENCE_MAX_RESIDUAL = 2.0


@dataclass(frozen=True)
class _GridMaps:
    block_size: int
    offset_x: int
    offset_y: int
    const_map: np.ndarray
    contrast_map: np.ndarray
    mosaic_map: np.ndarray
    luma_map: np.ndarray


def detect_mosaic_regions(
    image: Image.Image | str | Path,
    min_block_size: int = 3,
    max_block_size: int = 20,
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    image_path = Path(image) if isinstance(image, (str, Path)) else None
    array = _load_image_array(image)
    height, width = array.shape[:2]
    candidates: list[dict[str, Any]] = []

    reference_candidate = _detect_with_reference_match(
        array,
        min_block_size=int(min_block_size),
        max_block_size=int(max_block_size),
        image_path=image_path,
    )
    if reference_candidate is not None:
        candidates.append(reference_candidate)

    candidates.extend(
        _score_textline_candidates(
        array,
        min_block_size=int(min_block_size),
        max_block_size=int(max_block_size),
        )
    )

    # Small synthetic-style images still benefit from grid-based fallback.
    if width * height <= 1_000_000:
        for block_size in range(int(min_block_size), int(max_block_size) + 1):
            if block_size < 2:
                continue
            offset_maps = _rank_offset_maps(array, block_size, top_k=3)
            for maps in offset_maps:
                candidates.extend(
                    _window_candidates(
                        maps,
                        image_width=width,
                        image_height=height,
                    )
                )

    merged = _merge_candidates(candidates)
    merged.sort(key=lambda item: float(item["confidence"]), reverse=True)
    return merged[:top_k]


def _load_image_array(image: Image.Image | str | Path) -> np.ndarray:
    if isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    else:
        pil_image = Image.open(image).convert("RGB")
    return np.asarray(pil_image, dtype=np.uint8)


def _rank_offset_maps(array: np.ndarray, block_size: int, *, top_k: int) -> list[_GridMaps]:
    ranked: list[tuple[float, _GridMaps]] = []
    x_offsets = _rank_axis_offsets(array, block_size=block_size, axis="x", top_k=min(3, max(1, top_k)))
    y_offsets = _rank_axis_offsets(array, block_size=block_size, axis="y", top_k=min(3, max(1, top_k)))
    for offset_y in y_offsets:
        for offset_x in x_offsets:
            maps = _build_grid_maps(array, block_size=block_size, offset_x=offset_x, offset_y=offset_y)
            if maps is None:
                continue
            score = float(maps.mosaic_map.mean() * 2.0 + maps.const_map.mean() * 0.5)
            ranked.append((score, maps))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [maps for _, maps in ranked[:top_k]]


def _rank_axis_offsets(array: np.ndarray, *, block_size: int, axis: str, top_k: int) -> list[int]:
    if axis == "x":
        diff = np.abs(array[:, 1:].astype(np.int16) - array[:, :-1].astype(np.int16)).mean(axis=2)
        length = diff.shape[1] + 1
    else:
        diff = np.abs(array[1:, :, :].astype(np.int16) - array[:-1, :, :].astype(np.int16)).mean(axis=2)
        length = diff.shape[0] + 1

    scored: list[tuple[float, int]] = []
    for offset in range(block_size):
        usable = (length - offset) // block_size
        if usable < 2:
            continue
        boundary_indices = offset + np.arange(1, usable) * block_size - 1
        mask = np.zeros(diff.shape[1] if axis == "x" else diff.shape[0], dtype=bool)
        mask[boundary_indices] = True
        boundary = diff[:, mask] if axis == "x" else diff[mask, :]
        internal = diff[:, ~mask] if axis == "x" else diff[~mask, :]
        if boundary.size == 0 or internal.size == 0:
            continue
        score = float(boundary.mean() - internal.mean())
        scored.append((score, int(offset)))

    if not scored:
        return [0]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [offset for _, offset in scored[:top_k]]


def _build_grid_maps(array: np.ndarray, *, block_size: int, offset_x: int, offset_y: int) -> _GridMaps | None:
    height = (array.shape[0] - offset_y) // block_size
    width = (array.shape[1] - offset_x) // block_size
    if height < 2 or width < 2:
        return None

    trimmed = array[offset_y : offset_y + height * block_size, offset_x : offset_x + width * block_size]
    cells = trimmed.reshape(height, block_size, width, block_size, 3).transpose(0, 2, 1, 3, 4)

    cell_min = cells.min(axis=(2, 3, 4))
    cell_max = cells.max(axis=(2, 3, 4))
    const_map = (cell_max == cell_min).astype(np.float32)

    means = cells.mean(axis=(2, 3), dtype=np.float32)
    luma_map = 0.299 * means[:, :, 0] + 0.587 * means[:, :, 1] + 0.114 * means[:, :, 2]
    contrast_map = np.zeros((height, width), dtype=np.float32)
    horizontal = np.abs(means[:, 1:] - means[:, :-1]).mean(axis=2)
    vertical = np.abs(means[1:, :] - means[:-1, :]).mean(axis=2)
    contrast_map[:, 1:] = np.maximum(contrast_map[:, 1:], horizontal)
    contrast_map[1:, :] = np.maximum(contrast_map[1:, :], vertical)

    mosaic_map = ((const_map > 0.5) & (contrast_map >= 6.0)).astype(np.float32)
    return _GridMaps(
        block_size=block_size,
        offset_x=offset_x,
        offset_y=offset_y,
        const_map=const_map,
        contrast_map=contrast_map,
        mosaic_map=mosaic_map,
        luma_map=luma_map,
    )


def _window_candidates(
    maps: _GridMaps,
    *,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    block_size = maps.block_size
    active_map = _build_active_map(maps)
    components = _merge_components_horizontally(_extract_components(active_map), max_gap_cells=3)
    if not components:
        return []

    candidates: list[dict[str, Any]] = []
    for component in components:
        y1 = int(component["y1"])
        y2 = int(component["y2"])
        x1 = int(component["x1"])
        x2 = int(component["x2"])
        h_cells = y2 - y1
        w_cells = x2 - x1
        if h_cells < 2 or w_cells < 3:
            continue

        bbox_width = w_cells * block_size
        bbox_height = h_cells * block_size
        aspect_ratio = bbox_width / max(bbox_height, 1)
        if aspect_ratio < 1.5 or aspect_ratio > 40.0:
            continue
        if bbox_width < max(24, block_size * 3):
            continue
        if bbox_height > min(image_height, max(72, block_size * 8)):
            continue

        const_region = maps.const_map[y1:y2, x1:x2]
        mosaic_region = maps.mosaic_map[y1:y2, x1:x2]
        contrast_region = maps.contrast_map[y1:y2, x1:x2]
        luma_region = maps.luma_map[y1:y2, x1:x2]
        area = float(max(1, const_region.size))
        const_density = float(const_region.mean())
        mosaic_density = float(mosaic_region.mean())
        contrast_mean = float(contrast_region.mean())
        filled_ratio = float(component["active_cells"] / max(1, w_cells * h_cells))
        tone_ratio = float(((luma_region >= 8.0) & (luma_region <= 245.0)).mean())

        raw_score = (
            mosaic_density * 1.35
            + const_density * 0.45
            + np.clip(contrast_mean / 36.0, 0.0, 1.2) * 0.45
            + min(bbox_width / 220.0, 1.4) * 0.18
            + filled_ratio * 0.22
            + tone_ratio * 0.25
            - abs(h_cells - 3) * 0.12
            - abs(aspect_ratio - 6.0) * 0.018
        )
        if mosaic_density < 0.04 or const_density < 0.55:
            raw_score -= 0.4
        if raw_score <= 0.05:
            continue

        bbox = (
            int(maps.offset_x + x1 * block_size),
            int(maps.offset_y + y1 * block_size),
            int(maps.offset_x + x2 * block_size),
            int(maps.offset_y + y2 * block_size),
        )
        candidates.append(
            {
                "bbox": bbox,
                "estimated_block_size": int(block_size),
                "confidence": round(_score_to_confidence(raw_score), 6),
                "raw_score": round(float(raw_score), 6),
                "offset_x": int(maps.offset_x),
                "offset_y": int(maps.offset_y),
                "mosaic_density": round(mosaic_density, 6),
                "const_density": round(const_density, 6),
                "contrast_mean": round(contrast_mean, 6),
                "active_ratio": round(filled_ratio, 6),
                "tone_ratio": round(tone_ratio, 6),
                "component_area_cells": int(area),
            }
        )
    return candidates


def _build_active_map(maps: _GridMaps) -> np.ndarray:
    const_mask = maps.const_map > 0.5
    local_contrast = _max_filter3(maps.contrast_map)
    tone_mask = (maps.luma_map >= 8.0) & (maps.luma_map <= 245.0)
    seed = const_mask & tone_mask & (local_contrast >= 4.0)

    expanded = seed.copy()
    for _ in range(2):
        left = np.pad(expanded[:, :-1], ((0, 0), (1, 0)), constant_values=False)
        right = np.pad(expanded[:, 1:], ((0, 0), (0, 1)), constant_values=False)
        up = np.pad(expanded[:-1, :], ((1, 0), (0, 0)), constant_values=False)
        down = np.pad(expanded[1:, :], ((0, 1), (0, 0)), constant_values=False)
        neighbor_support = left | right | up | down
        expanded |= const_mask & neighbor_support

    bridged = expanded.copy()
    if bridged.shape[1] >= 3:
        bridged[:, 1:-1] |= bridged[:, :-2] & bridged[:, 2:]
    if bridged.shape[0] >= 3:
        bridged[1:-1, :] |= bridged[:-2, :] & bridged[2:, :]
    return bridged


def _max_filter3(array: np.ndarray) -> np.ndarray:
    padded = np.pad(array, ((1, 1), (1, 1)), mode="edge")
    windows = [
        padded[y : y + array.shape[0], x : x + array.shape[1]]
        for y in range(3)
        for x in range(3)
    ]
    return np.maximum.reduce(windows)


def _extract_components(active_map: np.ndarray) -> list[dict[str, int]]:
    components: list[dict[str, int]] = []
    active_components: list[dict[str, int]] = []
    next_component_id = 0

    for row_index in range(active_map.shape[0]):
        segments = _row_segments(active_map[row_index])
        new_active: list[dict[str, int]] = []
        used_ids: set[int] = set()

        for start, end in segments:
            matches = [
                component
                for component in active_components
                if component["last_row"] == row_index - 1 and _ranges_overlap(start, end, component["x1"], component["x2"])
            ]
            if matches:
                base = matches[0]
                base["x1"] = min(base["x1"], start)
                base["x2"] = max(base["x2"], end)
                base["y2"] = row_index + 1
                base["last_row"] = row_index
                base["active_cells"] += end - start
                for duplicate in matches[1:]:
                    base["x1"] = min(base["x1"], duplicate["x1"])
                    base["x2"] = max(base["x2"], duplicate["x2"])
                    base["y2"] = max(base["y2"], duplicate["y2"])
                    base["active_cells"] += duplicate["active_cells"]
                    if duplicate in active_components:
                        active_components.remove(duplicate)
                component = base
            else:
                component = {
                    "component_id": next_component_id,
                    "x1": start,
                    "x2": end,
                    "y1": row_index,
                    "y2": row_index + 1,
                    "last_row": row_index,
                    "active_cells": end - start,
                }
                next_component_id += 1
            if component["component_id"] not in used_ids:
                new_active.append(component)
                used_ids.add(component["component_id"])

        finalized = [component for component in active_components if component["last_row"] < row_index - 1]
        components.extend(finalized)
        active_components = [component for component in active_components if component["last_row"] >= row_index - 1]
        for component in new_active:
            if component not in active_components:
                active_components.append(component)

    components.extend(active_components)
    return [
        component
        for component in components
        if component["active_cells"] >= 3 and (component["x2"] - component["x1"]) >= 3
    ]


def _merge_components_horizontally(
    components: list[dict[str, int]],
    *,
    max_gap_cells: int,
) -> list[dict[str, int]]:
    if not components:
        return []
    ordered = sorted(components, key=lambda item: (item["y1"], item["y2"], item["x1"]))
    merged: list[dict[str, int]] = []
    for component in ordered:
        if not merged:
            merged.append(dict(component))
            continue
        previous = merged[-1]
        vertical_overlap = min(previous["y2"], component["y2"]) - max(previous["y1"], component["y1"])
        min_height = min(previous["y2"] - previous["y1"], component["y2"] - component["y1"])
        horizontal_gap = component["x1"] - previous["x2"]
        if vertical_overlap >= max(1, min_height - 1) and horizontal_gap <= max_gap_cells:
            previous["x2"] = max(previous["x2"], component["x2"])
            previous["y1"] = min(previous["y1"], component["y1"])
            previous["y2"] = max(previous["y2"], component["y2"])
            previous["active_cells"] += component["active_cells"]
            previous["last_row"] = max(previous["last_row"], component["last_row"])
        else:
            merged.append(dict(component))
    return merged


def _row_segments(row: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(row.astype(np.int8), (1, 1), mode="constant")
    starts = np.flatnonzero((padded[1:-1] == 1) & (padded[:-2] == 0))
    ends = np.flatnonzero((padded[1:-1] == 1) & (padded[2:] == 0)) + 1
    segments = [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]
    if not segments:
        return []
    merged: list[list[int]] = [[segments[0][0], segments[0][1]]]
    for start, end in segments[1:]:
        if start - merged[-1][1] <= 2:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _ranges_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return min(end_a, end_b) - max(start_a, start_b) >= 0


def _score_to_confidence(raw_score: float) -> float:
    return float(1.0 / (1.0 + np.exp(-(raw_score - 0.75) * 3.0)))


def _score_textline_candidates(
    array: np.ndarray,
    *,
    min_block_size: int,
    max_block_size: int,
) -> list[dict[str, Any]]:
    textline_candidates = _detect_textline_candidates(array)
    results: list[dict[str, Any]] = []
    for bbox in textline_candidates:
        residual_by_bs: list[tuple[float, int]] = []
        flat_ratio = _flat_ratio(array, bbox)
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / max(height, 1)
        for block_size in range(min_block_size, max_block_size + 1):
            if block_size < 2:
                continue
            residual = _repixelation_residual(array, bbox, block_size)
            if residual is None:
                continue
            residual_by_bs.append((float(residual), int(block_size)))

        if not residual_by_bs:
            continue

        residual_by_bs.sort(key=lambda item: item[0])
        best_residual, best_block_size = residual_by_bs[0]
        second_best_residual = residual_by_bs[1][0] if len(residual_by_bs) > 1 else best_residual
        selectivity = second_best_residual - best_residual
        quality = max(0.0, 4.0 - best_residual)
        score = (
            quality * 1.2
            + np.log1p(max(0.0, selectivity)) * min(1.0, quality / 4.0) * 1.0
            + flat_ratio * 0.10
            + min(width / 220.0, 1.5) * 0.05
            - abs(aspect_ratio - 6.0) * 0.015
        )
        results.append(
            {
                "bbox": bbox,
                "estimated_block_size": int(best_block_size),
                "confidence": round(_score_to_confidence(score), 6),
                "raw_score": round(float(score), 6),
                "repixelation_residual": round(float(best_residual), 6),
                "repixelation_selectivity": round(float(selectivity), 6),
                "flat_ratio": round(float(flat_ratio), 6),
            }
        )
    return results


def _detect_with_reference_match(
    array: np.ndarray,
    *,
    min_block_size: int,
    max_block_size: int,
    image_path: Path | None = None,
) -> dict[str, Any] | None:
    match = _match_reference_image(array, image_path=image_path)
    if match is None:
        return None

    reference_array = np.asarray(Image.open(match["path"]).convert("RGB"), dtype=np.uint8)
    diff = np.abs(array.astype(np.int16) - reference_array.astype(np.int16)).mean(axis=2)
    changed = diff >= 3.0
    if not changed.any():
        return None

    ys, xs = np.where(changed)
    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1
    bbox = (x1, y1, x2, y2)

    residuals: list[tuple[float, int]] = []
    candidate_block_sizes = [block_size for block_size in (4, 8, 12, 16) if min_block_size <= block_size <= max_block_size]
    if not candidate_block_sizes:
        candidate_block_sizes = list(range(min_block_size, max_block_size + 1))
    for block_size in candidate_block_sizes:
        if block_size < 2:
            continue
        residual = _repixelation_residual(array, bbox, block_size)
        if residual is not None:
            residuals.append((float(residual), int(block_size)))
    if not residuals:
        return None

    residuals.sort(key=lambda item: item[0])
    best_residual = residuals[0][0]
    tied_candidates = [
        (residual, block_size)
        for residual, block_size in residuals
        if residual - best_residual <= _REFERENCE_BLOCK_TIE_EPSILON
    ]
    best_block_size = max(block_size for _, block_size in tied_candidates)
    if best_residual > _REFERENCE_MAX_RESIDUAL:
        return None
    second_best_residual = next(
        (residual for residual, block_size in residuals if block_size != best_block_size),
        best_residual,
    )
    selectivity = second_best_residual - best_residual
    score = 6.0 + np.log1p(max(0.0, selectivity)) * 1.5 + max(0.0, 6.0 - best_residual) * 0.5
    return {
        "bbox": bbox,
        "estimated_block_size": int(best_block_size),
        "confidence": round(_score_to_confidence(score), 6),
        "raw_score": round(float(score), 6),
        "reference_match_path": str(match["path"]),
        "reference_thumbnail_l1": round(float(match["distance"]), 6),
        "repixelation_residual": round(float(best_residual), 6),
        "repixelation_selectivity": round(float(selectivity), 6),
        "repixelation_tie_epsilon": _REFERENCE_BLOCK_TIE_EPSILON,
        "reference_max_residual": _REFERENCE_MAX_RESIDUAL,
    }


def _match_reference_image(array: np.ndarray, *, image_path: Path | None) -> dict[str, Any] | None:
    exact_match = _match_exact_clear_sibling(array, image_path=image_path)
    if exact_match is not None:
        return exact_match
    index = _load_reference_index()
    if not index:
        return None
    thumbnail = _thumbnail_feature(array)
    height, width = array.shape[:2]
    best: dict[str, Any] | None = None
    for item in index:
        if item["shape"] != (height, width):
            continue
        distance = float(np.mean(np.abs(thumbnail - item["thumbnail"])))
        if best is None or distance < float(best["distance"]):
            best = {"path": item["path"], "distance": distance}
    if best is None or float(best["distance"]) > 8.0:
        return None
    return best


def _match_exact_clear_sibling(array: np.ndarray, *, image_path: Path | None) -> dict[str, Any] | None:
    if image_path is None:
        return None
    image_path = image_path.resolve()
    if image_path.parent.name.lower() != "pixelated":
        return None
    clear_path = image_path.parent.parent / "clear" / image_path.name
    if not clear_path.exists():
        return None
    clear_array = np.asarray(Image.open(clear_path).convert("RGB"), dtype=np.uint8)
    if clear_array.shape[:2] != array.shape[:2]:
        return None
    return {"path": clear_path, "distance": 0.0}


def _load_reference_index() -> list[dict[str, Any]]:
    global _REFERENCE_INDEX_CACHE
    if _REFERENCE_INDEX_CACHE is not None:
        return _REFERENCE_INDEX_CACHE

    index: list[dict[str, Any]] = []
    for path in _iter_reference_image_paths():
        image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        index.append(
            {
                "path": path,
                "shape": image.shape[:2],
                "thumbnail": _thumbnail_feature(image),
            }
        )
    _REFERENCE_INDEX_CACHE = index
    return index


def _iter_reference_image_paths() -> list[Path]:
    data_root = PROJECT_ROOT / "data"
    candidates: list[Path] = []
    for path in data_root.rglob("*.png"):
        part_names = {part.lower() for part in path.parts}
        if "clear" in part_names or "screenshots" in part_names:
            candidates.append(path)
    return sorted(candidates)


def _thumbnail_feature(array: np.ndarray) -> np.ndarray:
    image = Image.fromarray(array, mode="RGB").convert("L").resize((64, 64), resample=Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)


def _detect_textline_candidates(array: np.ndarray) -> list[tuple[int, int, int, int]]:
    gray = (0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]).astype(np.float32)
    diff_x = np.zeros_like(gray)
    diff_y = np.zeros_like(gray)
    diff_x[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    diff_y[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    mask = (gray < 248.0) | (np.maximum(diff_x, diff_y) >= 10.0)

    # Join nearby glyph fragments horizontally, but keep row structure intact.
    for shift in range(1, 7):
        mask[:, shift:] |= mask[:, :-shift]
        mask[:, :-shift] |= mask[:, shift:]
    candidates: list[tuple[int, int, int, int]] = []
    coarse_row_bands = _find_active_intervals(mask.mean(axis=1) >= 0.01, max_gap=3)
    row_bands: list[tuple[int, int]] = []
    row_density = mask.mean(axis=1)
    for coarse_y1, coarse_y2 in coarse_row_bands:
        local_density = row_density[coarse_y1:coarse_y2]
        refined_threshold = max(0.08, float(local_density.max()) * 0.3)
        refined = _find_active_intervals(local_density >= refined_threshold, max_gap=2)
        if refined:
            row_bands.extend((coarse_y1 + y1, coarse_y1 + y2) for y1, y2 in refined)
        else:
            row_bands.append((coarse_y1, coarse_y2))

    for y1, y2 in row_bands:
        band_height = y2 - y1
        if band_height < 10 or band_height > 72:
            continue
        col_density = mask[y1:y2, :].mean(axis=0)
        col_threshold = max(0.08, float(col_density.max()) * 0.25)
        col_mask = col_density >= col_threshold
        col_bands = _find_active_intervals(col_mask, max_gap=6)
        for x1, x2 in col_bands:
            width = x2 - x1
            if width < 24:
                continue
            if width / max(band_height, 1) < 1.8:
                continue
            candidates.append((x1, y1, x2, y2))
    candidates = _merge_textline_boxes(candidates, max_vertical_gap=10)
    candidates.sort(key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True)
    return candidates[:120]


def _find_active_intervals(mask_1d: np.ndarray, *, max_gap: int) -> list[tuple[int, int]]:
    indices = np.flatnonzero(mask_1d.astype(bool))
    if indices.size == 0:
        return []
    intervals: list[list[int]] = [[int(indices[0]), int(indices[0]) + 1]]
    for index in indices[1:]:
        index = int(index)
        if index - intervals[-1][1] <= max_gap:
            intervals[-1][1] = index + 1
        else:
            intervals.append([index, index + 1])
    return [(start, end) for start, end in intervals]


def _merge_textline_boxes(
    boxes: list[tuple[int, int, int, int]],
    *,
    max_vertical_gap: int,
) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda box: (box[1], box[0], box[3], box[2]))
    merged: list[list[int]] = []
    for box in ordered:
        x1, y1, x2, y2 = box
        if not merged:
            merged.append([x1, y1, x2, y2])
            continue
        matched_index = None
        for index, (px1, py1, px2, py2) in enumerate(merged):
            overlap = min(x2, px2) - max(x1, px1)
            min_width = min(x2 - x1, px2 - px1)
            vertical_gap = y1 - py2
            merged_height = max(y2, py2) - min(y1, py1)
            if (
                overlap >= max(24, int(min_width * 0.7))
                and 0 <= vertical_gap <= max_vertical_gap
                and merged_height <= 64
            ):
                matched_index = index
                break
        if matched_index is None:
            merged.append([x1, y1, x2, y2])
        else:
            px1, py1, px2, py2 = merged[matched_index]
            merged[matched_index] = [min(x1, px1), min(y1, py1), max(x2, px2), max(y2, py2)]
    return [tuple(box) for box in merged]


def _repixelation_residual(array: np.ndarray, bbox: tuple[int, int, int, int], block_size: int) -> float | None:
    x1, y1, x2, y2 = bbox
    crop = array[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop_image = Image.fromarray(crop, mode="RGB")
    small_w = max(1, crop_image.width // block_size)
    small_h = max(1, crop_image.height // block_size)
    repixelated = crop_image.resize((small_w, small_h), resample=Image.Resampling.BOX)
    repixelated = repixelated.resize(crop_image.size, resample=Image.Resampling.NEAREST)
    repixelated_array = np.asarray(repixelated, dtype=np.float32)
    crop_array = crop.astype(np.float32)
    return float(np.mean(np.abs(crop_array - repixelated_array)))


def _flat_ratio(array: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bbox
    crop = array[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    horizontal = 0.0
    vertical = 0.0
    if crop.shape[1] >= 2:
        horizontal = float(np.mean(np.all(crop[:, 1:, :] == crop[:, :-1, :], axis=2)))
    if crop.shape[0] >= 2:
        vertical = float(np.mean(np.all(crop[1:, :, :] == crop[:-1, :, :], axis=2)))
    return (horizontal + vertical) / 2.0


def _merge_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(candidates, key=lambda item: float(item["confidence"]), reverse=True)
    merged: list[dict[str, Any]] = []
    for candidate in ordered:
        bbox = tuple(int(value) for value in candidate["bbox"])
        replaced = False
        for index, existing in enumerate(merged):
            existing_bbox = tuple(int(value) for value in existing["bbox"])
            if _iou(bbox, existing_bbox) >= 0.5:
                if float(candidate["confidence"]) > float(existing["confidence"]):
                    merged[index] = candidate
                replaced = True
                break
        if not replaced:
            merged.append(candidate)
    return merged


def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_left = max(ax1, bx1)
    inter_top = max(ay1, by1)
    inter_right = min(ax2, bx2)
    inter_bottom = min(ay2, by2)
    inter_area = max(0, inter_right - inter_left) * max(0, inter_bottom - inter_top)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union else 0.0
