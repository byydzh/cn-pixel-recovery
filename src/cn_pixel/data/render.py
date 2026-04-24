from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


@dataclass(frozen=True)
class RenderConfig:
    font_path: str
    font_size: int = 28
    padding_x: int = 16
    padding_y: int = 12
    bg_color: str = "#FFFFFF"
    text_color: str = "#111111"
    line_width: int = 720
    line_spacing: int = 8


@dataclass(frozen=True)
class RenderedSample:
    image: Image.Image
    text_bbox: tuple[int, int, int, int]
    char_bboxes: tuple[tuple[int, int, int, int] | None, ...] = ()


def _load_font(font_path: str, font_size: int) -> ImageFont.FreeTypeFont:
    font_file = Path(font_path)
    if not font_file.exists():
        raise FileNotFoundError(f"Font file not found: {font_file}")
    return ImageFont.truetype(str(font_file), font_size)


def render_single_line(text: str, config: RenderConfig) -> RenderedSample:
    layout = _layout_text(text, config)
    image = Image.new("RGB", (layout.width, layout.height), config.bg_color)
    draw = ImageDraw.Draw(image)
    for item in layout.glyphs:
        draw.text((item.x, item.y), item.char, fill=config.text_color, font=layout.font)
    return RenderedSample(image=image, text_bbox=layout.text_bbox, char_bboxes=layout.char_bboxes)


def estimate_span_bbox(
    text: str,
    span_start: int,
    span_end: int,
    config: RenderConfig,
) -> tuple[int, int, int, int]:
    if span_start < 0 or span_end < span_start or span_end > len(text):
        raise ValueError(f"Invalid span range: start={span_start}, end={span_end}, len={len(text)}")

    layout = _layout_text(text, config)
    target_boxes = [box for box in layout.char_bboxes[span_start:span_end] if box is not None]
    if not target_boxes:
        return layout.text_bbox

    left = min(box[0] for box in target_boxes)
    top = min(box[1] for box in target_boxes)
    right = max(box[2] for box in target_boxes)
    bottom = max(box[3] for box in target_boxes)
    return left, top, right, bottom


def pixelate_region(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    block_size: int,
) -> Image.Image:
    left, top, right, bottom = bbox
    left = max(0, left)
    top = max(0, top)
    right = min(image.width, right)
    bottom = min(image.height, bottom)
    if right <= left or bottom <= top:
        return image.copy()
    result = image.copy()
    region = result.crop((left, top, right, bottom))
    small_w = max(1, region.width // block_size)
    small_h = max(1, region.height // block_size)
    region = region.resize((small_w, small_h), resample=Image.Resampling.BOX)
    region = region.resize((right - left, bottom - top), resample=Image.Resampling.NEAREST)
    result.paste(region, (left, top))
    return result


def gaussian_blur_region(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    sigma: float,
) -> Image.Image:
    """Apply Gaussian blur to a region of an image."""
    left, top, right, bottom = bbox
    left = max(0, left)
    top = max(0, top)
    right = min(image.width, right)
    bottom = min(image.height, bottom)
    if right <= left or bottom <= top:
        return image.copy()
    result = image.copy()
    region = result.crop((left, top, right, bottom))
    radius = max(1, round(sigma * 2))
    region = region.filter(ImageFilter.GaussianBlur(radius=radius))
    result.paste(region, (left, top))
    return result


def downscale_upscale_region(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    scale_factor: int,
) -> Image.Image:
    """Downscale then upscale a region (simulates low-res screenshot)."""
    left, top, right, bottom = bbox
    left = max(0, left)
    top = max(0, top)
    right = min(image.width, right)
    bottom = min(image.height, bottom)
    if right <= left or bottom <= top:
        return image.copy()
    result = image.copy()
    region = result.crop((left, top, right, bottom))
    small_w = max(1, region.width // scale_factor)
    small_h = max(1, region.height // scale_factor)
    region = region.resize((small_w, small_h), resample=Image.Resampling.BILINEAR)
    region = region.resize((right - left, bottom - top), resample=Image.Resampling.NEAREST)
    result.paste(region, (left, top))
    return result


def degrade_region(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    method: str,
    strength: float,
) -> Image.Image:
    """Unified degradation dispatcher.

    method: "mosaic", "gaussian", "downscale"
    strength: block_size for mosaic, sigma for gaussian, scale_factor for downscale
    """
    if method == "mosaic":
        return pixelate_region(image, bbox, block_size=int(strength))
    elif method == "gaussian":
        return gaussian_blur_region(image, bbox, sigma=strength)
    elif method == "downscale":
        return downscale_upscale_region(image, bbox, scale_factor=int(strength))
    else:
        raise ValueError(f"Unknown degradation method: {method}")


@dataclass(frozen=True)
class _GlyphLayout:
    char: str
    x: int
    y: int
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class _TextLayout:
    font: ImageFont.FreeTypeFont
    glyphs: tuple[_GlyphLayout, ...]
    char_bboxes: tuple[tuple[int, int, int, int] | None, ...]
    text_bbox: tuple[int, int, int, int]
    width: int
    height: int


def _layout_text(text: str, config: RenderConfig) -> _TextLayout:
    font = _load_font(config.font_path, config.font_size)
    probe = Image.new("RGB", (max(config.line_width, 64), 4096), config.bg_color)
    draw = ImageDraw.Draw(probe)
    line_height = _measure_line_height(draw, font, config)
    max_line_right = max(config.padding_x + 1, config.line_width - config.padding_x)

    x = config.padding_x
    y = config.padding_y
    glyphs: list[_GlyphLayout] = []
    char_bboxes: list[tuple[int, int, int, int] | None] = []

    for char in text:
        if char == "\n":
            char_bboxes.append(None)
            x = config.padding_x
            y += line_height + config.line_spacing
            continue

        candidate_bbox = draw.textbbox((x, y), char, font=font)
        if x > config.padding_x and candidate_bbox[2] > max_line_right:
            x = config.padding_x
            y += line_height + config.line_spacing
            candidate_bbox = draw.textbbox((x, y), char, font=font)

        glyphs.append(_GlyphLayout(char=char, x=x, y=y, bbox=candidate_bbox))
        char_bboxes.append(candidate_bbox)
        x = candidate_bbox[2]

    text_boxes = [glyph.bbox for glyph in glyphs]
    if text_boxes:
        text_bbox = (
            min(box[0] for box in text_boxes),
            min(box[1] for box in text_boxes),
            max(box[2] for box in text_boxes),
            max(box[3] for box in text_boxes),
        )
    else:
        text_bbox = (
            config.padding_x,
            config.padding_y,
            config.padding_x,
            config.padding_y + line_height,
        )

    width = max(config.line_width, text_bbox[2] + config.padding_x)
    height = max(text_bbox[3] + config.padding_y, config.padding_y * 2 + line_height)
    return _TextLayout(
        font=font,
        glyphs=tuple(glyphs),
        char_bboxes=tuple(char_bboxes),
        text_bbox=text_bbox,
        width=width,
        height=height,
    )


def _measure_line_height(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont,
    config: RenderConfig,
) -> int:
    bbox = draw.textbbox((config.padding_x, config.padding_y), "测试A", font=font)
    return max(1, bbox[3] - bbox[1])
