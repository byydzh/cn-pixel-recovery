"""Visual verification utilities for rerendering and scoring candidates."""

from .char_fingerprint import CharFingerprintDB
from .render_and_score import pixelate, rerender_candidate, score_candidate, score_mse, score_ssim
from .visual_descriptors import extract_position_descriptor, extract_span_descriptor, format_descriptor_lines, score_position_descriptor_match

__all__ = [
    "CharFingerprintDB",
    "extract_position_descriptor",
    "extract_span_descriptor",
    "format_descriptor_lines",
    "score_position_descriptor_match",
    "pixelate",
    "rerender_candidate",
    "score_candidate",
    "score_mse",
    "score_ssim",
]
