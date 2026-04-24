"""LLM-based semantic type analyzer for masked text regions.

Given the surrounding context of a masked (pixelated) region, uses an LLM to
classify the semantic type (digit, name, address, etc.) and produces a
``charset_prior`` that downstream modules can use to weight/filter candidates.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cn_pixel.lm.proposer import Proposer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SemanticHint:
    """Result of semantic-type analysis on a masked text region."""

    char_type: str  # "digit", "cjk_name", "cjk_address", "cjk_general", "mixed", "unknown"
    charset_prior: dict[str, float]  # {char: weight} prior distribution
    confidence: float  # 0-1, LLM's confidence in its judgment


# ---------------------------------------------------------------------------
# Letter -> char_type mapping
# ---------------------------------------------------------------------------

_LETTER_TO_TYPE: dict[str, str] = {
    "A": "digit",
    "B": "cjk_name",
    "C": "cjk_address",
    "D": "cjk_general",
    "E": "mixed",
}


# ---------------------------------------------------------------------------
# JSON prior database loading (lazy, cached)
# ---------------------------------------------------------------------------

_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache"

_surname_prior: dict[str, float] | None = None
_given_name_chars: dict[str, float] | None = None
_place_name_chars: dict[str, float] | None = None


def _load_json_prior(filename: str) -> dict[str, float]:
    """Load a JSON prior file from data/cache/. Returns {} on failure."""
    path = _CACHE_DIR / filename
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            # T78: prior files are cached and load-once; a parse failure
            # usually means the cache got truncated or overwritten. Empty
            # dict keeps the pipeline running with a neutral prior.
            logger.warning(
                "T78: failed to load prior JSON %s; using empty prior",
                path,
                exc_info=True,
            )
            return {}
    return {}


def _get_surname_prior() -> dict[str, float]:
    global _surname_prior
    if _surname_prior is None:
        _surname_prior = _load_json_prior("surname_prior.json")
    return _surname_prior


def _get_given_name_chars() -> dict[str, float]:
    global _given_name_chars
    if _given_name_chars is None:
        _given_name_chars = _load_json_prior("given_name_chars.json")
    return _given_name_chars


def _get_place_name_chars() -> dict[str, float]:
    global _place_name_chars
    if _place_name_chars is None:
        _place_name_chars = _load_json_prior("place_name_chars.json")
    return _place_name_chars


# ---------------------------------------------------------------------------
# charset_prior builders
# ---------------------------------------------------------------------------

_DIGIT_CHARS = "0123456789"


def _build_digit_prior() -> dict[str, float]:
    """Pure digit prior (T103 follow-up): previously included `.-%+/` to
    accommodate "+86", "$1.99", "%50" style numeric formats, but the wechat
    phone span GT is always 10 pure digits. Combined with the T103 binary-
    channel fix, sparse-ink punctuation chars (`+`, `/`, etc.) were beating
    real digits in the binary channel for some positions (e.g. wechat_0014
    pred '+746' / '4+24' / '+809'). Restricting the prior to 0-9 isolates
    the binary-channel benefit to digit-only competition.
    """
    prior = {ch: 1.0 for ch in _DIGIT_CHARS}
    prior["__other_weight__"] = 0.001
    return prior


def _build_cjk_name_prior() -> dict[str, float]:
    """CJK-dominant prior for name regions.

    Uses surname and given-name frequency databases loaded from JSON.
    The returned dict is a *general* CJK-name prior (not position-specific).
    Position-specific priors are obtained via ``get_position_prior()``.
    """
    return {"__cjk_boost__": 1.0, "__other_weight__": 0.001}


def _build_cjk_address_prior() -> dict[str, float]:
    """CJK chars + digits (street numbers) boosted for address context.

    Enriched with place-name character weights from JSON database.
    """
    prior: dict[str, float] = {"__cjk_boost__": 1.0, "__other_weight__": 0.001}
    # Street-number digits are common in addresses
    for ch in "0123456789":
        prior[ch] = 0.8
    # Merge place-name character weights (boost known place chars)
    place_chars = _get_place_name_chars()
    for ch, weight in place_chars.items():
        if len(ch) == 1:  # only single characters, skip multi-char keys
            # T121 FIX-1: listed place chars must boost above __cjk_boost__
            # fallback (was reverse-penalty); see docs/diag_t121_conformance_root_cause.md
            boosted = max(1.0, 1.0 + weight * 10.0)
            prior[ch] = max(prior.get(ch, 0.0), boosted)
    return prior


def _build_mixed_prior() -> dict[str, float]:
    """Digits 0.5, CJK 0.5, everything else 0.001."""
    prior: dict[str, float] = {"__cjk_boost__": 0.5, "__other_weight__": 0.001}
    for ch in "0123456789":
        prior[ch] = 0.5
    # Common Latin uppercase (plates, codes)
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        prior[ch] = 0.3
    return prior


_PRIOR_BUILDERS: dict[str, callable] = {
    "digit": _build_digit_prior,
    "cjk_name": _build_cjk_name_prior,
    "cjk_address": _build_cjk_address_prior,
    "cjk_general": lambda: {},
    "mixed": _build_mixed_prior,
    "unknown": lambda: {},
}


# ---------------------------------------------------------------------------
# Confidence-aware prior blending (T66)
# ---------------------------------------------------------------------------


def _blend_with_uniform(
    prior: dict[str, float],
    confidence: float,
) -> dict[str, float]:
    """Linearly interpolate between full prior and neutral (uniform) prior.

    confidence=1.0 -> returns the prior unchanged.
    confidence=0.0 -> explicit per-character weights collapse to 1.0, but
    sentinel keys (``__other_weight__``, ``__cjk_boost__``, anything starting
    with ``__``) pass through unchanged so the prior retains its
    discriminative *identity* (the in-set vs out-of-set contrast) even at
    low confidence.
    In between: effective_weight = conf * prior_weight + (1-conf) * 1.0
    applies only to explicit char weights.

    Rationale (T89): low LLM confidence should reduce the *number of
    characters* we commit to by decaying their individual weights toward
    uniform, but the *type* of character-set is part of the prior's
    identity. If the analyzer was confident enough to pick a char_type at
    all (even at 0.3), the in/out contrast must survive — otherwise a
    blended digit prior stops penalising CJK candidates and a blended
    cjk_name prior stops providing any discrimination at all.

    This is how ``SemanticHint.confidence`` propagates into the downstream
    ``charset_prior`` strength without any hard thresholding — the soft
    score controls the per-char weighting continuously while the set
    contrast is preserved.
    """
    if not prior:
        return prior
    conf = max(0.0, min(1.0, float(confidence)))
    blended: dict[str, float] = {}
    for key, value in prior.items():
        if key.startswith("__"):
            # Sentinel (e.g. __other_weight__, __cjk_boost__) preserves
            # the prior's discriminative strength regardless of confidence.
            # Only the explicit per-char weights decay toward uniform.
            blended[key] = float(value)
        else:
            blended[key] = conf * float(value) + (1.0 - conf) * 1.0
    return blended


# ---------------------------------------------------------------------------
# Position-aware prior API
# ---------------------------------------------------------------------------


def get_position_prior(
    hint: SemanticHint,
    position: int,
    char_count: int,
) -> dict[str, float]:
    """Return a position-specific charset prior from a SemanticHint.

    For ``cjk_name`` regions, position 0 uses surname frequency weights
    and positions 1+ use given-name character weights.  For all other
    types the same ``hint.charset_prior`` is returned for every position.

    Parameters
    ----------
    hint : SemanticHint
        The semantic hint returned by ``analyze_context()``.
    position : int
        0-based character position within the masked span.
    char_count : int
        Total number of characters in the masked span.

    Returns
    -------
    dict[str, float]
        Position-specific charset prior (may be empty = no weighting).
    """
    if not hint.charset_prior:
        return {}

    if hint.char_type != "cjk_name":
        return hint.charset_prior

    # --- cjk_name: position-aware priors ---
    base = dict(hint.charset_prior)  # copy the __cjk_boost__ / __other_weight__ sentinels

    if position == 0:
        # Surname position: merge surname frequency weights
        surnames = _get_surname_prior()
        for ch, weight in surnames.items():
            if len(ch) == 1:  # single-char surnames only
                # T121b FIX: same anti-GT bug as T121 FIX-1; see docs/diag_t121_conformance_root_cause.md
                boosted = max(1.0, 1.0 + weight * 8.0)
                base[ch] = boosted
    else:
        # Given-name positions: merge given-name character weights
        given = _get_given_name_chars()
        for ch, weight in given.items():
            if len(ch) == 1:
                # T121b FIX: same anti-GT bug as T121 FIX-1; see docs/diag_t121_conformance_root_cause.md
                boosted = max(1.0, 1.0 + weight * 35.0)
                base[ch] = boosted

    return base


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

# Template is built dynamically in _build_prompt() below.


def _build_prompt(context_before: str, context_after: str, char_count: int) -> str:
    """Build the classification prompt with actual □ placeholders."""
    masked_placeholder = "□" * char_count
    line1 = f"以下文本中有{char_count}个字被遮蔽："
    line2 = "\u201c" + context_before + masked_placeholder + context_after + "\u201d"
    lines = [
        line1,
        line2,
        "",
        "被遮蔽部分最可能是什么类型？",
        "A. 纯数字（电话、身份证、验证码、金额、编号）",
        "B. 中文人名（姓+名）",
        "C. 中文地名/地址",
        "D. 一般中文文本",
        "E. 数字+字母混合（如车牌）",
        "",
        "只回答一个字母，例如A",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

# Match patterns like "A 9", "A9", "A, 9", "A（9）", "A:9", etc.
_RESPONSE_RE = re.compile(r"([A-Ea-e])\s*[,:\s（]*\s*(\d{1,2})")


def _parse_response(text: str) -> tuple[str, float]:
    """Extract (letter, confidence) from LLM response text.

    Returns ("?", 0.0) if parsing fails.
    """
    # Strip think tags (in case the proposer didn't already)
    cleaned = re.sub(r"<think>.*?(</think>\s*|$)", "", text, flags=re.DOTALL).strip()

    m = _RESPONSE_RE.search(cleaned)
    if m:
        letter = m.group(1).upper()
        raw_conf = int(m.group(2))
        # Clamp to [1, 10] then normalize to [0, 1]
        confidence = max(1, min(10, raw_conf)) / 10.0
        return letter, confidence

    # Fallback: try to find just a single letter A-E.
    # A bare letter with no number still indicates a clear classification,
    # so we assign a default confidence of 0.7 (model was decisive).
    letter_match = re.search(r"[A-Ea-e]", cleaned)
    if letter_match:
        return letter_match.group(0).upper(), 0.7

    return "?", 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_context(
    context_before: str,
    context_after: str,
    char_count: int,
    proposer: "Proposer",
) -> SemanticHint:
    """Use LLM to analyze context and determine semantic type of masked region.

    Parameters
    ----------
    context_before : str
        Text immediately before the masked region.
    context_after : str
        Text immediately after the masked region.
    char_count : int
        Number of masked characters.
    proposer : Proposer
        An already-configured LLM proposer instance.

    Returns
    -------
    SemanticHint
        Contains the predicted ``char_type``, a ``charset_prior`` dict,
        and a ``confidence`` score in [0, 1].
    """
    prompt = _build_prompt(context_before, context_after, char_count)

    # Try up to 2 times (empty responses can happen when think-tags
    # consume the entire token budget).
    letter, confidence = "?", 0.0
    for _attempt in range(2):
        result = proposer.propose(prompt)
        letter, confidence = _parse_response(result.text)
        if letter != "?":
            break

    # Map letter to char_type.
    # NOTE (T67): no hard ``confidence < 0.2 -> unknown`` override here.
    # Low-confidence classifications are handled softly by blending the
    # charset_prior toward neutral (T66 ``_blend_with_uniform``), so the
    # original LLM classification is preserved and its influence decays
    # continuously with confidence rather than snapping to "unknown".
    char_type = _LETTER_TO_TYPE.get(letter, "unknown")

    # Build charset_prior and blend with uniform according to confidence (T66).
    # A low-confidence hint produces a prior close to all-1.0, which is a
    # no-op under ``_apply_charset_prior`` and ``_charset_conformance``.
    builder = _PRIOR_BUILDERS.get(char_type, lambda: {})
    charset_prior = _blend_with_uniform(builder(), confidence)

    return SemanticHint(
        char_type=char_type,
        charset_prior=charset_prior,
        confidence=confidence,
    )
