"""Viterbi decoder for sequence-level character recovery.

Combines per-position visual emission scores from fingerprint matching
with character bigram transition probabilities to find the globally
optimal character sequence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..verify.char_fingerprint import CharFingerprintDB
from .bigram_lm import BigramLM


@dataclass
class ViterbiResult:
    """Result of Viterbi decoding."""

    best_sequence: str          # top-1 decoded string
    best_log_prob: float        # total log probability
    top_k_sequences: list[str]  # top-K decoded strings
    top_k_log_probs: list[float]


def viterbi_decode(
    fingerprint_db: CharFingerprintDB,
    pixelated_img: "Image.Image",
    span_bbox: tuple[int, int, int, int],
    char_count: int,
    render_params: dict[str, Any],
    bigram_lm: BigramLM,
    emission_top_k: int = 200,
    lm_weight: float = 1.0,
    beam_width: int = 10,
    temperature: float = 50.0,
    charset_priors: list[dict[str, float]] | None = None,
    stroke_results_per_pos: list[list[dict]] | None = None,
) -> ViterbiResult:
    """Run Viterbi decoding to find optimal character sequence.

    Parameters
    ----------
    fingerprint_db : CharFingerprintDB
        Pre-built character fingerprint database.
    pixelated_img : Image.Image
        The full pixelated image.
    span_bbox : tuple
        Bounding box of the span to decode.
    char_count : int
        Number of characters in the span.
    render_params : dict
        Rendering parameters.
    bigram_lm : BigramLM
        Character bigram language model for transition probabilities.
    emission_top_k : int
        Number of top fingerprint candidates per position to consider.
    lm_weight : float
        Weight multiplier for language model transition log-probs.
        Higher = trust language model more, lower = trust visual more.
        Default 1.0 = equal trust.
    beam_width : int
        Number of paths to keep at each step (beam search approximation).
    charset_priors : list[dict[str, float]] | None
        Per-position charset priors from semantic analysis.
        ``charset_priors[i]`` is the prior dict for position *i*.
        If None or empty, no charset reweighting is applied.

    Returns
    -------
    ViterbiResult
    """
    from PIL import Image  # lazy import to avoid circular

    # Step 1: Compute emissions for each position
    # emissions[pos] = list of (char, log_emission_prob) sorted by prob descending
    emissions: list[list[tuple[str, float]]] = []

    for ci in range(char_count):
        # Push charset prior into query_position so in-set characters are
        # protected from the top-K trim (applying the prior only after
        # top-K silently loses digits at coarse block sizes, because the
        # raw RRF ranking is dominated by CJK filler).  The post-hoc
        # ``_apply_prior_to_emissions`` path is therefore unused.
        prior = None
        if charset_priors and ci < len(charset_priors):
            prior = charset_priors[ci]

        results = fingerprint_db.query_position(
            pixelated_img=pixelated_img,
            span_bbox=span_bbox,
            char_index=ci,
            top_k=emission_top_k,
            char_count=char_count,
            render_params=render_params,
            charset_prior=prior,
        )

        if not results:
            emissions.append([("?", 0.0)])
            continue

        # Merge stroke candidates into fingerprint pool (T55)
        if stroke_results_per_pos and ci < len(stroke_results_per_pos):
            stroke_at_pos = stroke_results_per_pos[ci]
            if stroke_at_pos:
                fp_chars = {r["char"] for r in results}
                max_fp_dist = max((r["distance"] for r in results), default=1.0)
                penalty_base = max_fp_dist * 1.1
                for sr in stroke_at_pos:
                    if sr["char"] not in fp_chars:
                        results.append({
                            "char": sr["char"],
                            "distance": penalty_base + sr["distance"],
                            "rank": len(results),
                        })

        # Convert MSE distances to log-emission probabilities
        # Use negative distance as log-prob (lower distance = higher prob)
        # Normalize via log-softmax for numerical stability
        pos_emissions = _distances_to_log_probs(results, temperature=temperature)

        emissions.append(pos_emissions)

    # Step 2: Beam search Viterbi
    # Each beam entry: (log_prob, [chars...])

    # Initialize with position 0
    beam: list[tuple[float, list[str]]] = []
    for char, log_em in emissions[0]:
        log_start = bigram_lm.log_prob_start(char)
        total = log_em + lm_weight * log_start
        beam.append((total, [char]))

    # Keep top beam_width
    beam.sort(key=lambda x: -x[0])
    beam = beam[:beam_width]

    # Extend through positions 1..T-1
    for pos in range(1, char_count):
        new_beam: list[tuple[float, list[str]]] = []

        for prev_log_prob, prev_chars in beam:
            prev_char = prev_chars[-1]

            for char, log_em in emissions[pos]:
                log_trans = bigram_lm.log_prob(prev_char, char)
                total = prev_log_prob + log_em + lm_weight * log_trans
                new_beam.append((total, prev_chars + [char]))

        # Prune to beam_width
        new_beam.sort(key=lambda x: -x[0])
        beam = new_beam[:beam_width]

    # Extract results
    if not beam:
        return ViterbiResult(
            best_sequence="?" * char_count,
            best_log_prob=float("-inf"),
            top_k_sequences=["?" * char_count],
            top_k_log_probs=[float("-inf")],
        )

    top_k_sequences = ["".join(chars) for _, chars in beam]
    top_k_log_probs = [lp for lp, _ in beam]

    return ViterbiResult(
        best_sequence=top_k_sequences[0],
        best_log_prob=top_k_log_probs[0],
        top_k_sequences=top_k_sequences,
        top_k_log_probs=top_k_log_probs,
    )


def _distances_to_log_probs(
    results: list[dict],
    temperature: float = 50.0,
) -> list[tuple[str, float]]:
    """Convert fingerprint MSE distances to log-emission probabilities.

    Uses log-softmax: log P(c) = -distance(c)/tau - log(sum(exp(-distance(j)/tau)))

    Temperature controls sharpness:
    - Low temperature -> sharper distribution, visual matching dominates
    - High temperature -> flatter distribution, language model has more say

    Default tau=50.0 gives moderate sharpness appropriate for not over-relying
    on visual matching (which is cycle-consistent on synthetic data).
    """
    if not results:
        return []

    # Extract distances (MSE), lower = better
    items = [(r["char"], r.get("distance", r.get("mse", 0.0))) for r in results]

    # Compute log-softmax
    neg_scaled = [-d / temperature for _, d in items]
    max_val = max(neg_scaled)

    # log-sum-exp for normalization
    log_sum = max_val + math.log(sum(math.exp(v - max_val) for v in neg_scaled))

    log_probs = [(char, v - log_sum) for (char, _), v in zip(items, neg_scaled)]

    return log_probs


def _apply_prior_to_emissions(
    emissions: list[tuple[str, float]],
    charset_prior: dict[str, float],
) -> list[tuple[str, float]]:
    """Apply charset prior to log-emission probabilities.

    Adds ``log(weight)`` to each emission's log-prob.  If *charset_prior*
    is empty, emissions are returned unchanged.

    The sentinel keys ``__cjk_boost__`` / ``__other_weight__`` are resolved
    to per-character weights using the same convention as the rest of the
    pipeline: CJK Unified Ideographs (U+4E00..U+9FFF) get ``cjk_boost``,
    everything else gets ``other_weight``.
    """
    if not charset_prior:
        return emissions

    cjk_boost = charset_prior.get("__cjk_boost__")
    has_other = "__other_weight__" in charset_prior
    other_weight = charset_prior.get("__other_weight__", 0.001)

    reweighted: list[tuple[str, float]] = []
    for char, log_prob in emissions:
        if char in charset_prior and not char.startswith("__"):
            weight = charset_prior[char]
        elif cjk_boost is not None and "\u4e00" <= char <= "\u9fff":
            weight = cjk_boost
        else:
            weight = other_weight if (cjk_boost is not None or has_other) else 1.0

        # Clamp weight away from zero to avoid -inf log
        weight = max(weight, 1e-6)
        reweighted.append((char, log_prob + math.log(weight)))

    # Re-sort by adjusted log-prob descending
    reweighted.sort(key=lambda x: -x[1])
    return reweighted
