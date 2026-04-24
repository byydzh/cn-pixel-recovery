"""Visual Probability Lattice – structured visual prior for span-level decoding.

Converts raw fingerprint distances into per-position probability distributions
and exposes entropy / confidence diagnostics for downstream decoders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from ..verify.char_fingerprint import CharFingerprintDB


# ---------------------------------------------------------------------------
# T_phone_8_calibration: per-digit log-bias correction for phone × bs=8
# ---------------------------------------------------------------------------
#
# Source: docs/diag_phone_8_lattice_deep_dive.md (Q3) — fingerprint NCC at
# r=0.455 (phone bs=8) shows a systematic per-digit bias in lattice winners:
#   '4' winner 38.0% vs GT 8.7% (4.4× over)   -> penalize
#   '8' winner 3.3%  vs GT 18.5% (5.6× under) -> boost
# Add-one Laplace smoothing on Q3 winner_freq vs gt_freq (23 sample × 92
# position) gives a raw per-digit log-ratio in roughly [-1.4, +2.6] nat.
#
# Phase 9 v3: rolled back per-digit bias to zeros (v2 capped±0.4 still
# over-boost; need per-position confidence-gated approach in Phase 10).
# Plumbing/tests retained for future use.
#
# v2 capped at ±0.4 nat to prevent over-boost (v1 used uncapped values,
# caused all phone_8 positions to predict '3', e.g. wechat_0005 GT=4731 →
# pred=3333).  Cap derived from Q1 GT/top1 fingerprint score gap p50 ≈
# 0.288 nat + safety margin: a calibration nudge larger than the typical
# raw-signal gap overwhelms the visual evidence instead of correcting bias.
# However, even ±0.4 turned out to over-boost in 30-sample eval — needs a
# per-position confidence-gated formulation that only fires when the raw
# top-1 margin is small (TODO: Phase 10).
#
# Applied as a log-bias on the per-position raw fingerprint similarity
# score *before* softmax normalization, equivalent to multiplying the
# likelihood by exp(bias).  Mathematically a Bayesian prior correction,
# NOT a hard threshold — fully soft-score (Phase-9 no-arch-add discipline).
PHONE_BS8_DIGIT_BIAS: dict[str, float] = {
    "0": 0.0,  # rolled back; v2 was -0.154
    "1": 0.0,  # rolled back; v2 was -0.400 (capped from -0.999)
    "2": 0.0,  # rolled back; v2 was +0.400 (capped from +2.079)
    "3": 0.0,  # rolled back; v2 was +0.400 (capped from +2.565)
    "4": 0.0,  # rolled back; v2 was -0.400 (capped from -1.386)
    "5": 0.0,  # rolled back; v2 was +0.400 (capped from +1.504)
    "6": 0.0,  # rolled back; v2 was +0.400 (capped from +1.946)
    "7": 0.0,  # rolled back; v2 was +0.400 (capped from +1.179)
    "8": 0.0,  # rolled back; v2 was +0.400 (capped from +1.504)
    "9": 0.0,  # rolled back; v2 was -0.400 (capped from -1.204)
}


def _apply_phone_8_digit_calibration(
    char: str,
    score: float,
    char_type: str | None,
    block_size: int | None,
) -> float:
    """Return *score* + log-bias when (char_type='digit', block_size=8, char in '0'..'9').

    No-op for any other context (CJK names, addresses, smaller block sizes,
    or non-digit characters even on a digit-typed span).  This makes the
    calibration narrowly scoped to the phone × bs=8 regime where the
    fingerprint NCC bias was characterized, with zero effect on the rest
    of the pipeline.

    Operates additively on a *log-space* score (i.e. log-likelihood) so
    the multiplicative likelihood interpretation is preserved when the
    caller exponentiates downstream.
    """
    if char_type != "digit":
        return score
    if block_size != 8:
        return score
    bias = PHONE_BS8_DIGIT_BIAS.get(char)
    if bias is None:
        return score
    return score + bias


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PositionPrior:
    """Soft visual prior for a single character position."""

    char_scores: dict[str, float]       # char -> normalized score (0-1)
    entropy: float                       # distribution entropy in bits
    top1_margin: float                   # score gap between rank-0 and rank-1
    effective_candidates: int            # number of candidates with score > threshold

    # keep the raw sorted list for convenience
    _sorted_pairs: list[tuple[str, float]] = field(default_factory=list, repr=False)


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class VisualLattice:
    """Probability lattice covering every character position in a masked span."""

    def __init__(self, positions: list[PositionPrior]) -> None:
        self.positions = positions

    # -- per-position queries ------------------------------------------------

    def position_entropy(self, i: int) -> float:
        """Entropy (bits) of position *i*."""
        return self.positions[i].entropy

    def joint_entropy(self) -> float:
        """Sum of per-position entropies (independent upper bound)."""
        return sum(p.entropy for p in self.positions)

    def confidence_ranking(self) -> list[int]:
        """Position indices sorted by descending top1_margin (most confident first)."""
        return sorted(range(len(self.positions)), key=lambda i: -self.positions[i].top1_margin)

    # -- LLM hint -----------------------------------------------------------

    def format_hint_for_llm(
        self,
        max_tokens: int = 200,
        high_margin: float = 0.20,
        low_margin: float = 0.10,
    ) -> str:
        """Generate a concise visual hint string for an LLM decoder.

        Confidence tiers based on ``top1_margin`` (not entropy):

        * **high** (margin >= *high_margin*): show top-3 with scores.
        * **medium** (margin >= *low_margin*): show top-5, labeled uncertain.
        * **low** (margin < *low_margin*): omit – noise is worse than no signal.

        Token budget is approximate (1 CJK char ≈ 2 tokens).
        """
        if not self.positions:
            return ""

        lines: list[str] = []
        tokens_used = 0

        for idx, pos in enumerate(self.positions):
            sorted_pairs = pos._sorted_pairs or sorted(
                pos.char_scores.items(), key=lambda kv: -kv[1]
            )

            if pos.top1_margin >= high_margin:
                top = sorted_pairs[:3]
                cands = " / ".join(f"「{ch}」({sc:.2f})" for ch, sc in top)
                line = f"- 第{idx+1}字: 最可能 {cands}  [视觉置信高]"
            elif pos.top1_margin >= low_margin:
                top = sorted_pairs[:5]
                chars = "".join(f"「{ch}」" for ch, _ in top)
                lo = top[-1][1] if top else 0.0
                hi = top[0][1] if top else 0.0
                line = f"- 第{idx+1}字: 候选分散，前5: {chars}({lo:.2f}-{hi:.2f})  [视觉不确定]"
            else:
                line = f"- 第{idx+1}字: 视觉线索不足，请依据语义推测"

            # rough token estimate: CJK ≈ 2, ASCII ≈ 0.3
            est = sum(2 if ord(c) > 0x7F else 0.3 for c in line)
            if tokens_used + est > max_tokens and lines:
                lines.append(f"  ...（共{len(self.positions)}字位，已省略）")
                break
            lines.append(line)
            tokens_used += est

        return "\n".join(lines)

    # -- factory -------------------------------------------------------------

    @classmethod
    def from_fingerprint_db(
        cls,
        db: CharFingerprintDB,
        pixelated_img: Image.Image | str,
        span_bbox: tuple[int, int, int, int] | list[int],
        char_count: int,
        render_params: dict[str, Any] | None = None,
        top_k: int = 100,
        temperature: float = 1.0,
        score_threshold: float = 0.01,
        charset_priors: list[dict[str, float]] | None = None,
        char_type: str | None = None,
        block_size: int | None = None,
        enable_per_block_rerank: bool = False,
        per_block_rerank_topk: int = 100,
        per_block_tolerance: float = 3.0,
    ) -> VisualLattice:
        """Build a lattice by querying the fingerprint DB for each position.

        If *charset_priors* is supplied, the per-position fingerprint
        results are reweighted by the prior before the softmax-based
        PositionPrior construction.  This makes the greedy ``lattice_top1``
        argmax prior-aware (T68) — a digit-span prior will push random
        CJK matches down even if their raw fingerprint distance is small.

        The prior is applied as a multiplicative weight on distance,
        mirroring ``_apply_charset_prior`` in ``span_decoder``:
        ``adjusted = distance / max(weight, 1e-6)``.  Sentinel keys
        ``__cjk_boost__`` / ``__other_weight__`` are honoured per the
        CJK-block convention.  ``charset_priors=None`` (or an empty list)
        is a strict no-op — behaviour is identical to pre-T68.

        When ``enable_per_block_rerank=True`` (Phase 9 — port
        per-block Pass 2 to lattice), each per-position top-``per_block_rerank_topk``
        candidate is rescored by full-span re-render + per-char interior
        ``match_ratio`` (mirroring ``_generate_per_block_candidate`` Pass 2 in
        ``span_decoder``).  The fingerprint top-1 character at every *other*
        position is held fixed as render context, so the per-position rerank
        sees the actual surrounding glyph row instead of DB-averaged
        neighbour fingerprints — the same dynamic-render trick that lifts
        rank-100+ characters to top-1 in the per_block path.  Requires
        ``render_params`` to be supplied; silent no-op when missing.
        """
        # The charset prior is pushed into the fingerprint query itself so
        # in-set characters survive the top-K trim (the pre-T-digit design
        # applied the prior *after* top-K, which silently lost all digits
        # at coarse block sizes when CJK filler dominated the raw RRF
        # ranking).  The post-hoc ``_reweight_by_charset_prior`` call is
        # therefore redundant and is omitted.
        all_results = db.query_all_positions(
            pixelated_img=pixelated_img,
            span_bbox=tuple(span_bbox),
            char_count=char_count,
            top_k=top_k,
            render_params=render_params,
            charset_priors=charset_priors,
        )

        if enable_per_block_rerank and render_params is not None:
            all_results = _rerank_lattice_by_per_block(
                pass1_results=all_results,
                pixelated_img=pixelated_img,
                span_bbox=tuple(span_bbox),
                render_params=render_params,
                rerank_topk=per_block_rerank_topk,
                tolerance=per_block_tolerance,
            )

        positions: list[PositionPrior] = []
        for pos_results in all_results:
            positions.append(
                _build_position_prior(
                    pos_results,
                    temperature,
                    score_threshold,
                    char_type=char_type,
                    block_size=block_size,
                )
            )
        return cls(positions)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rerank_lattice_by_per_block(
    pass1_results: list[list[dict[str, Any]]],
    pixelated_img: Image.Image | str,
    span_bbox: tuple[int, int, int, int],
    render_params: dict[str, Any],
    rerank_topk: int = 100,
    tolerance: float = 3.0,
) -> list[list[dict[str, Any]]]:
    """Phase 9 — per-block Pass 2 dynamic re-render rerank for the lattice.

    For each position ``i``:
      1. Hold the Pass-1 fingerprint top-1 character fixed at every other
         position to form a span-wide context.
      2. For each candidate ``c`` in the position-``i`` top-``rerank_topk``,
         build ``span = fp_top1[:i] + c + fp_top1[i+1:]``, render it, and
         compute the per-char interior ``match_ratio`` at position ``i`` via
         :func:`score_candidate_per_char_blocks`.
      3. Rerank the top-``rerank_topk`` candidates by descending
         match_ratio.  Untouched (rank-≥-K) candidates are clamped to a
         worse distance than any reranked candidate and keep their
         original relative order.

    The rewritten ``distance`` field is ``1.0 - match_ratio`` (in [0, 1])
    for reranked candidates, so ``_build_position_prior``'s downstream
    ``exp(-d/T)`` softmax produces a sharper top-1 when the rerank finds a
    perfect match.  The original distance is kept on each entry under
    ``original_distance`` for diagnostic purposes.

    Failures inside ``score_candidate_per_char_blocks`` (e.g. layout
    extraction throws) fall back to ``match_ratio = 0.0`` for that
    candidate, identical to the per_block fallback in
    ``span_decoder._generate_per_block_candidate``.  Empty positions are
    passed through unchanged.
    """
    # Local import to avoid a module-level cycle: ``block_match`` pulls in
    # ``data.render`` which imports lattice/decoder helpers in a few paths.
    from ..verify.block_match import score_candidate_per_char_blocks

    char_count = len(pass1_results)
    if char_count == 0:
        return pass1_results

    # Pass-1 top-1 chars form the fixed context for every per-position rerank.
    fp_top1: list[str] = []
    for pos_results in pass1_results:
        fp_top1.append(pos_results[0]["char"] if pos_results else "?")

    reranked_all: list[list[dict[str, Any]]] = []
    for ci in range(char_count):
        pos_results = pass1_results[ci]
        if not pos_results:
            reranked_all.append(pos_results)
            continue

        K = min(int(rerank_topk), len(pos_results))
        head = pos_results[:K]
        tail = pos_results[K:]

        scored: list[tuple[float, dict[str, Any]]] = []
        for cand in head:
            c = cand["char"]
            span_chars = list(fp_top1)
            span_chars[ci] = c
            candidate_span = "".join(span_chars)

            try:
                char_scores = score_candidate_per_char_blocks(
                    candidate_text=candidate_span,
                    original_pixelated=pixelated_img,
                    render_params=render_params,
                    tolerance=tolerance,
                )
                if ci < len(char_scores):
                    ratio = float(char_scores[ci]["interior"]["match_ratio"])
                else:
                    ratio = 0.0
            except Exception:
                # Mirrors per_block fallback (span_decoder.py:1839-1848): a
                # 0.0 ratio dominates the candidate without flooding the
                # logs.  Caller can opt into per-candidate diagnostics via
                # the standard ``logging.DEBUG`` channel if needed.
                ratio = 0.0

            scored.append((ratio, cand))

        # Sort descending by match_ratio (stable: ties keep Pass-1 order).
        scored.sort(key=lambda kv: -kv[0])

        # Rewrite distance + rank for the reranked head.  ``distance``
        # stays in [0, 1] so the auto-temperature (median - min) in
        # ``_build_position_prior`` produces a well-defined softmax.
        head_reranked: list[dict[str, Any]] = []
        worst_head_ratio = 0.0
        for new_rank, (ratio, cand) in enumerate(scored):
            new_entry = dict(cand)
            new_entry["original_distance"] = cand["distance"]
            new_entry["per_block_match_ratio"] = ratio
            new_entry["distance"] = 1.0 - ratio
            new_entry["rank"] = new_rank
            head_reranked.append(new_entry)
            if ratio < worst_head_ratio or new_rank == 0:
                worst_head_ratio = ratio

        # Clamp the tail to a uniformly worse distance so the merged
        # ordering stays monotone regardless of the original Pass-1
        # distance scale (which lives near 0 for RRF ``= -rrf_score``).
        # We pad each tail entry by an epsilon × original-tail-rank to
        # preserve the Pass-1 relative order inside the tail.
        tail_floor = 1.0 - worst_head_ratio + 1e-3  # strictly > worst head
        tail_reranked: list[dict[str, Any]] = []
        for offset, cand in enumerate(tail):
            new_entry = dict(cand)
            new_entry["original_distance"] = cand["distance"]
            new_entry["distance"] = tail_floor + 1e-6 * (offset + 1)
            new_entry["rank"] = K + offset
            tail_reranked.append(new_entry)

        reranked_all.append(head_reranked + tail_reranked)

    return reranked_all


def _reweight_by_charset_prior(
    results: list[dict[str, Any]],
    charset_prior: dict[str, float],
) -> list[dict[str, Any]]:
    """Reweight fingerprint results by a per-position charset prior.

    Mirrors ``span_decoder._apply_charset_prior`` — kept local to avoid a
    cross-module import cycle.  Lower distance = better match, so the
    prior acts as a divisor on distance:

    * weight = 1.0   -> unchanged
    * weight = 0.001 -> distance * 1000 (candidate pushed to bottom)

    Sentinels ``__cjk_boost__`` / ``__other_weight__`` resolve per-character
    via the CJK block convention.  If only ``__other_weight__`` is given,
    ``__cjk_boost__`` is treated as missing (no CJK-specific boost).  If
    the prior dict is empty or falsy, *results* is returned unchanged and
    keeps its original sort.
    """
    if not charset_prior:
        return results

    cjk_boost = charset_prior.get("__cjk_boost__")
    has_other = "__other_weight__" in charset_prior
    other_weight = charset_prior.get("__other_weight__", 1.0)

    reweighted: list[dict[str, Any]] = []
    for r in results:
        ch = r["char"]
        if ch in charset_prior and not ch.startswith("__"):
            weight = charset_prior[ch]
        elif cjk_boost is not None and "\u4e00" <= ch <= "\u9fff":
            weight = cjk_boost
        else:
            weight = other_weight if (cjk_boost is not None or has_other) else 1.0

        adjusted = r["distance"] / max(float(weight), 1e-6)
        reweighted.append({
            **r,
            "distance": adjusted,
            "original_distance": r["distance"],
        })

    reweighted.sort(key=lambda x: x["distance"])
    # Re-rank after resort so downstream consumers get a contiguous rank.
    for new_rank, entry in enumerate(reweighted):
        entry["rank"] = new_rank
    return reweighted


def _build_position_prior(
    query_results: list[dict[str, Any]],
    temperature: float,
    score_threshold: float,
    char_type: str | None = None,
    block_size: int | None = None,
) -> PositionPrior:
    """Convert a list of {char, distance, rank} dicts into a PositionPrior.

    When ``char_type='digit'`` and ``block_size=8`` the per-digit log-bias
    from ``PHONE_BS8_DIGIT_BIAS`` is added to each candidate's log-score
    *before* softmax normalization (T_phone_8_calibration).  Outside that
    regime this is a strict no-op — bias contributes 0 for every char.
    """
    if not query_results:
        return PositionPrior(
            char_scores={},
            entropy=0.0,
            top1_margin=0.0,
            effective_candidates=0,
        )

    # distance -> similarity via exp(-d / T)
    chars = [r["char"] for r in query_results]
    dists = np.array([r["distance"] for r in query_results], dtype=np.float64)

    # Auto-calibrate temperature: use the spread within this position's
    # distance distribution so the softmax is meaningful regardless of
    # the absolute scale of distances.
    if temperature > 0:
        # Use (median - min) as the natural scale; fall back to std or 1e-6
        d_min = dists[0]  # sorted ascending from query
        d_median = float(np.median(dists))
        spread = d_median - d_min
        if spread < 1e-9:
            spread = float(np.std(dists))
        if spread < 1e-9:
            spread = 1e-6
        effective_temp = spread * temperature  # user temperature is a multiplier
    else:
        effective_temp = 1e-6

    # Per-candidate log-similarity = -d / T.  We work in log-space so the
    # phone × bs=8 per-digit bias adds linearly and stays sign-safe even
    # when raw distances are large.  Final raw_scores = exp(log_sim).
    log_sim = -dists / max(effective_temp, 1e-12)

    # T_phone_8_calibration: additive log-bias correction (no-op outside
    # phone × bs=8 digit regime).  Applied BEFORE softmax so it influences
    # the trace-recorded ``_sorted_pairs`` and downstream consumers
    # (lattice_top1, format_hint_for_llm, anchor template).
    if char_type == "digit" and block_size == 8:
        for i, ch in enumerate(chars):
            bias = PHONE_BS8_DIGIT_BIAS.get(ch)
            if bias is not None:
                log_sim[i] += bias

    # Numerical-stability: subtract max before exp so we don't blow up on
    # large negative distances.  Stays mathematically identical because the
    # post-normalisation by raw_scores[0] / sum cancels the constant shift.
    log_sim_shifted = log_sim - float(np.max(log_sim))
    raw_scores = np.exp(log_sim_shifted)

    # The downstream code expects raw_scores sorted descending so that
    # ``raw_scores[0]`` is the rescale denominator and ``_sorted_pairs[0]``
    # is the lattice top-1.  Calibration may reorder candidates, so we
    # re-sort here (chars + raw_scores together) before the entropy /
    # margin computation.
    order = np.argsort(-raw_scores)
    raw_scores = raw_scores[order]
    chars = [chars[i] for i in order.tolist()]

    # normalise to sum-1 for entropy computation, but store the
    # *unnormalised-then-rescaled-to-[0,1]* scores so downstream can
    # multiply with LM scores without double-normalising.
    total = raw_scores.sum()
    if total < 1e-12:
        probs = np.ones_like(raw_scores) / len(raw_scores)
        normed = probs.copy()
    else:
        probs = raw_scores / total          # for entropy
        normed = raw_scores / raw_scores[0]  # rescale so top-1 == 1.0

    # entropy in bits
    safe_probs = probs[probs > 0]
    entropy = float(-np.sum(safe_probs * np.log2(safe_probs)))

    # top-1 margin (using normalised scores)
    sorted_normed = np.sort(normed)[::-1]
    top1_margin = float(sorted_normed[0] - sorted_normed[1]) if len(sorted_normed) > 1 else float(sorted_normed[0])

    # effective candidates
    effective = int(np.sum(normed >= score_threshold))

    char_scores = {c: float(s) for c, s in zip(chars, normed)}
    sorted_pairs = sorted(char_scores.items(), key=lambda kv: -kv[1])

    return PositionPrior(
        char_scores=char_scores,
        entropy=entropy,
        top1_margin=top1_margin,
        effective_candidates=effective,
        _sorted_pairs=sorted_pairs,
    )
