"""Span-level Joint Decoder: visual lattice -> LLM proposal -> visual verification.

Three-step pipeline that combines visual fingerprint matching with LLM semantic
proposals and visual re-verification to recover pixelated Chinese text spans.
"""

from __future__ import annotations

import logging
import math
import re
import statistics
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

from PIL import Image

from ..data.render import RenderConfig, estimate_span_bbox, pixelate_region, render_single_line
from ..lm.lmstudio import LMStudioClient, strip_think_tags
from ..lm.proposer import Proposer
from ..lm.semantic_analyzer import SemanticHint, analyze_context, get_position_prior
from ..verify.char_fingerprint import CharFingerprintDB
from ..verify.render_and_score import score_cosine_distance
from ..verify.block_match import (
    score_candidate_per_block_ncc,
    score_candidate_per_char_blocks,
)
from ..verify.stroke_features import (
    StrokeFeatureDB,
    extract_query_stroke_features,
    score_candidate_stroke_log_likelihood,
)
from .bigram_lm import BigramLM
from .viterbi import viterbi_decode
from .visual_lattice import VisualLattice


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class DecoderResult:
    """Output of decode_span()."""

    candidates: list[str]  # sorted candidates (best first)
    scores: list[float]  # legacy joint scores (higher = better); T94: = exp(joint_log_posterior) ∈ (0,1]
    visual_scores: list[float]  # pure visual scores (higher = better)
    semantic_scores: list[float]  # LLM semantic scores [0, 1]
    confidence: float  # top-1 vs top-2 score gap
    token_usage: int  # actual LLM token consumption
    lattice_entropy: float  # total lattice entropy
    elapsed_seconds: float  # total decode time
    # T93: per-channel log-likelihoods (aligned with sorted candidates).
    # Empty lists when stroke channel is disabled.
    pixel_log_liks: list[float] = field(default_factory=list)
    stroke_log_liks: list[float] = field(default_factory=list)
    # T94: raw log-posterior per sorted candidate (weighted sum of log-liks).
    # More negative = worse. Legacy `scores` = exp(joint_log_posteriors).
    joint_log_posteriors: list[float] = field(default_factory=list)
    # T104: optional pipeline trace (populated when
    # ``DecodeConfig.enable_debug_trace=True``). None in production so eval
    # pays zero cost; filled with per-step intermediates for offline debug.
    debug_trace: dict[str, Any] | None = None


@dataclass
class DecodeConfig:
    """Configuration for decode_span()."""

    n_candidates: int = 5  # how many candidates LLM should return
    # DEPRECATED (T94): kept as a no-op config field for backward compatibility
    # with older configs/notebooks. The new joint formula uses the per-channel
    # weights below (w_pixel, w_stroke, w_semantic, w_conformance) instead of
    # this single alpha. Remove in a future cleanup task.
    visual_weight: float = 0.5  # [DEPRECATED T94] previously alpha in joint score
    # T94: per-channel weights for the log-posterior joint score.
    # joint_log_posterior = w_pixel*pixel_lik + w_stroke*stroke_lik
    #                       + w_semantic*log(sem_score)
    #                       + w_conformance*log(charset_conformance)
    w_pixel: float = 1.0        # weight for pixel NCC log-likelihood
    # T-Ch2 (Phase 10): restored to Phase 7 T94 design default after the
    # wiring bug was fixed.  T120 had dropped this to 0.0 because the eval
    # script only built stroke_db when ``use_stroke_features`` (the Phase 6
    # T55 candidate-injection flag) was enabled, so the Phase 7 T93 log-lik
    # channel saw ``stroke_db=None`` and emitted 0 uniformly.  Root cause is
    # now fixed in scripts/eval_wechat_pipeline.py: stroke_db is built
    # whenever ``use_stroke_channel`` is on, decoupling from T55.
    w_stroke: float = 1.0       # weight for stroke log-likelihood
    w_semantic: float = 1.0     # weight for log(sem_score)
    w_conformance: float = 1.0  # weight for log(charset_conformance)
    temperature: float = 0.7  # LLM temperature
    max_tokens: int = 400  # LLM max output tokens (T69: bumped from 200 to fit per-line ratings)
    top_k_fingerprint: int = 100  # fingerprint query top-K
    font_size_deltas: tuple[int, ...] = (0,)  # font size deltas for visual verification
    include_visual_hints: bool = True  # whether to include visual hints in LLM prompt
    use_anchors: bool = False  # anchor high-confidence positions in the prompt
    anchor_margin_threshold: float = 0.20  # positions with top1_margin above this are anchored
    use_per_block: bool = False  # enable per-block matching (T45)
    block_match_tolerance: float = 20.0  # L∞ per-block tolerance (cross-engine needs ~20+)
    per_block_top_k: int = 2000  # fingerprint pre-filter size for per-block candidate
    use_viterbi: bool = False  # enable Viterbi sequence decoding (T47)
    viterbi_beam_width: int = 10  # beam width for Viterbi search
    viterbi_lm_weight: float = 1.0  # language model weight in Viterbi
    # Phase 9: reduced from 50.0 to 0.005 after lattice bbox fix.  The
    # fingerprint query returns ``distance = -rrf_score`` values that
    # live in a ~0.01 window (top1..top20 ≈ 0.01), so tau=50 collapsed the
    # softmax to uniform and let the LM dominate (Viterbi top-10 was 100%
    # common bigrams like '是不是/看到了' regardless of visual signal).
    # tau=0.005 matches the natural distance scale so emissions are sharp
    # enough for visual evidence to actually compete with the LM prior.
    # See diag_viterbi_temp_counterfactual.py for the sweep.
    viterbi_emission_temp: float = 0.005
    use_stroke_features: bool = False  # enable stroke feature dual-channel fusion (T55)
    stroke_top_k: int = 500  # stroke feature candidates per position
    # T93: stroke log-likelihood as an independent parallel evidence channel.
    # When on, we also compute a stroke log-likelihood per candidate via
    # `score_candidate_stroke_log_likelihood` and fold it into the visual
    # score using an interim log-space average with the pixel NCC channel.
    # The final log-sum joint formula lives in T94.
    use_stroke_channel: bool = True  # enable parallel stroke log-lik channel (T93)
    stroke_channel_sigma: float = 0.3  # Gaussian sigma for stroke log-likelihood
    stroke_channel_pixel_sigma: float = 0.2  # sigma for pixel NCC log-likelihood

    # T104: debug trace collection. When True, decode_span populates
    # DecoderResult.debug_trace with intermediate pipeline state. Off by
    # default (production zero-cost). Enable via eval CLI ``--dump-traces``
    # for post-hoc diagnosis (lattice top-K / LLM raw response / retry
    # trigger / VLM gate / per-candidate per-channel log-liks).
    enable_debug_trace: bool = False

    # L1 (Phase 9): dedicated CJK candidate-injection LLM propose channel.
    # Fixes the "propose channel since T69 silently dead" bug — diagnostic
    # in docs/diag_archive/diag_ai2_llm_proposal_investigation.md showed
    # 210/210 traces triggered T70 retry and 0/210 raw_response reached
    # the 「猜测」 section under the combined eval prompt.  L1 issues a
    # second, JSON-only propose-first prompt with a larger max_tokens
    # budget to absorb gemini-3-flash <think> burn.  Gated on
    # ``char_type ∈ {cjk_name, cjk_address, cjk_general}`` so phone /
    # digit / mixed regions (where sem channel is dead per
    # ``feedback_phone_sem_dead_channel``) never pay the extra LLM call.
    enable_llm_propose: bool = True   # L1 master switch
    l1_max_proposals: int = 8         # L1 max parsed proposals per call
    l1_propose_max_tokens: int = 800  # L1 max_tokens override (was 400 too small)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def decode_span(
    fingerprint_db: CharFingerprintDB,
    pixelated_img: Image.Image,
    span_bbox: tuple[int, int, int, int],
    char_count: int,
    context_before: str,
    context_after: str,
    render_params: dict[str, Any],
    proposer: Proposer | None = None,
    lm_client: LMStudioClient | None = None,
    model: str = "",
    config: DecodeConfig = DecodeConfig(),
    extra_candidates: list[str] | None = None,
    extra_per_pos_hints: list[str] | None = None,
    bigram_lm: BigramLM | None = None,
    stroke_db: StrokeFeatureDB | None = None,
) -> DecoderResult:
    """Three-step span decoder: visual lattice -> LLM proposal -> visual verification.

    Parameters
    ----------
    fingerprint_db : CharFingerprintDB
        Pre-built character fingerprint database.
    pixelated_img : Image.Image
        The full pixelated image (already degraded).
    span_bbox : tuple
        (left, top, right, bottom) bounding box of the masked span.
    char_count : int
        Number of characters in the masked span.
    context_before : str
        Text before the masked span.
    context_after : str
        Text after the masked span.
    render_params : dict
        Rendering parameters (font_path, font_size, block_size, etc.).
    proposer : Proposer, optional
        Pluggable LLM proposer (preferred). Pass this OR (lm_client + model).
    lm_client : LMStudioClient, optional
        Legacy client for LLM inference. Used only if *proposer* is None.
    model : str
        Model name, used only with *lm_client*.
    config : DecodeConfig
        Decoder configuration.
    extra_candidates : list[str], optional
        Additional candidates (e.g. from VLM OCR) to inject into the
        pre-candidate pool before LLM evaluation.

    Returns
    -------
    DecoderResult
    """
    t0 = time.perf_counter()

    # T104: optional pipeline trace collection.  ``_trace is None`` in
    # production so every ``if _trace is not None`` guard short-circuits
    # to zero overhead.  Populated lazily step-by-step when enabled.
    _trace: dict[str, Any] | None = {} if config.enable_debug_trace else None
    if _trace is not None:
        _trace["char_count"] = int(char_count)
        _trace["span_bbox"] = list(span_bbox)

    # Augment render_params with span_bbox for per-block matching
    if config.use_per_block:
        render_params = {**render_params, "span_bbox": list(span_bbox)}

    # ── Step 1a: Semantic analysis (1 LLM call if proposer available) ───
    # Moved before lattice construction so that lattice_top1, the LLM hint,
    # and anchor template are all prior-aware (T68).  Without a prior the
    # lattice build is unchanged.
    semantic_hint: SemanticHint | None = None
    charset_priors: list[dict[str, float]] | None = None

    if proposer is not None:
        try:
            semantic_hint = analyze_context(
                context_before, context_after, char_count, proposer,
            )
            # Build per-position priors
            if semantic_hint and semantic_hint.charset_prior:
                charset_priors = [
                    get_position_prior(semantic_hint, pos, char_count)
                    for pos in range(char_count)
                ]
        except Exception:
            # T78: Silent by design — analyze_context is best-effort; any
            # failure (LLM timeout, malformed response, etc.) must never
            # break the pipeline. A silent fallback to no charset_priors is
            # the intended behaviour.
            pass

    # ── 1a-bis: Merge VLM per-position hints into charset_priors ────────
    # Architectural separation (2026-04-23): VLM identifies content per
    # position (length is structural, never trusted from VLM). When VLM
    # identified a char at position i, multiplicatively boost it in the
    # lattice charset_prior so it survives top-K trim and ranks high.
    # Empty hint ("") = no boost applied for that position. This rescues
    # partial-VLM scenarios (e.g. VLM returns 3 of 4 digits) which the
    # legacy length-coercion path silently dropped.
    #
    # Note: get_position_prior may return aliased dict objects across
    # positions (e.g. for digit charset where prior is uniform). We deep-
    # copy each per-position dict before mutating so the boost stays
    # scoped to its position.
    if extra_per_pos_hints and len(extra_per_pos_hints) == char_count:
        VLM_PER_POS_BOOST = 100.0  # multiplicative weight on the suggested char
        if charset_priors is None:
            charset_priors = [{"__cjk_boost__": 1.0, "__other_weight__": 1.0}
                              for _ in range(char_count)]
        else:
            charset_priors = [dict(p) if p else {} for p in charset_priors]
        for pos_i, hint_ch in enumerate(extra_per_pos_hints):
            if not hint_ch or len(hint_ch) != 1:
                continue
            prior = charset_priors[pos_i]
            existing = float(prior.get(hint_ch, prior.get("__other_weight__", 1.0)))
            prior[hint_ch] = max(existing, 1.0) * VLM_PER_POS_BOOST

    # T104: record semantic hint summary (bounded size).
    if _trace is not None:
        if semantic_hint is not None:
            cs_prior = semantic_hint.charset_prior or {}
            sorted_items = sorted(
                cs_prior.items(), key=lambda kv: -float(kv[1] or 0.0),
            )
            top15 = [[ch, float(w)] for ch, w in sorted_items[:15]]
            _trace["semantic_hint"] = {
                "char_type": str(semantic_hint.char_type),
                "confidence": float(semantic_hint.confidence),
                "charset_prior_size": int(len(cs_prior)),
                "charset_prior_top15": top15,
            }
        else:
            _trace["semantic_hint"] = None
        # charset_priors_per_pos only included when priors exist (can be large)
        if charset_priors:
            # Store only the top-10 entries per position to keep size bounded
            compact: list[list[list[Any]]] = []
            for prior in charset_priors:
                if not prior:
                    compact.append([])
                    continue
                sorted_pr = sorted(
                    prior.items(), key=lambda kv: -float(kv[1] or 0.0),
                )[:10]
                compact.append([[ch, float(w)] for ch, w in sorted_pr])
            _trace["charset_priors_per_pos"] = compact
        else:
            _trace["charset_priors_per_pos"] = None

    # ── Step 1b: Visual Lattice (0 LLM tokens) ──────────────────────────
    # T_phone_8_calibration: pass char_type + block_size so the lattice
    # builder can apply the per-digit log-bias correction in the narrow
    # phone × bs=8 regime; no-op for every other (type, bs) combination.
    _calib_char_type = (
        str(semantic_hint.char_type) if semantic_hint is not None else None
    )
    try:
        _calib_block_size = int(render_params["block_size"])
    except (KeyError, TypeError, ValueError):
        _calib_block_size = None
    # Phase 9: dynamic per-block re-render rerank inside the lattice.
    # Mirrors the Pass-2 trick from ``_generate_per_block_candidate`` —
    # holds the per-position fingerprint top-1 fixed at every other slot
    # to give the candidate at slot ``i`` real surrounding context, which
    # is what lifted rank-100+ characters to top-1 in the per_block path
    # (vs DB-averaged neighbour fingerprints in the Pass-1 lattice).  We
    # piggy-back on the per_block tolerance + render_params already in
    # use elsewhere, so no new config knobs are introduced.  The factory
    # silently no-ops when ``render_params`` is missing (defensive — the
    # rerank can't render without a font path).
    _lattice_rerank_enabled = bool(
        render_params and render_params.get("font_path")
    )
    lattice = VisualLattice.from_fingerprint_db(
        db=fingerprint_db,
        pixelated_img=pixelated_img,
        span_bbox=span_bbox,
        char_count=char_count,
        top_k=int(config.top_k_fingerprint),
        render_params=render_params,
        charset_priors=charset_priors,
        char_type=_calib_char_type,
        block_size=_calib_block_size,
        enable_per_block_rerank=_lattice_rerank_enabled,
        per_block_rerank_topk=int(config.top_k_fingerprint),
        per_block_tolerance=config.block_match_tolerance,
    )
    lattice_entropy = lattice.joint_entropy()

    # T104: dump lattice top-K (per-position sorted (char, score) pairs).
    # ``_sorted_pairs`` holds up to ``config.top_k_fingerprint`` entries
    # post-softmax.  Cap at 50 per position to keep trace bounded.
    if _trace is not None:
        lat_top_k: list[list[list[Any]]] = []
        for pos in lattice.positions:
            pairs = pos._sorted_pairs[:50] if pos._sorted_pairs else []
            lat_top_k.append([[ch, float(sc)] for ch, sc in pairs])
        _trace["lattice_top_k"] = lat_top_k
        # Phase 9 visibility: was the per-block dynamic re-render rerank
        # actually active for this decode?  Used by Stage A diagnostics
        # to confirm the lattice path took the new code path.
        _trace["lattice_rerank_applied"] = bool(_lattice_rerank_enabled)

    hint_text = lattice.format_hint_for_llm(max_tokens=200) if config.include_visual_hints else ""

    anchor_template = ""
    if config.use_anchors:
        anchor_template = _build_anchor_template(lattice, config.anchor_margin_threshold)

    # ── Step 1c: Stroke feature extraction (if enabled) ──────────────────
    stroke_results_per_pos: list[list[dict]] | None = None
    if config.use_stroke_features and stroke_db is not None:
        stroke_results_per_pos = []
        for ci in range(char_count):
            stroke_qf_list = extract_query_stroke_features(
                fp_db=fingerprint_db,
                pixelated_img=pixelated_img,
                char_index=ci,
                render_params=render_params,
                char_count=char_count,
                span_bbox=span_bbox,
            )
            # Multivariant query: best cosine distance across query variants
            best_results: list[dict] = []
            for sqf in stroke_qf_list:
                results = stroke_db.query(sqf, top_k=config.stroke_top_k)
                if not best_results:
                    best_results = results
                else:
                    # Merge: keep minimum distance per char
                    existing = {r["char"]: r for r in best_results}
                    for r in results:
                        ch = r["char"]
                        if ch in existing:
                            if r["distance"] < existing[ch]["distance"]:
                                existing[ch] = r
                        else:
                            existing[ch] = r
                    best_results = sorted(existing.values(), key=lambda x: x["distance"])
            stroke_results_per_pos.append(best_results[:config.stroke_top_k])

    # ── Step 2: Pre-LLM candidate collection ────────────────────────────
    pre_candidates: list[str] = []
    seen_pre: set[str] = set()

    def _add_unique(cand: str) -> None:
        if cand and len(cand) == char_count and cand not in seen_pre:
            pre_candidates.append(cand)
            seen_pre.add(cand)

    # 2a: Per-block candidate (if enabled)
    pb_candidate: str | None = None
    if config.use_per_block:
        pb_candidate = _generate_per_block_candidate(
            fingerprint_db=fingerprint_db,
            pixelated_img=pixelated_img,
            span_bbox=span_bbox,
            char_count=char_count,
            render_params=render_params,
            top_k=config.per_block_top_k,
            tolerance=config.block_match_tolerance,
            charset_priors=charset_priors,
            stroke_results_per_pos=stroke_results_per_pos,
        )
        if pb_candidate:
            _add_unique(pb_candidate)
    if _trace is not None:
        _trace["per_block_candidate"] = pb_candidate

    # 2b: Viterbi sequence candidate (if enabled)
    viterbi_enabled = bool(config.use_viterbi and bigram_lm is not None)
    viterbi_result = None
    if viterbi_enabled:
        viterbi_result = viterbi_decode(
            fingerprint_db=fingerprint_db,
            pixelated_img=pixelated_img,
            span_bbox=span_bbox,
            char_count=char_count,
            render_params=render_params,
            bigram_lm=bigram_lm,
            emission_top_k=config.per_block_top_k,
            lm_weight=config.viterbi_lm_weight,
            beam_width=config.viterbi_beam_width,
            temperature=config.viterbi_emission_temp,
            charset_priors=charset_priors,
            stroke_results_per_pos=stroke_results_per_pos,
        )
        # T122: extended from 3 to 10 to capture ~41 plumbing-bug samples
        # (lattice pos-reachable but assembly dropped them at K=3).  Simulated
        # gain +3 EM / dilution 2.61× per
        # docs/diag_archive/diag_assembly_extension_simulation.md (S2 row).
        for seq in viterbi_result.top_k_sequences[:10]:
            _add_unique(seq)
    if _trace is not None:
        if viterbi_result is not None:
            _trace["viterbi"] = {
                "enabled": True,
                "top_k_sequences": list(viterbi_result.top_k_sequences[:10]),
                "top_k_log_probs": [
                    float(lp) for lp in viterbi_result.top_k_log_probs[:10]
                ],
            }
        else:
            _trace["viterbi"] = {
                "enabled": False,
                "top_k_sequences": [],
                "top_k_log_probs": [],
            }

    # 2c: VLM / extra candidates (T74 charset conformance gate)
    # VLM candidates with very low conformance vs the active charset prior
    # don't belong in pre_candidates (they distract the LLM eval hint), but
    # we keep them in a separate pool so joint posterior + visual scoring
    # can still judge them.  Soft-score spirit: gate reroutes, not rejects.
    #
    # Threshold ``< 2e-3``: loose enough to catch all-off-domain candidates
    # whose geometric mean lands on the ``__other_weight__=0.001`` sentinel
    # (float-arithmetic can round to 0.0010000000000000002, so a strict
    # ``< 1e-3`` misses them entirely).  A single in-set char pulls the
    # conformance well above this threshold — e.g. 3 digits + 1 non-digit
    # under a digit prior gives geometric mean ≈ 0.178 — so partial hits
    # still reach the LLM eval prompt unmolested.
    vlm_pool_only: list[str] = []
    vlm_gate_events: list[dict[str, Any]] = []
    if extra_candidates:
        for ec in extra_candidates:
            if (
                charset_priors
                and ec
                and len(ec) == char_count
                and ec not in seen_pre
            ):
                ec_conf = _charset_conformance(ec, charset_priors)
                if ec_conf < 2e-3:
                    logger.warning(
                        "T74 VLM gate: %r conf=%.2e -> pool-only "
                        "(skip LLM eval prompt)",
                        ec, ec_conf,
                    )
                    vlm_pool_only.append(ec)
                    if _trace is not None:
                        vlm_gate_events.append({
                            "cand": str(ec),
                            "conformance": float(ec_conf),
                            "action": "gated",
                        })
                    continue
                if _trace is not None:
                    vlm_gate_events.append({
                        "cand": str(ec),
                        "conformance": float(ec_conf),
                        "action": "passed",
                    })
            _add_unique(ec)
    if _trace is not None:
        _trace["vlm_candidates_raw"] = (
            list(extra_candidates) if extra_candidates else None
        )
        _trace["vlm_gate_triggered"] = vlm_gate_events

    # 2c-bis: L1 dedicated CJK propose channel (Phase 9 — fixes the
    # propose-channel-since-T69-silently-dead bug).  Issued BEFORE the
    # LLM eval call so any L1 candidate also gets a 1-10 rating from the
    # eval pass downstream.  Routed through the same charset-conformance
    # gate as VLM raw candidates (T74 pattern): conformant L1 proposals
    # enter ``pre_candidates``; gated L1 proposals fall through to
    # ``vlm_pool_only`` so the joint posterior still judges them.
    l1_propose_active = bool(
        config.enable_llm_propose
        and (proposer is not None or lm_client is not None)
        and semantic_hint is not None
        and semantic_hint.char_type in ("cjk_name", "cjk_address", "cjk_general")
    )
    l1_proposals: list[str] = []
    l1_propose_prompt = ""
    l1_propose_raw = ""
    l1_propose_tokens = 0
    l1_pre_added: list[str] = []
    l1_pool_only_added: list[str] = []
    if l1_propose_active:
        l1_propose_prompt = _build_propose_only_prompt(
            context_before=context_before,
            context_after=context_after,
            char_count=char_count,
            char_type=str(semantic_hint.char_type),
            hint_text=hint_text,
            n_proposals=int(config.l1_max_proposals),
        )
        l1_propose_raw, l1_propose_tokens = _call_llm_propose(
            l1_propose_prompt,
            proposer=proposer,
            lm_client=lm_client,
            model=model,
            config=config,
        )
        l1_proposals = _parse_propose_response(
            l1_propose_raw, char_count, max_n=int(config.l1_max_proposals),
        )
        for cand in l1_proposals:
            if not cand or cand in seen_pre:
                continue
            # Same conformance gate as VLM raw (Step 2c).
            if charset_priors:
                cand_conf = _charset_conformance(cand, charset_priors)
                if cand_conf < 2e-3:
                    logger.info(
                        "L1 conformance gate: %r conf=%.2e -> pool-only",
                        cand, cand_conf,
                    )
                    if cand not in vlm_pool_only:
                        vlm_pool_only.append(cand)
                        l1_pool_only_added.append(cand)
                    continue
            _add_unique(cand)
            l1_pre_added.append(cand)
    if _trace is not None:
        _trace["l1_propose"] = {
            "enabled": bool(l1_propose_active),
            "char_type": (
                str(semantic_hint.char_type) if semantic_hint is not None else None
            ),
            "prompt": l1_propose_prompt,
            "raw_response": l1_propose_raw,
            "parsed_proposals": list(l1_proposals),
            "pre_added": list(l1_pre_added),
            "pool_only_added": list(l1_pool_only_added),
            "token_usage": int(l1_propose_tokens),
        }

    # 2d: Lattice greedy top-1 (always available as fallback)
    lattice_top1 = ""
    for pos in lattice.positions:
        if pos._sorted_pairs:
            lattice_top1 += pos._sorted_pairs[0][0]
        else:
            lattice_top1 += "?"
    _add_unique(lattice_top1)

    # ── Step 3: LLM call — evaluate pre_candidates + propose new ────────
    prompt = _build_eval_prompt(
        context_before=context_before,
        context_after=context_after,
        char_count=char_count,
        hint_text=hint_text,
        pre_candidates=pre_candidates,
        n_proposals=config.n_candidates,
        anchor_template=anchor_template,
    )

    raw_response_text, token_usage = _call_llm(
        prompt, proposer=proposer, lm_client=lm_client, model=model, config=config,
    )

    ratings, proposals = _parse_eval_response(
        raw_response_text, char_count, pre_candidates, max_proposals=config.n_candidates,
    )

    # T104: snapshot first LLM eval pass before possible retry mutates ratings.
    _llm_trace: dict[str, Any] | None = None
    if _trace is not None:
        _first_tokens = int(token_usage)
        _llm_trace = {
            "prompt_char_len": int(len(prompt)),
            "raw_response": str(raw_response_text),
            "raw_response_tokens": _first_tokens,
            "parsed_ratings": {str(k): float(v) for k, v in ratings.items()},
            "parsed_proposals": list(proposals),
            "retry_triggered": False,
            "retry_prompt_char_len": None,
            "retry_raw_response": None,
            "retry_tokens": None,
            "retry_ratings_added": 0,
        }

    # T70: rating-coverage retry.  If the first eval call rated less than
    # half of the pre_candidates (truncated response / format violation),
    # send a simplified rating-only prompt once.  Retry fills in missing
    # ratings — original ratings win on collisions so any propose-rated
    # entries from the first pass are preserved.
    _min_coverage = 0.5
    _target = max(1, len(pre_candidates))
    if len(ratings) < _min_coverage * _target:
        coverage_before = len(ratings)
        simple_prompt = _build_rating_only_prompt(
            context_before=context_before,
            context_after=context_after,
            char_count=char_count,
            hint_text=hint_text,
            pre_candidates=pre_candidates,
        )
        retry_text, retry_tokens = _call_llm(
            simple_prompt,
            proposer=proposer,
            lm_client=lm_client,
            model=model,
            config=config,
        )
        token_usage += retry_tokens
        retry_ratings, _ = _parse_eval_response(
            retry_text, char_count, pre_candidates, max_proposals=0,
        )
        _ratings_added = 0
        for cand, val in retry_ratings.items():
            if cand not in ratings:
                ratings[cand] = val
                _ratings_added += 1
        logger.info(
            "T70 retry triggered: pre_cand=%d, rating coverage %d -> %d",
            len(pre_candidates), coverage_before, len(ratings),
        )
        if _llm_trace is not None:
            _llm_trace["retry_triggered"] = True
            _llm_trace["retry_prompt_char_len"] = int(len(simple_prompt))
            _llm_trace["retry_raw_response"] = str(retry_text)
            _llm_trace["retry_tokens"] = int(retry_tokens)
            _llm_trace["retry_ratings_added"] = int(_ratings_added)
    if _trace is not None:
        _trace["llm_eval"] = _llm_trace

    # ── Build final candidate list with semantic scores ──────────────────
    # T69: every candidate's sem_score is derived from the LLM's own rating
    # output or a computable backoff (pre-candidate rating median, then
    # neutral 0.5). No hardcoded 0.8 default for LLM proposals.
    # T74: vlm_pool_only holds VLM candidates that were gated out of
    # pre_candidates for low charset conformance; they still enter the
    # final pool so joint posterior can judge them.
    all_candidates, sem_scores = _assemble_candidates_with_scores(
        pre_candidates=pre_candidates,
        proposals=proposals,
        ratings=ratings,
        lattice_top1=lattice_top1,
        char_count=char_count,
        extra_pool_only=vlm_pool_only,
    )

    # T104: record pre-sort candidate pools (the LLM eval section above
    # decided which candidates entered each bucket — useful to diff when a
    # trace has unexpected EM).
    if _trace is not None:
        _trace["pre_candidates"] = list(pre_candidates)
        _trace["extra_pool_only"] = list(vlm_pool_only)
        _trace["assembled_candidates"] = list(all_candidates)

    # ── Step 4: Visual verification ──────────────────────────────────────
    visual_scores: list[float] = []
    # T93: parallel channel bookkeeping.  Entries align with all_candidates.
    pixel_log_liks: list[float] = []
    stroke_log_liks: list[float] = []

    # T93 stroke channel is only meaningful when we have a stroke DB *and*
    # a span_bbox resolvable from render_params — the score function needs
    # both to extract query stroke features.
    stroke_channel_active = bool(
        config.use_stroke_channel
        and stroke_db is not None
        and render_params.get("span_bbox") is not None
    )
    # Ensure render_params carries span_bbox for the NCC/stroke helpers
    # even when use_per_block is False.  The pixel-NCC channel always
    # runs, so we inject unconditionally (stroke gating is orthogonal).
    if "span_bbox" not in render_params or render_params.get("span_bbox") is None:
        render_params = {**render_params, "span_bbox": list(span_bbox)}
    # Re-evaluate stroke_channel_active now that span_bbox is guaranteed.
    stroke_channel_active = bool(
        config.use_stroke_channel
        and stroke_db is not None
        and render_params.get("span_bbox") is not None
    )

    if not config.use_per_block:
        font_path = str(render_params["font_path"])
        base_font_size = int(render_params["font_size"])
        block_size = int(render_params["block_size"])
        bg_color = str(render_params.get("bg_color", "#FFFFFF"))
        fg_color = str(render_params.get("fg_color", "#111111"))
        template_text = str(render_params.get("template_text", ""))
        mask_start = render_params.get("mask_start")
        mask_end = render_params.get("mask_end")
        orig_span_crop = pixelated_img.crop(span_bbox)

    for cand in all_candidates:
        # ── T92 pixel-NCC log-likelihood channel ────────────────────────
        # Runs for every candidate regardless of use_per_block, so the
        # combined visual log-likelihood (T93) has a pixel signal.
        try:
            ncc_out = score_candidate_per_block_ncc(
                cand,
                pixelated_img,
                render_params,
                noise_sigma=config.stroke_channel_pixel_sigma,
            )
            pixel_log_liks.append(float(ncc_out["log_likelihood"]))
        except Exception:
            logger.warning(
                "T78: per-block NCC scoring failed for candidate %r; using -12.5 fallback",
                cand,
                exc_info=True,
            )
            pixel_log_liks.append(-12.5)

        # ── T93 stroke log-likelihood channel ───────────────────────────
        if stroke_channel_active:
            try:
                stroke_out = score_candidate_stroke_log_likelihood(
                    cand,
                    pixelated_img,
                    render_params,
                    stroke_db,
                    fingerprint_db,
                    noise_sigma=config.stroke_channel_sigma,
                    span_bbox=span_bbox,
                )
                stroke_log_liks.append(float(stroke_out["log_likelihood"]))
            except Exception:
                logger.warning(
                    "T78: stroke log-likelihood scoring failed for candidate %r; using -12.5 fallback",
                    cand,
                    exc_info=True,
                )
                stroke_log_liks.append(-12.5)
        else:
            # Keep list alignment with all_candidates; neutral 0.0 =
            # no evidence, so combined == pixel channel when added.
            stroke_log_liks.append(0.0)

        # ── Combined visual log-likelihood (kept for legacy `visual_scores`) ──
        # T94: the joint score no longer multiplies this in — pixel and stroke
        # log-liks feed the log-sum joint formula directly. We still populate
        # visual_scores as exp((pixel+stroke)/2) so the notebook / legacy
        # consumers get a meaningful (0, 1] number per candidate.
        pixel_lik = pixel_log_liks[-1]
        stroke_lik = stroke_log_liks[-1]
        if stroke_channel_active:
            combined_log_lik = (pixel_lik + stroke_lik) / 2.0
        else:
            combined_log_lik = pixel_lik
        combined_visual = math.exp(combined_log_lik)

        if config.use_per_block:
            # Per-block legacy path still runs so the old match_ratio
            # fallback (0.0 on exception) remains available if the NCC
            # helper somehow returns a saturated -12.5 for every cand;
            # we prefer the log-lik-based value for the final score.
            try:
                char_scores = score_candidate_per_char_blocks(
                    candidate_text=cand,
                    original_pixelated=pixelated_img,
                    render_params=render_params,
                    tolerance=config.block_match_tolerance,
                )
                _ = char_scores  # computed for side-effectless parity with T48
            except Exception:
                logger.warning(
                    "T78: per-char block scoring failed for candidate %r (legacy path)",
                    cand,
                    exc_info=True,
                )
            visual_scores.append(combined_visual)
            continue

        # Legacy cosine distance scoring (kept for the -12.5 fallback path).
        if mask_start is not None and mask_end is not None:
            full_text = template_text[:int(mask_start)] + cand + template_text[int(mask_end):]
        else:
            full_text = context_before + cand + context_after

        best_visual_score = -1.0
        for delta in config.font_size_deltas:
            font_size = max(8, base_font_size + delta)
            vs = _compute_visual_score(
                full_text=full_text,
                span_bbox=span_bbox,
                font_path=font_path,
                font_size=font_size,
                block_size=block_size,
                fg_color=fg_color,
                bg_color=bg_color,
                orig_span_crop=orig_span_crop,
                img_width=pixelated_img.width,
                mask_start=mask_start,
                mask_end=mask_end,
            )
            if vs > best_visual_score:
                best_visual_score = vs
        _ = best_visual_score  # retained for diagnostics; final score is log-lik
        visual_scores.append(combined_visual)

    # ── Step 5: Joint log-posterior = weighted sum of per-channel log-liks (T94) ─
    # All channels are already log-likelihoods (pixel NCC, stroke) or
    # reinterpreted via log() (semantic score, charset conformance).
    # Replaces the pre-T94 power form vs^w * ss^(1-w) * cf.
    w_p = float(config.w_pixel)
    w_s = float(config.w_stroke)
    w_m = float(config.w_semantic)
    w_c = float(config.w_conformance)
    _eps = 1e-9
    conf_factors = [
        _charset_conformance(cand, charset_priors) for cand in all_candidates
    ]
    joint_log_posteriors: list[float] = []
    for p_lik, s_lik, sem, cf in zip(
        pixel_log_liks, stroke_log_liks, sem_scores, conf_factors
    ):
        # Guard each reinterpreted-as-log term against log(0).
        log_sem = math.log(max(sem, _eps))   # sem ∈ [0, 1]
        log_cf = math.log(max(cf, _eps))     # cf  ∈ (0, 1]
        log_post = (
            w_p * p_lik       # pixel log-lik (already log-scale, ≤ 0)
            + w_s * s_lik     # stroke log-lik (already log-scale, ≤ 0)
            + w_m * log_sem   # semantic (≤ 0)
            + w_c * log_cf    # conformance (≤ 0)
        )
        joint_log_posteriors.append(log_post)

    # Legacy-compat bounded (0, 1] score via exp, preserves downstream contract.
    joint_scores = [math.exp(lp) for lp in joint_log_posteriors]

    # Sort by log-posterior descending (identical order to exp(lp) since exp is monotone).
    sorted_indices = sorted(
        range(len(all_candidates)), key=lambda i: -joint_log_posteriors[i]
    )

    sorted_candidates = [all_candidates[i] for i in sorted_indices]
    sorted_scores = [joint_scores[i] for i in sorted_indices]
    sorted_visual = [visual_scores[i] for i in sorted_indices]
    sorted_semantic = [sem_scores[i] for i in sorted_indices]
    sorted_pixel_log_liks = [pixel_log_liks[i] for i in sorted_indices]
    sorted_stroke_log_liks = [stroke_log_liks[i] for i in sorted_indices]
    sorted_joint_log_posteriors = [joint_log_posteriors[i] for i in sorted_indices]

    # Confidence: top-1 vs top-2 score gap
    if len(sorted_scores) >= 2:
        confidence = sorted_scores[0] - sorted_scores[1]
    elif len(sorted_scores) == 1:
        confidence = sorted_scores[0]
    else:
        confidence = 0.0

    elapsed = time.perf_counter() - t0

    # T104: per-candidate scoring trace (aligned with sorted candidates).
    # conf_factors is pre-sort so we pick the same indices.
    if _trace is not None:
        sorted_conf_factors = [conf_factors[i] for i in sorted_indices]
        per_cand_rows: list[dict[str, Any]] = []
        for cand, p_lik, s_lik, sem, cf, lp in zip(
            sorted_candidates,
            sorted_pixel_log_liks,
            sorted_stroke_log_liks,
            sorted_semantic,
            sorted_conf_factors,
            sorted_joint_log_posteriors,
        ):
            per_cand_rows.append({
                "cand": str(cand),
                "pixel_log_lik": float(p_lik),
                "stroke_log_lik": float(s_lik),
                "semantic_score": float(sem),
                "log_conformance": float(math.log(max(float(cf), 1e-9))),
                "joint_log_posterior": float(lp),
            })
        _trace["per_candidate_scoring"] = per_cand_rows
        _trace["final_prediction"] = (
            str(sorted_candidates[0]) if sorted_candidates else ""
        )

    return DecoderResult(
        candidates=sorted_candidates,
        scores=sorted_scores,
        visual_scores=sorted_visual,
        semantic_scores=sorted_semantic,
        confidence=confidence,
        token_usage=token_usage,
        lattice_entropy=lattice_entropy,
        elapsed_seconds=elapsed,
        pixel_log_liks=sorted_pixel_log_liks,
        stroke_log_liks=sorted_stroke_log_liks,
        joint_log_posteriors=sorted_joint_log_posteriors,
        debug_trace=_trace,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _call_llm(
    prompt: str,
    *,
    proposer: Proposer | None,
    lm_client: LMStudioClient | None,
    model: str,
    config: DecodeConfig,
) -> tuple[str, int]:
    """Dispatch the LLM call via Proposer (preferred) or legacy LMStudioClient.

    Returns (response_text, token_count).
    """
    if proposer is not None:
        result = proposer.propose(prompt)
        return result.text, result.token_usage

    if lm_client is None:
        raise ValueError("Either proposer or lm_client must be provided")

    messages = [{"role": "user", "content": prompt}]
    raw_response = lm_client.chat(
        model=model,
        messages=messages,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    raw_content = str(raw_response["choices"][0]["message"]["content"] or "")
    raw_response_text = strip_think_tags(raw_content)
    token_usage = _extract_token_usage(raw_response)
    return raw_response_text, token_usage


def _build_anchor_template(lattice: "VisualLattice", margin_threshold: float) -> str:
    """Build a partial-fill template from high-confidence lattice positions.

    Positions with ``top1_margin`` above *margin_threshold* are "anchored" to
    their top-1 visual candidate; uncertain positions are shown as □.

    ``top1_margin`` (score gap between rank-0 and rank-1) discriminates
    confidence much better than entropy when all positions share a similar
    number of effective candidates.

    Example output: "□心□了"  (positions 1 and 3 are anchored)
    """
    chars: list[str] = []
    for pos in lattice.positions:
        if pos.top1_margin >= margin_threshold and pos._sorted_pairs:
            chars.append(pos._sorted_pairs[0][0])  # anchor to top-1
        else:
            chars.append("□")
    template = "".join(chars)
    # Only useful if at least one position is anchored and at least one is not
    n_anchored = sum(1 for c in chars if c != "□")
    if n_anchored == 0 or n_anchored == len(chars):
        return ""  # no anchors, or fully anchored — not useful
    return template


def _build_eval_prompt(
    context_before: str,
    context_after: str,
    char_count: int,
    hint_text: str,
    pre_candidates: list[str],
    n_proposals: int,
    anchor_template: str = "",
) -> str:
    """Build LLM prompt that evaluates pre_candidates and proposes new ones."""
    parts = []
    parts.append("一段中文文本中有几个字被像素化遮挡了，请根据上下文和视觉线索推测原文。")
    if context_before:
        parts.append(f"前文：「{context_before}」")
    if context_after:
        parts.append(f"后文：「{context_after}」")
    parts.append(f"被遮挡了{char_count}个字。")
    if anchor_template:
        parts.append(
            f"像素分析已识别出部分字：「{anchor_template}」（□表示未确定的字）"
        )
    if hint_text:
        parts.append(
            f"像素分析得到的视觉线索（仅供参考，可能有误）：\n{hint_text}"
        )

    # List pre-candidates for evaluation
    if pre_candidates:
        parts.append("以下是视觉匹配得到的候选文本，请逐一评估语义合理性（1-10分）：")
        for i, pc in enumerate(pre_candidates, 1):
            parts.append(f"  {i}. {pc}")

    # T69: ask the LLM to emit rating-per-candidate (text -> score) for BOTH
    # sections, so that self-proposed candidates carry a real rating instead
    # of a hardcoded default sem_score.
    parts.append(
        f"要求：\n"
        f"1. 对上面每个候选单独打分（1=完全不通顺，10=非常合理），每行一个，格式为「候选文本: 分数/10」\n"
        f"2. 如果你认为还有更合理的猜测（最多{n_proposals}个，每个恰好{char_count}个字），"
        f"请在「猜测：」后面以相同格式给出，并为每一个写出分数。\n"
        f"3. 严格按以下格式输出，不要加任何解释：\n"
        f"评分：\n"
        f"候选A: 8/10\n"
        f"候选B: 3/10\n"
        f"猜测：\n"
        f"候选C: 7/10\n"
        f"候选D: 5/10"
    )
    return "\n".join(parts)


def _build_rating_only_prompt(
    context_before: str,
    context_after: str,
    char_count: int,
    hint_text: str,
    pre_candidates: list[str],
) -> str:
    """T70 retry prompt: only ask for ratings, no proposals.

    Used when the first eval call returned < 50% rating coverage (truncated
    output / format violation).  The simplified format drops the proposal
    section entirely so the LLM can't derail mid-response; it must only
    rate the candidates we already have.
    """
    parts = [
        "请对以下中文文本候选评估语义合理性（1-10分）。",
    ]
    if context_before:
        parts.append(f"前文：「{context_before}」")
    if context_after:
        parts.append(f"后文：「{context_after}」")
    parts.append(f"被遮挡了{char_count}个字。")
    if hint_text:
        parts.append(f"视觉线索（仅供参考）：\n{hint_text}")
    parts.append("候选：")
    for i, pc in enumerate(pre_candidates, 1):
        parts.append(f"  {i}. {pc}")
    parts.append(
        "严格按下面格式逐行打分（每个候选一行），不要其他内容：\n"
        "评分：\n"
        "候选A: 8/10\n"
        "候选B: 3/10"
    )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# L1 (Phase 9): dedicated CJK candidate-injection propose channel
# ---------------------------------------------------------------------------


def _build_propose_only_prompt(
    context_before: str,
    context_after: str,
    char_count: int,
    char_type: str,
    hint_text: str,
    n_proposals: int = 8,
) -> str:
    """L1: dedicated CJK propose-only prompt (single-shot, JSON output).

    Replaces the ineffective propose-as-tail section in ``_build_eval_prompt``
    that died in 100% of 210 trace samples (see
    ``docs/diag_archive/diag_ai2_llm_proposal_investigation.md``).  No
    ratings, no pre-candidates: the LLM's only job is to propose
    ``n_proposals`` candidates of exactly ``char_count`` CJK chars.
    """
    type_hint = {
        "cjk_name": "中文姓名",
        "cjk_address": "中文地址",
        "cjk_general": "中文词组",
    }.get(char_type, "中文词组")
    parts = [
        f"一段中文文本中有 {char_count} 个汉字（{type_hint}）被像素化遮挡。请提出可能的恢复内容。",
    ]
    if context_before:
        parts.append(f"前文：「{context_before}」")
    if context_after:
        parts.append(f"后文：「{context_after}」")
    if hint_text:
        parts.append(f"视觉线索（仅供参考，可能有误）：\n{hint_text}")
    parts.append(f"请提出最多 {n_proposals} 个最可能的猜测，按可能性从高到低排序。")
    parts.append(f"要求：每个猜测恰好 {char_count} 个汉字。")
    parts.append("严格按下面 JSON 格式输出，不要加任何解释、不要 ```json``` 包装：")
    parts.append('{"proposals": ["猜测1", "猜测2", "猜测3"]}')
    return "\n".join(parts)


def _call_llm_propose(
    prompt: str,
    *,
    proposer: Proposer | None,
    lm_client: LMStudioClient | None,
    model: str,
    config: DecodeConfig,
) -> tuple[str, int]:
    """L1: LLM call with overridden max_tokens (= ``config.l1_propose_max_tokens``).

    Mirrors ``_call_llm`` but bypasses the proposer-config-fixed max_tokens
    so we can absorb the gemini-3-flash ``<think>`` burn (~485 median tokens
    for a 16-char response under the 400-token budget).  Uses the proposer's
    underlying ``openai`` client directly to keep the override per-call and
    thread-safe (eval pipeline runs concurrent samples; mutating
    ``proposer.config`` would race).
    """
    max_tokens = int(config.l1_propose_max_tokens)
    if proposer is not None:
        # Direct call into the proposer's underlying client; we cannot route
        # through ``proposer.propose`` because it reads ``max_tokens_per_call``
        # off the shared config object.  Replicating its post-processing
        # (think-tag strip + token accounting) keeps cumulative counters
        # in sync.  ThreadSafeProposer wraps Proposer with the same surface
        # (``_client``, ``config``, ``_cumulative_tokens``), so this works
        # for both directly-instantiated and thread-safe proposers.
        from .. lm.proposer import _strip_think_tags  # local to avoid cycle

        underlying = getattr(proposer, "_proposer", proposer)
        client = underlying._client
        cfg = underlying.config
        # Route through the cache choke-point (Phase 10 T-A-INFRA).
        from ..lm.call_cache import cached_chat_completions_create

        try:
            response = cached_chat_completions_create(
                client,
                model=cfg.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=cfg.temperature,
                max_tokens=max_tokens,
            )
        except Exception:
            logger.warning("L1: propose LLM call failed; returning empty", exc_info=True)
            return "", 0
        raw_content = response.choices[0].message.content or ""
        text = _strip_think_tags(raw_content)
        tokens = 0
        if response.usage:
            tokens = int(response.usage.total_tokens or 0)
        # Best-effort cumulative-token bookkeeping (no lock; ThreadSafeProposer
        # holds a stat_lock but exposing it would leak abstraction.  The race
        # only affects the displayed cumulative counter, never correctness.)
        try:
            underlying._cumulative_tokens += tokens
            underlying._cumulative_calls += 1
        except Exception:
            pass
        return text, tokens

    if lm_client is None:
        raise ValueError("Either proposer or lm_client must be provided")

    messages = [{"role": "user", "content": prompt}]
    try:
        raw_response = lm_client.chat(
            model=model,
            messages=messages,
            temperature=config.temperature,
            max_tokens=max_tokens,
        )
    except Exception:
        logger.warning("L1: propose LLM call (lm_client) failed; returning empty", exc_info=True)
        return "", 0
    raw_content = str(raw_response["choices"][0]["message"]["content"] or "")
    raw_response_text = strip_think_tags(raw_content)
    token_usage = _extract_token_usage(raw_response)
    return raw_response_text, token_usage


def _parse_propose_response(
    raw_text: str,
    char_count: int,
    max_n: int = 8,
) -> list[str]:
    """L1: parse propose-only JSON response into a CJK candidate list.

    Hardened (T90 lesson): require strict JSON, exact length, all-CJK
    characters.  Silent fallback to ``[]`` on parse failure so a
    malformed propose response never breaks the rest of the pipeline.
    """
    import json as _json

    if not raw_text:
        return []
    text = raw_text.strip()
    # Strip optional ```json ... ``` fence in case the model ignores the
    # "no fence" instruction.
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    obj: Any = None
    raw_list: Any = None
    try:
        obj = _json.loads(text)
    except Exception:
        # Try to salvage a JSON object from inside extra prose.
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                obj = _json.loads(m.group(0))
            except Exception:
                obj = None

    if isinstance(obj, dict):
        raw_list = obj.get("proposals")

    # Truncation salvage: gemini-3-flash sometimes cuts mid-array (e.g.
    # ``{"proposals": ["雪梅", "青枚", "红梅",``).  Pull every quoted string
    # out of the text and let the length+CJK filter below do the rest.
    if not isinstance(raw_list, list):
        quoted = re.findall(r'"([^"]+)"', text)
        # Drop the leading 'proposals' key if it leaked through.
        salvaged = [q for q in quoted if q != "proposals"]
        if salvaged:
            logger.info(
                "L1: salvaged %d quoted strings from truncated/non-JSON response",
                len(salvaged),
            )
            raw_list = salvaged
        else:
            logger.warning(
                "L1: propose response missing 'proposals' list field; raw=%r",
                raw_text[:120],
            )
            return []

    out: list[str] = []
    seen: set[str] = set()
    for item in raw_list:
        if not isinstance(item, str):
            continue
        cand = item.strip()
        if len(cand) != char_count:
            continue
        # All chars must be CJK Unified Ideographs (range 0x4e00-0x9fff,
        # plus extension A 0x3400-0x4dbf).
        if not all(
            ("\u4e00" <= c <= "\u9fff") or ("\u3400" <= c <= "\u4dbf")
            for c in cand
        ):
            continue
        if cand in _PARSER_STOPLIST or cand in seen:
            continue
        out.append(cand)
        seen.add(cand)
        if len(out) >= max_n:
            break
    return out


# Stoplist of parser/LLM control tokens that must never be returned as
# candidate proposals (T90). These are section markers / ratings vocabulary,
# not content — if they slip through a fallback CJK-run scan the downstream
# joint score happily crowns them because they get the default sem_score.
_PARSER_STOPLIST: frozenset[str] = frozenset(
    {"评分", "候选", "猜测", "rating", "guess", "score"}
)

# Header markers that gate the fallback free-form scan (T90 approach 2).
# If the LLM response contains none of these, we refuse to extract
# candidates from unstructured text — we'd rather return nothing than
# surface a rating-header substring as a "proposal".
_GUESS_HEADER_MARKERS: tuple[str, ...] = (
    "猜测", "候选", "guess", "candidates", "candidate",
)


def _extract_candidate_and_rating(
    line: str,
    char_count: int,
) -> tuple[str | None, float | None]:
    """Extract (candidate_text, rating) from a line like "候选A: 8/10" or "候选A 8分".

    Returns (None, None) if the line doesn't look like a rating line.
    The candidate is cleaned of numbering / quotes; rating is clamped 1-10.
    """
    stripped = line.strip()
    if not stripped:
        return None, None

    # Remove leading numbering ("1. ", "1) ", "① ", etc.)
    cleaned = re.sub(r"^[\d①②③④⑤⑥⑦⑧⑨⑩]+[\.\)、\s]+\s*", "", stripped)
    cleaned = re.sub(r"^[-•·*]\s*", "", cleaned)

    # Pattern 1: "<text>: <num>/10" or "<text>：<num>/10"
    m = re.match(
        r"^(.+?)\s*[:：]\s*([\d]+(?:\.\d+)?)\s*(?:/\s*10|分|/10)?\s*$",
        cleaned,
    )
    if m:
        cand = m.group(1).strip().strip("「」\"\"''\"'()（）【】[]").strip()
        try:
            val = float(m.group(2))
        except ValueError:
            return None, None
        if not cand or cand in _PARSER_STOPLIST:
            return None, None
        if len(cand) != char_count:
            return None, None
        val = max(1.0, min(10.0, val))
        return cand, val

    # Pattern 2: "<text> <num>分" / "<text> <num>/10" (space-separated)
    m = re.match(
        r"^(.+?)\s+([\d]+(?:\.\d+)?)\s*(?:/\s*10|分)\s*$",
        cleaned,
    )
    if m:
        cand = m.group(1).strip().strip("「」\"\"''\"'()（）【】[]").strip()
        try:
            val = float(m.group(2))
        except ValueError:
            return None, None
        if not cand or cand in _PARSER_STOPLIST:
            return None, None
        if len(cand) != char_count:
            return None, None
        val = max(1.0, min(10.0, val))
        return cand, val

    return None, None


def _parse_eval_response(
    response_text: str,
    char_count: int,
    pre_candidates: list[str],
    max_proposals: int = 5,
) -> tuple[dict[str, float], list[str]]:
    """Parse LLM evaluation response into ratings and new proposals.

    T69: rating is matched to candidate text (not positional).  Both
    pre-candidates and self-proposed candidates may appear with per-line
    ratings of the form ``<candidate>: <n>/10``.  Legacy positional
    formats (``评分：8,3,5``) still parse as a fallback.

    Returns:
        ratings: {candidate_text: score_1_to_10} — may include proposals
        proposals: new candidate strings from LLM (excluding pre_candidates)
    """
    if not response_text:
        return {}, []

    ratings: dict[str, float] = {}
    proposals: list[str] = []
    pre_set = set(pre_candidates)

    lines = response_text.strip().split("\n")

    # --- Section split: collect 评分 and 猜测 blocks ---
    rating_lines: list[str] = []
    proposal_lines: list[str] = []
    section: str | None = None  # None | "rating" | "proposal"
    positional_inline_numbers: list[float] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if "评分" in stripped:
            section = "rating"
            # Legacy inline positional: "评分：8,3,5"
            after = re.split(r"评分[：:]\s*", stripped, maxsplit=1)
            if len(after) > 1 and after[1].strip():
                tail = after[1].strip()
                # Only treat as positional if it's a pure numeric/comma run
                if re.match(r"^[\d\s,\.分/10]+$", tail):
                    nums = re.findall(r"[\d]+(?:\.\d+)?", tail)
                    positional_inline_numbers = [float(n) for n in nums]
                else:
                    rating_lines.append(tail)
            continue

        if "猜测" in stripped:
            section = "proposal"
            after = re.split(r"猜测[：:]\s*", stripped, maxsplit=1)
            if len(after) > 1 and after[1].strip():
                proposal_lines.append(after[1].strip())
            continue

        if section == "rating":
            rating_lines.append(stripped)
        elif section == "proposal":
            proposal_lines.append(stripped)

    # --- Pass 1: text-based ratings from the rating section ---
    for rl in rating_lines:
        cand, val = _extract_candidate_and_rating(rl, char_count)
        if cand is not None and val is not None:
            ratings[cand] = val

    # --- Pass 2: legacy positional ratings fallback ---
    # If text-matching didn't cover all pre_candidates, fall back to the
    # old positional interpretation (including legacy "N分" patterns).
    if len(ratings) < len(pre_candidates):
        rating_numbers: list[float] = list(positional_inline_numbers)

        if not rating_numbers:
            # "1. 8分", "候选1: 7", "1: 8"
            for line in rating_lines:
                m = re.match(
                    r"^(?:候选)?\s*\d+[\.\)、:：]\s*([\d]+(?:\.\d+)?)\s*分?\s*$",
                    line.strip(),
                )
                if m:
                    rating_numbers.append(float(m.group(1)))

        if not rating_numbers:
            score_matches = re.findall(r"([\d]+(?:\.\d+)?)\s*分", response_text)
            if score_matches:
                rating_numbers = [float(n) for n in score_matches]

        for i, pc in enumerate(pre_candidates):
            if pc in ratings:
                continue
            if i < len(rating_numbers):
                val = max(1.0, min(10.0, rating_numbers[i]))
                ratings[pc] = val

    # --- Pass 3: parse proposals (with optional per-line ratings) ---
    for pl in proposal_lines:
        if len(proposals) >= max_proposals:
            break
        cand, val = _extract_candidate_and_rating(pl, char_count)
        if cand is not None:
            if cand not in pre_set and cand not in proposals:
                proposals.append(cand)
            if val is not None:
                ratings[cand] = val
            continue
        # No rating on the line — fall back to old bare-candidate parsing
        cand_raw = re.sub(r"^[\d①②③④⑤⑥⑦⑧⑨⑩]+[\.\)、\s：:]+\s*", "", pl)
        cand_raw = cand_raw.strip("「」\"\"''\"'()（）【】[]").strip()
        if (
            len(cand_raw) == char_count
            and cand_raw not in pre_set
            and cand_raw not in _PARSER_STOPLIST
            and cand_raw not in proposals
        ):
            proposals.append(cand_raw)

    # --- Pass 4: free-form fallback for proposals (T90 guarded) ---
    if not proposals:
        has_guess_header = any(
            marker in response_text for marker in _GUESS_HEADER_MARKERS
        )
        if has_guess_header:
            fallback_cands = _parse_candidates(
                response_text, char_count, max_proposals + len(pre_candidates)
            )
            proposals = [
                c
                for c in fallback_cands
                if c not in pre_set and c not in _PARSER_STOPLIST
            ][:max_proposals]

    return ratings, proposals


# ---------------------------------------------------------------------------
# T69: unified candidate assembly with rating-derived sem_scores
# ---------------------------------------------------------------------------


def _assemble_candidates_with_scores(
    pre_candidates: list[str],
    proposals: list[str],
    ratings: dict[str, float],
    lattice_top1: str,
    char_count: int,
    extra_pool_only: list[str] | None = None,
) -> tuple[list[str], list[float]]:
    """Build (all_candidates, sem_scores) with no hardcoded 0.8.

    Rules (T69):
      * Every candidate's sem_score is 1) the LLM's rating divided by 10 if
        present, OR 2) the median of pre-candidate ratings if the LLM rated
        something but skipped this candidate, OR 3) neutral 0.5 if the LLM
        gave no numeric ratings at all.
      * No silent 0.8 fallback, no type-specific dictionaries, no hard
        thresholds that remove candidates from the pool.
      * Debug trace: emit a warning whenever a proposal falls back to the
        median / neutral path so offline diagnostics can attribute the score.

    T74: ``extra_pool_only`` holds VLM / extra candidates that were gated
    out of ``pre_candidates`` for low charset conformance (so the LLM eval
    prompt never saw them) but should still enter the final candidate pool
    so the joint posterior (visual + charset) can judge them on its own.
    They enter with a neutral 0.5 sem_score (the LLM never rated them).
    """
    all_candidates: list[str] = []
    sem_scores: list[float] = []
    seen_final: set[str] = set()

    # Median of pre-candidate ratings (if any) — backoff for missing ratings.
    pre_rating_values = [ratings[pc] for pc in pre_candidates if pc in ratings]
    if pre_rating_values:
        median_rating = statistics.median(pre_rating_values)
        median_sem = max(1.0, min(10.0, median_rating)) / 10.0
    else:
        median_sem = 0.5  # neutral when we have no ratings at all

    # Pre-candidates first
    for pc in pre_candidates:
        if pc in seen_final:
            continue
        all_candidates.append(pc)
        if pc in ratings:
            sem_scores.append(ratings[pc] / 10.0)
        else:
            # Per-candidate backoff: use median (not 0.5) so pre-candidates
            # track the LLM's overall enthusiasm for the span rather than a
            # fixed constant.
            sem_scores.append(median_sem)
            logger.debug(
                "sem_score backoff (pre_candidate): %r -> %.3f (median of %d ratings)",
                pc, median_sem, len(pre_rating_values),
            )
        seen_final.add(pc)

    # Self-proposed candidates — the critical T69 fix site.
    for prop in proposals:
        if prop in seen_final:
            continue
        all_candidates.append(prop)
        if prop in ratings:
            sem_scores.append(ratings[prop] / 10.0)
        elif pre_rating_values:
            sem_scores.append(median_sem)
            logger.warning(
                "sem_score backoff (proposal): %r -> %.3f (median of pre-cand ratings; "
                "LLM did not rate its own proposal)",
                prop, median_sem,
            )
        else:
            sem_scores.append(0.5)
            logger.warning(
                "sem_score backoff (proposal): %r -> 0.500 (neutral; no ratings at all)",
                prop,
            )
        seen_final.add(prop)

    # T74: VLM candidates gated out of pre_candidates for low conformance
    # still enter the final pool so the joint posterior can judge them.
    # They never reached the LLM eval prompt, so sem_score is neutral 0.5.
    if extra_pool_only:
        for ec in extra_pool_only:
            if ec in seen_final:
                continue
            if len(ec) != char_count:
                continue
            all_candidates.append(ec)
            sem_scores.append(0.5)
            seen_final.add(ec)
            logger.debug(
                "T74 pool-only VLM candidate appended: %r (neutral sem=0.5)",
                ec,
            )

    # Ensure at least one candidate
    if not all_candidates:
        fallback = lattice_top1 if lattice_top1 else "?" * char_count
        all_candidates.append(fallback)
        sem_scores.append(0.5)

    return all_candidates, sem_scores


def _parse_candidates(response_text: str, char_count: int, n_candidates: int) -> list[str]:
    """Parse LLM response into candidate strings.

    T79 note: legacy parser retained only as the free-form fallback inside
    ``_parse_eval_response`` (Pass 4, guarded by ``_GUESS_HEADER_MARKERS``).
    The primary parsing path is ``_parse_eval_response`` itself (T69), which
    handles rating-annotated responses. Do not add new callers; prefer the
    T69 parser for any new rating-aware prompt.

    Handles numbering, whitespace, quotes, and extracts CJK sequences of exact
    char_count.  Two-pass: first try line-level cleanup, then extract CJK runs
    from lines that don't match directly.
    """
    if not response_text:
        return []

    lines = response_text.strip().split("\n")
    candidates: list[str] = []
    seen: set[str] = set()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Remove common numbering patterns: "1. ", "1、", "1) ", "① ", etc.
        cleaned = re.sub(r"^[\d①②③④⑤⑥⑦⑧⑨⑩]+[\.\)、\s：:]+\s*", "", line)
        # Remove bullet points
        cleaned = re.sub(r"^[-•·*]\s*", "", cleaned)
        # Remove surrounding quotes / brackets
        cleaned = cleaned.strip("「」""''\"'()（）【】[]")
        cleaned = cleaned.strip()

        if not cleaned:
            continue

        # Pass 1: exact length match after cleanup
        if (
            len(cleaned) == char_count
            and cleaned not in seen
            and cleaned not in _PARSER_STOPLIST
        ):
            candidates.append(cleaned)
            seen.add(cleaned)
        else:
            # Pass 2: extract CJK character runs of exact length
            # Handles cases like "传送门（可能性最高）" → "传送门"
            cjk_runs = re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf\uff21-\uff3a\uff41-\uff5a0-9A-Za-z]+", cleaned)
            for run in cjk_runs:
                if (
                    len(run) == char_count
                    and run not in seen
                    and run not in _PARSER_STOPLIST
                ):
                    candidates.append(run)
                    seen.add(run)
                    break

        if len(candidates) >= n_candidates:
            break

    # Pass 3: if still short, try splitting on separators (，、/|；)
    if len(candidates) < n_candidates:
        full_text = response_text.strip()
        for sep in ["，", "、", "/", "；", "|"]:
            if sep in full_text:
                for part in full_text.split(sep):
                    part = part.strip().strip("「」""''\"'()（）【】[]").strip()
                    if (
                        len(part) == char_count
                        and part not in seen
                        and part not in _PARSER_STOPLIST
                    ):
                        candidates.append(part)
                        seen.add(part)
                    if len(candidates) >= n_candidates:
                        break
            if len(candidates) >= n_candidates:
                break

    return candidates


def _charset_conformance(
    text: str,
    charset_priors: list[dict[str, float]] | None,
) -> float:
    """Return geometric mean of per-char prior weights, or 1.0 if no prior.

    For each character ``c`` at position ``i``::

        weight = charset_priors[i].get(c, charset_priors[i]["__other_weight__"])

    CJK characters fall back to ``__cjk_boost__`` when present (mirrors the
    convention in ``_apply_charset_prior``). Missing keys default to 1.0 so
    priors that declare neither ``__other_weight__`` nor ``__cjk_boost__``
    are effectively no-ops.

    Returns ``(prod of weights) ** (1 / len(text))`` — the geometric mean —
    so conformance is length-invariant and multiplicatively composable
    with the other score factors.
    """
    if not charset_priors or not text:
        return 1.0
    n = min(len(text), len(charset_priors))
    if n == 0:
        return 1.0

    log_sum = 0.0
    for i in range(n):
        prior = charset_priors[i]
        if not prior:
            continue
        ch = text[i]
        if ch in prior and not ch.startswith("__"):
            w = prior[ch]
        elif "\u4e00" <= ch <= "\u9fff" and "__cjk_boost__" in prior:
            w = prior["__cjk_boost__"]
        else:
            w = prior.get("__other_weight__", 1.0)
        # Clamp to avoid log(0) / underflow
        w = max(float(w), 1e-9)
        log_sum += math.log(w)

    return math.exp(log_sum / n)


def _apply_charset_prior(
    results: list[dict],
    charset_prior: dict[str, float],
) -> list[dict]:
    """Reweight fingerprint results by charset prior.

    Lower distance = better match.  The prior acts as a multiplicative
    weight on distance: ``adjusted = distance / max(weight, 1e-6)``.

    * weight = 1.0 -> no change
    * weight = 0.001 -> distance * 1000 (candidate pushed to bottom)

    The sentinel keys ``__cjk_boost__`` / ``__other_weight__`` are
    resolved per-character using the CJK block convention.

    If *charset_prior* is empty, returns *results* unchanged.
    """
    if not charset_prior:
        return results

    cjk_boost = charset_prior.get("__cjk_boost__")
    has_other = "__other_weight__" in charset_prior
    other_weight = charset_prior.get("__other_weight__", 0.001)

    reweighted: list[dict] = []
    for r in results:
        ch = r["char"]
        if ch in charset_prior and not ch.startswith("__"):
            weight = charset_prior[ch]
        elif cjk_boost is not None and "\u4e00" <= ch <= "\u9fff":
            weight = cjk_boost
        else:
            weight = other_weight if (cjk_boost is not None or has_other) else 1.0

        adjusted_distance = r["distance"] / max(weight, 1e-6)
        reweighted.append({
            **r,
            "distance": adjusted_distance,
            "original_distance": r["distance"],
        })

    reweighted.sort(key=lambda x: x["distance"])
    return reweighted


def _merge_candidates(
    fp_results: list[dict],
    stroke_results: list[dict] | None,
    max_total: int = 2500,
) -> list[dict]:
    """Merge fingerprint and stroke candidate pools (union strategy).

    For characters in both pools, keeps the fingerprint distance.
    For stroke-only characters, assigns a penalized distance so they
    appear after fingerprint candidates but still enter the reranking pool.
    """
    if not stroke_results:
        return fp_results[:max_total]

    fp_chars = {r["char"]: r for r in fp_results}
    merged = list(fp_results)

    # Penalty: stroke-only candidates get max_fp_distance * 1.1
    max_fp_dist = max((r["distance"] for r in fp_results), default=1.0)
    penalty_base = max_fp_dist * 1.1

    for sr in stroke_results:
        ch = sr["char"]
        if ch not in fp_chars:
            merged.append({
                "char": ch,
                "distance": penalty_base + sr["distance"],
                "rank": len(merged),
                "source": "stroke",
            })

    merged.sort(key=lambda x: x["distance"])
    return merged[:max_total]


def _generate_per_block_candidate(
    fingerprint_db: CharFingerprintDB,
    pixelated_img: Image.Image,
    span_bbox: tuple[int, int, int, int],
    char_count: int,
    render_params: dict[str, Any],
    top_k: int = 200,
    tolerance: float = 3.0,
    charset_priors: list[dict[str, float]] | None = None,
    stroke_results_per_pos: list[list[dict]] | None = None,
) -> str | None:
    """Generate a span candidate via per-position per-block reranking.

    For each character position, fingerprint top-K candidates are reranked
    using full-span per-block matching.  Because interior blocks are
    neighbour-independent, using a fixed placeholder at other positions
    gives the correct per-position ranking.

    If *charset_priors* is provided, fingerprint results are reweighted
    by the per-position charset prior before per-block reranking.

    Returns the assembled span string, or None on failure.
    """
    # Pass 1: fingerprint top-1 per position (used as placeholder context)
    fp_top1: list[str] = []
    fp_candidates_per_pos: list[list[dict]] = []

    for ci in range(char_count):
        # Pass charset prior into query_position so it's applied BEFORE the
        # top-K trim.  Post-hoc ``_apply_charset_prior`` is no longer needed
        # and would double-apply the weights.
        prior = None
        if charset_priors and ci < len(charset_priors):
            prior = charset_priors[ci]
        results = fingerprint_db.query_position(
            pixelated_img=pixelated_img,
            span_bbox=span_bbox,
            char_index=ci,
            top_k=top_k,
            char_count=char_count,
            render_params=render_params,
            charset_prior=prior,
        )
        # Merge stroke candidates (dual-channel fusion)
        stroke_at_pos = stroke_results_per_pos[ci] if stroke_results_per_pos and ci < len(stroke_results_per_pos) else None
        if stroke_at_pos:
            results = _merge_candidates(results, stroke_at_pos)
        fp_candidates_per_pos.append(results)
        fp_top1.append(results[0]["char"] if results else "?")

    # Pass 2: per-block reranking for each position
    best_chars: list[str] = []
    for ci in range(char_count):
        candidates = fp_candidates_per_pos[ci]
        if not candidates:
            best_chars.append("?")
            continue

        best_char = candidates[0]["char"]
        best_ratio = -1.0

        for cand_info in candidates:
            c = cand_info["char"]
            # Span: candidate at position ci, fp_top1 at other positions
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
                # Use only the target position's interior match —
                # ignores noise from wrong-width placeholders at other positions
                if ci < len(char_scores):
                    ratio = char_scores[ci]["interior"]["match_ratio"]
                else:
                    ratio = 0.0
            except Exception:
                # T78: Per-candidate per-position fallback inside a tight
                # inner loop (K candidates x N positions). Logging every
                # failure would flood; a 0.0 match_ratio already signals
                # the candidate as dominated. Use debug for opt-in visibility.
                logger.debug(
                    "T78: per-char block scoring failed at pos %s for char %r; ratio=0.0",
                    ci, c, exc_info=True,
                )
                ratio = 0.0

            if ratio > best_ratio:
                best_ratio = ratio
                best_char = c
                if best_ratio >= 1.0:
                    break  # perfect match — no need to test more candidates

        best_chars.append(best_char)
        fp_top1[ci] = best_char  # propagate corrected char to subsequent positions

    result = "".join(best_chars)
    return result if len(result) == char_count else None


def _compute_visual_score(
    full_text: str,
    span_bbox: tuple[int, int, int, int],
    font_path: str,
    font_size: int,
    block_size: int,
    fg_color: str,
    bg_color: str,
    orig_span_crop: Image.Image,
    img_width: int,
    mask_start: int | None = None,
    mask_end: int | None = None,
) -> float:
    """Render candidate, pixelate, crop span, compare with original.

    Returns visual_score in [0, 1] where higher is better.
    """
    try:
        config = RenderConfig(
            font_path=font_path,
            font_size=font_size,
            line_width=img_width,
            text_color=fg_color,
            bg_color=bg_color,
        )

        rendered = render_single_line(full_text, config)

        # Get the span bbox from the rendered layout
        if mask_start is not None and mask_end is not None:
            rendered_span_bbox = estimate_span_bbox(
                full_text, int(mask_start), int(mask_end), config
            )
        else:
            rendered_span_bbox = span_bbox

        # Pixelate the rendered image at the span region
        rendered_pix = pixelate_region(rendered.image, rendered_span_bbox, block_size=block_size)

        # Crop both to span bbox for comparison
        # Use the original span_bbox for the original image (already cropped)
        # Use the rendered_span_bbox for the rendered image
        cand_crop = rendered_pix.crop(rendered_span_bbox)

        # Resize candidate crop to match original crop size for scoring
        orig_w, orig_h = orig_span_crop.size
        if cand_crop.size != orig_span_crop.size:
            cand_crop = cand_crop.resize((orig_w, orig_h), resample=Image.Resampling.NEAREST)

        cosine_dist = score_cosine_distance(orig_span_crop, cand_crop)
        visual_score = max(0.0, 1.0 - cosine_dist)
        return visual_score
    except Exception:
        # T78: Silent by design — legacy cosine-distance helper used only as
        # a fallback for LLM-free visual scoring. A 0.0 score cleanly demotes
        # the candidate; the main joint-score path (pixel+stroke log-lik)
        # already surfaces any scoring failure separately.
        return 0.0


def _extract_token_usage(response: dict[str, Any]) -> int:
    """Extract total token usage from OpenAI-compatible response."""
    usage = response.get("usage", {})
    if usage:
        return int(usage.get("total_tokens", 0) or 0)
    # Fallback: estimate from response text length
    return 0
