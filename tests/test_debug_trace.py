"""Unit tests for T104: debug trace dump.

Exercises ``DecodeConfig.enable_debug_trace`` end-to-end through
``decode_span``. We patch the heavy dependencies (fingerprint DB queries,
per-block NCC scoring, semantic analyzer) so the test stays deterministic
and fast — the goal is to verify the trace schema and population, not the
accuracy of the pipeline itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from PIL import Image

from cn_pixel.decode import span_decoder as sd
from cn_pixel.decode.span_decoder import (
    DecodeConfig,
    DecoderResult,
    decode_span,
)
from cn_pixel.decode.visual_lattice import PositionPrior, VisualLattice


# ---------------------------------------------------------------------------
# Stub proposer (reused pattern from test_t70_retry)
# ---------------------------------------------------------------------------


@dataclass
class _StubProposer:
    """Minimal stand-in for ``cn_pixel.lm.proposer.Proposer``."""

    scripted: list[tuple[str, int]]
    calls: list[str]

    def propose(self, prompt: str) -> Any:
        self.calls.append(prompt)
        text, tokens = self.scripted.pop(0)

        @dataclass
        class _R:
            text: str
            token_usage: int

        return _R(text=text, token_usage=tokens)


# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------


def _make_lattice(
    char_count: int,
    per_pos_top_chars: list[list[tuple[str, float]]],
) -> VisualLattice:
    """Build a minimal VisualLattice for testing."""
    positions: list[PositionPrior] = []
    for i in range(char_count):
        pairs = per_pos_top_chars[i]
        char_scores = {ch: sc for ch, sc in pairs}
        entropy = 1.0
        top1_margin = (pairs[0][1] - pairs[1][1]) if len(pairs) >= 2 else pairs[0][1]
        positions.append(
            PositionPrior(
                char_scores=char_scores,
                entropy=entropy,
                top1_margin=top1_margin,
                effective_candidates=len(pairs),
                _sorted_pairs=list(pairs),
            )
        )
    return VisualLattice(positions=positions)


def _install_patches(
    monkeypatch,
    lattice: VisualLattice,
    *,
    ncc_log_liks: dict[str, float] | None = None,
    default_ncc_log_lik: float = -1.0,
) -> None:
    """Patch span_decoder's heavy dependencies.

    * ``VisualLattice.from_fingerprint_db`` → return the pre-built lattice.
    * ``score_candidate_per_block_ncc`` → return a scripted log_likelihood.
    * ``analyze_context`` → return None (no semantic hint) unless overridden.
    """
    def fake_from_fingerprint_db(*args, **kwargs):
        return lattice

    monkeypatch.setattr(
        sd.VisualLattice, "from_fingerprint_db", classmethod(
            lambda cls, *a, **kw: lattice
        )
    )

    def fake_ncc(cand, img, render_params, noise_sigma=0.2):
        if ncc_log_liks and cand in ncc_log_liks:
            return {"log_likelihood": ncc_log_liks[cand]}
        return {"log_likelihood": default_ncc_log_lik}

    monkeypatch.setattr(sd, "score_candidate_per_block_ncc", fake_ncc)

    # analyze_context lives at module scope in span_decoder (imported name)
    def fake_analyze_context(*args, **kwargs):
        return None

    monkeypatch.setattr(sd, "analyze_context", fake_analyze_context)


def _run_decode(
    monkeypatch,
    *,
    proposer,
    config: DecodeConfig,
    char_count: int = 2,
    lattice: VisualLattice | None = None,
    ncc_log_liks: dict[str, float] | None = None,
    extra_candidates: list[str] | None = None,
    semantic_hint_obj: Any = None,
) -> DecoderResult:
    """Run decode_span with patched deps and a dummy image."""
    if lattice is None:
        lattice = _make_lattice(
            char_count,
            per_pos_top_chars=[
                [("甲", 1.0), ("乙", 0.5), ("丙", 0.3)],
                [("子", 1.0), ("丑", 0.4), ("寅", 0.2)],
            ][:char_count],
        )

    _install_patches(monkeypatch, lattice, ncc_log_liks=ncc_log_liks)

    # Optionally patch analyze_context to return a real SemanticHint.
    if semantic_hint_obj is not None:
        monkeypatch.setattr(
            sd, "analyze_context", lambda *a, **kw: semantic_hint_obj,
        )
        # Also patch get_position_prior so charset_priors build works.
        monkeypatch.setattr(
            sd, "get_position_prior",
            lambda hint, pos, n: (hint.charset_prior or {}),
        )

    img = Image.new("RGB", (200, 60), "white")
    span_bbox = (10, 10, 100, 50)

    # Minimal render_params (enough for score_candidate_per_block_ncc fake).
    render_params = {
        "font_path": "stub",
        "font_size": 13,
        "block_size": 3,
        "bg_color": "#FFFFFF",
        "fg_color": "#111111",
        "template_text": "前" + "甲" * char_count + "后",
        "mask_start": 1,
        "mask_end": 1 + char_count,
    }

    return decode_span(
        fingerprint_db=None,  # unused (VisualLattice patched)
        pixelated_img=img,
        span_bbox=span_bbox,
        char_count=char_count,
        context_before="前",
        context_after="后",
        render_params=render_params,
        proposer=proposer,
        config=config,
        extra_candidates=extra_candidates,
    )


# ---------------------------------------------------------------------------
# 1. Default (debug off) → debug_trace is None
# ---------------------------------------------------------------------------


def test_debug_trace_disabled_by_default(monkeypatch):
    proposer = _StubProposer(
        scripted=[(
            "评分：\n甲子: 8/10\n乙丑: 4/10\n", 100,
        )],
        calls=[],
    )
    config = DecodeConfig(
        enable_debug_trace=False,
        use_viterbi=False,
        use_per_block=False,
    )
    result = _run_decode(monkeypatch, proposer=proposer, config=config)

    assert result.debug_trace is None


# ---------------------------------------------------------------------------
# 2. Debug on → debug_trace populated with all required top-level keys
# ---------------------------------------------------------------------------


def test_debug_trace_populates_required_keys(monkeypatch):
    proposer = _StubProposer(
        scripted=[(
            "评分：\n甲子: 8/10\n乙丑: 4/10\n", 100,
        )],
        calls=[],
    )
    config = DecodeConfig(
        enable_debug_trace=True,
        use_viterbi=False,
        use_per_block=False,
    )
    result = _run_decode(monkeypatch, proposer=proposer, config=config)

    trace = result.debug_trace
    assert trace is not None
    assert isinstance(trace, dict)

    # Required top-level keys per the T104 schema
    required = {
        "char_count",
        "span_bbox",
        "lattice_top_k",
        "per_candidate_scoring",
        "final_prediction",
    }
    missing = required - set(trace.keys())
    assert not missing, f"missing required trace keys: {missing}"

    # Other schema keys (optional but expected for the common path)
    expected_extra = {
        "semantic_hint",
        "charset_priors_per_pos",
        "per_block_candidate",
        "vlm_candidates_raw",
        "vlm_gate_triggered",
        "viterbi",
        "llm_eval",
        "pre_candidates",
        "extra_pool_only",
        "assembled_candidates",
    }
    for k in expected_extra:
        assert k in trace, f"expected trace key {k!r}"


# ---------------------------------------------------------------------------
# 3. per_candidate_scoring length matches result.candidates
# ---------------------------------------------------------------------------


def test_per_candidate_scoring_aligns_with_sorted_candidates(monkeypatch):
    proposer = _StubProposer(
        scripted=[(
            "评分：\n甲子: 8/10\n"  # only pre_candidate (lattice_top1)
            "猜测：\n乙丑: 5/10\n",
            100,
        )],
        calls=[],
    )
    config = DecodeConfig(
        enable_debug_trace=True,
        use_viterbi=False,
        use_per_block=False,
    )
    result = _run_decode(monkeypatch, proposer=proposer, config=config)

    trace = result.debug_trace
    assert trace is not None
    assert len(trace["per_candidate_scoring"]) == len(result.candidates)
    assert len(result.candidates) >= 1


# ---------------------------------------------------------------------------
# 4. Joint log-posterior sorted desc: top candidate has max value
# ---------------------------------------------------------------------------


def test_per_candidate_scoring_sorted_desc_by_joint(monkeypatch):
    # Give "甲子" a boosted pixel log-lik so it wins regardless of sem score.
    proposer = _StubProposer(
        scripted=[(
            "评分：\n甲子: 5/10\n"
            "猜测：\n乙丑: 9/10\n",
            100,
        )],
        calls=[],
    )
    config = DecodeConfig(
        enable_debug_trace=True,
        use_viterbi=False,
        use_per_block=False,
    )
    result = _run_decode(
        monkeypatch,
        proposer=proposer,
        config=config,
        ncc_log_liks={"甲子": -0.5, "乙丑": -10.0},
    )

    trace = result.debug_trace
    rows = trace["per_candidate_scoring"]
    assert len(rows) >= 2
    # Rank 0 must have the maximum joint_log_posterior
    joints = [r["joint_log_posterior"] for r in rows]
    assert joints[0] == max(joints), (
        f"first row should be max, got {joints}"
    )
    # And top-1 prediction must agree with final_prediction
    assert trace["final_prediction"] == rows[0]["cand"]
    assert result.candidates[0] == trace["final_prediction"]


# ---------------------------------------------------------------------------
# 5. T70 retry path: trace records retry_triggered=True and retry fields
# ---------------------------------------------------------------------------


def test_debug_trace_records_t70_retry(monkeypatch):
    """First LLM call returns 0 ratings → retry fires → trace records it."""
    first = "评分：\n"  # 0 ratings → coverage 0/N < 50% → retry
    retry = (
        "评分：\n"
        "甲子: 7/10\n"
    )
    # pre_candidates will include lattice_top1 "甲子" (from default lattice).
    proposer = _StubProposer(
        scripted=[(first, 50), (retry, 30)],
        calls=[],
    )
    config = DecodeConfig(
        enable_debug_trace=True,
        use_viterbi=False,
        use_per_block=False,
    )
    result = _run_decode(monkeypatch, proposer=proposer, config=config)

    trace = result.debug_trace
    assert trace is not None
    llm = trace["llm_eval"]
    assert llm["retry_triggered"] is True
    assert llm["retry_raw_response"] is not None
    assert "甲子" in llm["retry_raw_response"]
    assert llm["retry_tokens"] == 30
    assert llm["retry_ratings_added"] >= 1
    # Both LLM calls must have been made.
    assert len(proposer.calls) == 2


def test_debug_trace_no_retry_when_coverage_ok(monkeypatch):
    """First call rates all pre_candidates → retry must NOT fire."""
    first = (
        "评分：\n"
        "甲子: 8/10\n"
    )
    proposer = _StubProposer(scripted=[(first, 70)], calls=[])
    config = DecodeConfig(
        enable_debug_trace=True,
        use_viterbi=False,
        use_per_block=False,
    )
    result = _run_decode(monkeypatch, proposer=proposer, config=config)

    trace = result.debug_trace
    llm = trace["llm_eval"]
    assert llm["retry_triggered"] is False
    assert llm["retry_raw_response"] is None
    assert llm["retry_ratings_added"] == 0
    assert len(proposer.calls) == 1


# ---------------------------------------------------------------------------
# 6. T74 VLM gate path: trace records a gated event when VLM candidate fails
#    the charset conformance check.
# ---------------------------------------------------------------------------


def test_debug_trace_records_t74_vlm_gate(monkeypatch):
    """With a digit charset prior and a low-conformance VLM candidate,
    the gate should fire and the trace should log the event."""

    # Build a SemanticHint object with a digit-only charset prior.
    @dataclass
    class _Hint:
        char_type: str = "digit"
        charset_prior: dict[str, float] | None = None
        confidence: float = 0.9

    digit_prior = {ch: 1.0 for ch in "0123456789"}
    digit_prior["__other_weight__"] = 0.001
    hint = _Hint(charset_prior=digit_prior)

    # Build a 4-position lattice (digit span).
    lattice = _make_lattice(
        char_count=4,
        per_pos_top_chars=[
            [("1", 1.0), ("2", 0.5)],
            [("3", 1.0), ("4", 0.5)],
            [("5", 1.0), ("6", 0.5)],
            [("7", 1.0), ("8", 0.5)],
        ],
    )

    # LLM rates a single pre_candidate (lattice_top1 "1357").
    proposer = _StubProposer(
        scripted=[(
            "评分：\n1357: 7/10\n",
            80,
        )],
        calls=[],
    )
    config = DecodeConfig(
        enable_debug_trace=True,
        use_viterbi=False,
        use_per_block=False,
    )

    # VLM returns a 4-char non-digit string → gate should fire.
    vlm_bad = "abcd"
    result = _run_decode(
        monkeypatch,
        proposer=proposer,
        config=config,
        char_count=4,
        lattice=lattice,
        extra_candidates=[vlm_bad],
        semantic_hint_obj=hint,
    )

    trace = result.debug_trace
    assert trace is not None
    events = trace["vlm_gate_triggered"]
    assert isinstance(events, list) and len(events) >= 1
    gated = [e for e in events if e["action"] == "gated"]
    assert len(gated) == 1
    assert gated[0]["cand"] == vlm_bad
    assert gated[0]["conformance"] < 2e-3

    # Semantic hint also surfaced
    assert trace["semantic_hint"] is not None
    assert trace["semantic_hint"]["char_type"] == "digit"

    # VLM raw candidate list surfaces
    assert trace["vlm_candidates_raw"] == [vlm_bad]


# ---------------------------------------------------------------------------
# 7. Schema sanity: lattice_top_k shape matches char_count
# ---------------------------------------------------------------------------


def test_lattice_top_k_shape(monkeypatch):
    proposer = _StubProposer(
        scripted=[("评分：\n甲子: 8/10\n", 60)],
        calls=[],
    )
    config = DecodeConfig(
        enable_debug_trace=True,
        use_viterbi=False,
        use_per_block=False,
    )
    result = _run_decode(monkeypatch, proposer=proposer, config=config, char_count=2)

    trace = result.debug_trace
    lat = trace["lattice_top_k"]
    assert len(lat) == 2
    # Each position: list of [char, score] pairs (at most 50)
    for pos_pairs in lat:
        assert isinstance(pos_pairs, list)
        assert len(pos_pairs) <= 50
        for pair in pos_pairs:
            assert isinstance(pair, list) and len(pair) == 2
            assert isinstance(pair[0], str)
            assert isinstance(pair[1], float)
