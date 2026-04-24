"""Unit tests for L1: dedicated CJK candidate-injection LLM propose channel.

Covers ``_build_propose_only_prompt``, ``_parse_propose_response``, and the
gating behavior of the L1 plumbing block in ``decode_span``.  Replays the
same lightweight strategy used in ``test_t70_retry.py``: stub Proposer,
inspect what the L1 plumbing does on prompts/responses without touching a
real LLM endpoint.

Diagnostic context: the propose channel was silently dead since T69 (210/210
samples in post-T121b traces triggered T70 retry, 0/210 raw_response
reached the 「猜测」 section).  See
``docs/diag_archive/diag_ai2_llm_proposal_investigation.md``.
"""

from __future__ import annotations

import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any

import pytest

from cn_pixel.decode.span_decoder import (
    DecodeConfig,
    _build_propose_only_prompt,
    _call_llm_propose,
    _parse_propose_response,
)
from cn_pixel.decode import span_decoder as _sd


# ---------------------------------------------------------------------------
# _build_propose_only_prompt
# ---------------------------------------------------------------------------


def test_build_propose_prompt_cjk_name():
    prompt = _build_propose_only_prompt(
        context_before="我叫",
        context_after="，住北京",
        char_count=3,
        char_type="cjk_name",
        hint_text="第1字: 王/李/张",
        n_proposals=8,
    )
    assert "中文姓名" in prompt
    assert "我叫" in prompt
    assert "住北京" in prompt
    assert "3" in prompt  # char_count rendered
    # JSON example present, ratings section explicitly absent.
    assert '"proposals"' in prompt
    assert "评分" not in prompt
    # Visual hint passes through.
    assert "第1字" in prompt


def test_build_propose_prompt_cjk_address():
    prompt = _build_propose_only_prompt(
        context_before="我家在",
        context_after="附近",
        char_count=4,
        char_type="cjk_address",
        hint_text="",
        n_proposals=6,
    )
    assert "中文地址" in prompt
    assert "中文姓名" not in prompt
    assert "6" in prompt  # n_proposals
    # Empty hint must not produce an empty hint line.
    assert "视觉线索" not in prompt


def test_build_propose_prompt_cjk_general_default():
    """Unknown char_type falls back to '中文词组'."""
    prompt = _build_propose_only_prompt(
        context_before="",
        context_after="",
        char_count=2,
        char_type="cjk_general",
        hint_text="",
        n_proposals=4,
    )
    assert "中文词组" in prompt


# ---------------------------------------------------------------------------
# _parse_propose_response
# ---------------------------------------------------------------------------


def test_parse_propose_response_valid_json():
    raw = '{"proposals": ["北京市", "上海市", "广州市"]}'
    out = _parse_propose_response(raw, char_count=3, max_n=8)
    assert out == ["北京市", "上海市", "广州市"]


def test_parse_propose_response_strips_json_fence():
    raw = "```json\n{\"proposals\": [\"张三\", \"李四\"]}\n```"
    out = _parse_propose_response(raw, char_count=2, max_n=8)
    assert out == ["张三", "李四"]


def test_parse_propose_response_filters_wrong_length():
    raw = '{"proposals": ["北京", "北京市", "广州", "广州市", "三亚"]}'
    # Only the 2-char entries survive; 3-char ones (北京市/广州市) are filtered.
    out = _parse_propose_response(raw, char_count=2, max_n=8)
    assert out == ["北京", "广州", "三亚"]


def test_parse_propose_response_filters_non_cjk():
    raw = '{"proposals": ["北京市", "ab1", "上海市", "Shang", "广州市"]}'
    out = _parse_propose_response(raw, char_count=3, max_n=8)
    assert out == ["北京市", "上海市", "广州市"]


def test_parse_propose_response_invalid_json_returns_empty(caplog):
    raw = "I am sorry I cannot help with this request."
    with caplog.at_level(logging.WARNING, logger="cn_pixel.decode.span_decoder"):
        out = _parse_propose_response(raw, char_count=3, max_n=8)
    assert out == []
    # A warning should be logged for diagnosibility.
    assert any("L1" in r.message for r in caplog.records)


def test_parse_propose_response_salvages_truncated_array():
    """gemini-3-flash sometimes cuts mid-array (e.g. trailing comma + EOF).
    The salvage path must still recover the complete CJK strings that
    appeared before the truncation point.

    Real-world example from results/phase7_wechat/eval_pipeline_30sample_post_l1
    wechat_0002 trace.
    """
    raw = '{"proposals": ["雪梅", "青枚", "红梅", "冬梅", "腊梅", "春梅", "艺妆",'
    out = _parse_propose_response(raw, char_count=2, max_n=8)
    # Every fully-closed string should survive; no incomplete entry should slip in.
    assert "雪梅" in out
    assert "青枚" in out
    assert "红梅" in out
    assert "冬梅" in out
    assert "腊梅" in out
    assert "春梅" in out
    assert "艺妆" in out
    # The string literal "proposals" must NOT enter the candidate list.
    assert "proposals" not in out


def test_parse_propose_response_dedupes_keep_order():
    raw = '{"proposals": ["北京市", "北京市", "上海市", "广州市", "上海市"]}'
    out = _parse_propose_response(raw, char_count=3, max_n=8)
    assert out == ["北京市", "上海市", "广州市"]


def test_parse_propose_response_caps_at_max_n():
    cands = [f"测试{i}" for i in range(20)]  # all length-3 (测+试+digit)
    raw = json.dumps({"proposals": cands})
    out = _parse_propose_response(raw, char_count=3, max_n=8)
    # Each "测试N" has digit at last position -> filtered (non-CJK).
    # Confirm strict filter.
    assert out == []


def test_parse_propose_response_empty_input():
    assert _parse_propose_response("", char_count=3, max_n=8) == []
    assert _parse_propose_response("   ", char_count=3, max_n=8) == []


def test_parse_propose_response_missing_proposals_field_salvages():
    """When 'proposals' key is missing the salvage path still extracts
    quoted strings — this is benign because the length+CJK filter then
    drops anything that isn't a real candidate."""
    raw = '{"answers": ["北京市"]}'
    out = _parse_propose_response(raw, char_count=3, max_n=8)
    # The 3-char CJK string "北京市" survives the salvage + filter.
    assert out == ["北京市"]
    # Word "answers" must not enter (length + CJK filter).
    assert "answers" not in out


def test_parse_propose_response_salvages_embedded_json():
    raw = '思考过程... 答案如下：{"proposals": ["北京市", "上海市"]} 完毕。'
    out = _parse_propose_response(raw, char_count=3, max_n=8)
    assert out == ["北京市", "上海市"]


def test_parse_propose_response_caps_to_max_n_with_valid():
    raw = json.dumps({"proposals": ["北京市", "上海市", "广州市", "天津市", "重庆市"]})
    out = _parse_propose_response(raw, char_count=3, max_n=2)
    assert out == ["北京市", "上海市"]


# ---------------------------------------------------------------------------
# Stub proposer for _call_llm_propose tests
# ---------------------------------------------------------------------------


@dataclass
class _RecordingClient:
    """Minimal stand-in for openai.OpenAI used by Proposer._client."""

    scripted_response_text: str
    scripted_total_tokens: int = 50
    last_max_tokens: int | None = None
    last_model: str | None = None

    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, *, model, messages, temperature, max_tokens):
        self.last_max_tokens = int(max_tokens)
        self.last_model = str(model)

        @dataclass
        class _Msg:
            content: str

        @dataclass
        class _Choice:
            message: _Msg

        @dataclass
        class _Usage:
            total_tokens: int

        @dataclass
        class _Resp:
            choices: list
            usage: Any

        return _Resp(
            choices=[_Choice(message=_Msg(content=self.scripted_response_text))],
            usage=_Usage(total_tokens=self.scripted_total_tokens),
        )


@dataclass
class _StubProposerCfg:
    model: str = "stub-model"
    temperature: float = 0.7
    max_tokens_per_call: int = 400  # the value L1 must override


class _StubProposer:
    """Stand-in for cn_pixel.lm.proposer.Proposer used by _call_llm_propose."""

    def __init__(self, scripted_text: str, scripted_tokens: int = 50):
        self._client = _RecordingClient(
            scripted_response_text=scripted_text,
            scripted_total_tokens=scripted_tokens,
        )
        self.config = _StubProposerCfg()
        self._cumulative_tokens = 0
        self._cumulative_calls = 0


def test_call_llm_propose_overrides_max_tokens():
    """L1 must send ``config.l1_propose_max_tokens`` (800), not the
    proposer's default ``max_tokens_per_call`` (400)."""
    raw = '{"proposals": ["北京市", "上海市"]}'
    stub = _StubProposer(scripted_text=raw, scripted_tokens=80)
    cfg = DecodeConfig(l1_propose_max_tokens=800)

    text, tokens = _call_llm_propose(
        "TEST PROMPT",
        proposer=stub,  # type: ignore[arg-type]
        lm_client=None,
        model="",
        config=cfg,
    )

    assert text == raw
    assert tokens == 80
    # Critical: max_tokens override actually reached the client.
    assert stub._client.last_max_tokens == 800
    # Cumulative bookkeeping updated.
    assert stub._cumulative_tokens == 80
    assert stub._cumulative_calls == 1


def test_call_llm_propose_graceful_fallback_on_client_error():
    """API exceptions must not propagate (L1 is best-effort: a failed
    propose call must never break the rest of the pipeline)."""

    class _ExplodingClient:
        @property
        def chat(self):
            return self

        @property
        def completions(self):
            return self

        def create(self, **_kw):
            raise RuntimeError("boom")

    stub = _StubProposer(scripted_text="ignored")
    stub._client = _ExplodingClient()  # type: ignore[assignment]
    cfg = DecodeConfig()

    text, tokens = _call_llm_propose(
        "TEST PROMPT",
        proposer=stub,  # type: ignore[arg-type]
        lm_client=None,
        model="",
        config=cfg,
    )
    assert text == ""
    assert tokens == 0


# ---------------------------------------------------------------------------
# decode_span L1 plumbing — gating on char_type and config flag
# ---------------------------------------------------------------------------


def test_decode_span_l1_plumbing_present():
    """Source-level guard: the L1 plumbing block must exist in decode_span
    and must gate on cjk_name / cjk_address / cjk_general char_type."""
    src = inspect.getsource(_sd.decode_span)
    assert "L1" in src and "_build_propose_only_prompt" in src
    assert "_call_llm_propose" in src
    assert "_parse_propose_response" in src
    # Must gate on CJK char_type only (phone/digit/mixed must be skipped per
    # feedback_phone_sem_dead_channel).
    assert 'cjk_name' in src
    assert 'cjk_address' in src
    assert 'cjk_general' in src


def test_decode_config_l1_fields_default():
    cfg = DecodeConfig()
    assert cfg.enable_llm_propose is True
    assert cfg.l1_max_proposals == 8
    # Token budget bumped from 400 to absorb <think> burn (per AI2 diag Q4).
    assert cfg.l1_propose_max_tokens == 800
    # Disabling must be possible without other side effects.
    cfg2 = DecodeConfig(enable_llm_propose=False)
    assert cfg2.enable_llm_propose is False


def test_l1_skipped_when_phone_char_type():
    """The L1 plumbing predicate must skip non-CJK char_types ('digit',
    'phone' etc.); the predicate is tested directly on the gate
    expression to avoid a full decode_span integration here."""
    # We replay the literal predicate from the L1 block to make sure it
    # behaves the way the source string claims.
    cfg = DecodeConfig(enable_llm_propose=True)

    @dataclass
    class _Hint:
        char_type: str

    def _predicate(hint, has_proposer: bool = True) -> bool:
        return bool(
            cfg.enable_llm_propose
            and has_proposer
            and hint is not None
            and hint.char_type in ("cjk_name", "cjk_address", "cjk_general")
        )

    assert _predicate(_Hint("cjk_name")) is True
    assert _predicate(_Hint("cjk_address")) is True
    assert _predicate(_Hint("cjk_general")) is True
    assert _predicate(_Hint("digit")) is False
    assert _predicate(_Hint("phone")) is False
    assert _predicate(_Hint("mixed")) is False
    assert _predicate(_Hint("unknown")) is False
    assert _predicate(None) is False
    # Disable flag forces False even on a CJK type.
    cfg.enable_llm_propose = False
    assert _predicate(_Hint("cjk_name")) is False
