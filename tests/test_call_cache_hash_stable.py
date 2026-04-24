"""Tests for CallCache key derivation stability (Phase 10 T-A-INFRA).

Guarantees:
* Identical inputs → identical keys across invocations.
* Any field change (model / temperature / max_tokens / message content) →
  key changes.
* VLM case: two logically-identical requests built from different file
  paths but same image bytes → same key (base64 payload IS the discriminator).
"""

from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from cn_pixel.lm.call_cache import make_key, normalize_messages


def _text_messages(prompt: str):
    return [{"role": "user", "content": prompt}]


def _vlm_messages(prompt: str, png_bytes: bytes):
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def test_key_stable_for_identical_text_request():
    msgs = _text_messages("分析这段文本：你好□□世界")
    k1 = make_key(model="gemini-3-flash", messages=msgs, temperature=0.7, max_tokens=400)
    k2 = make_key(model="gemini-3-flash", messages=msgs, temperature=0.7, max_tokens=400)
    assert k1 == k2
    assert isinstance(k1, str)
    assert len(k1) == 64  # sha256 hex


def test_key_changes_on_prompt_tweak():
    k1 = make_key(
        model="gemini-3-flash",
        messages=_text_messages("prompt A"),
        temperature=0.7,
        max_tokens=400,
    )
    k2 = make_key(
        model="gemini-3-flash",
        messages=_text_messages("prompt B"),
        temperature=0.7,
        max_tokens=400,
    )
    assert k1 != k2


def test_key_changes_on_max_tokens():
    msgs = _text_messages("同一 prompt")
    k1 = make_key(model="gemini-3-flash", messages=msgs, temperature=0.7, max_tokens=400)
    k2 = make_key(model="gemini-3-flash", messages=msgs, temperature=0.7, max_tokens=800)
    assert k1 != k2


def test_key_changes_on_temperature():
    msgs = _text_messages("prompt")
    k1 = make_key(model="gemini-3-flash", messages=msgs, temperature=0.7, max_tokens=400)
    k2 = make_key(model="gemini-3-flash", messages=msgs, temperature=0.0, max_tokens=400)
    assert k1 != k2


def test_key_changes_on_model():
    msgs = _text_messages("prompt")
    k1 = make_key(model="gemini-3-flash", messages=msgs, temperature=0.7, max_tokens=400)
    k2 = make_key(model="gpt-4o", messages=msgs, temperature=0.7, max_tokens=400)
    assert k1 != k2


def test_vlm_key_reflects_image_bytes_not_path(tmp_path):
    """Phase 10 guarantee: same pixel content → same key, independent of
    the file path the image was loaded from."""
    img = Image.new("RGB", (32, 16), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    path_a = tmp_path / "a" / "sample.png"
    path_b = tmp_path / "b" / "different_name.png"
    path_a.parent.mkdir(parents=True)
    path_b.parent.mkdir(parents=True)
    path_a.write_bytes(png_bytes)
    path_b.write_bytes(png_bytes)

    # Both messages build from the same in-memory bytes; a real caller
    # would read from either path_a or path_b and get identical bytes.
    msgs_a = _vlm_messages("辨认被遮挡的字", path_a.read_bytes())
    msgs_b = _vlm_messages("辨认被遮挡的字", path_b.read_bytes())

    k_a = make_key(model="gemini-3-flash", messages=msgs_a, temperature=0.3, max_tokens=100)
    k_b = make_key(model="gemini-3-flash", messages=msgs_b, temperature=0.3, max_tokens=100)
    assert k_a == k_b


def test_vlm_key_changes_with_different_image_content():
    img_red = Image.new("RGB", (32, 16), color=(255, 0, 0))
    img_blue = Image.new("RGB", (32, 16), color=(0, 0, 255))

    def to_png(img):
        b = io.BytesIO()
        img.save(b, format="PNG")
        return b.getvalue()

    msgs_red = _vlm_messages("same prompt", to_png(img_red))
    msgs_blue = _vlm_messages("same prompt", to_png(img_blue))

    k_red = make_key(model="gemini-3-flash", messages=msgs_red, temperature=0.3, max_tokens=100)
    k_blue = make_key(model="gemini-3-flash", messages=msgs_blue, temperature=0.3, max_tokens=100)
    assert k_red != k_blue


def test_normalize_messages_handles_pydantic_like_objects():
    """The openai SDK occasionally hands around pydantic model objects
    (response.choices[0].message etc.); the normalizer must not crash on
    non-dict inputs. We simulate via a minimal mock."""

    class MockMsg:
        def __init__(self):
            self.role = "user"
            self.content = "hello"

    normalized = normalize_messages([MockMsg()])
    assert isinstance(normalized, list)
    assert normalized[0].get("role") == "user"
    assert normalized[0].get("content") == "hello"


def test_message_order_matters_for_key():
    """Two-turn conversations hash differently if turn order swaps —
    semantically they are different."""
    msgs_ab = [
        {"role": "user", "content": "A"},
        {"role": "assistant", "content": "B"},
    ]
    msgs_ba = [
        {"role": "user", "content": "B"},
        {"role": "assistant", "content": "A"},
    ]
    k_ab = make_key(model="m", messages=msgs_ab, temperature=0.0, max_tokens=10)
    k_ba = make_key(model="m", messages=msgs_ba, temperature=0.0, max_tokens=10)
    assert k_ab != k_ba
