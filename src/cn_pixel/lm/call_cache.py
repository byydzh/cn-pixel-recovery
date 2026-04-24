"""Record / replay cache for LLM + VLM ``chat.completions.create`` calls.

Rationale (Phase 10 T-A-INFRA)
------------------------------
Every run of the pipeline hits a stochastic cloud endpoint (Poe
``gemini-3-flash``) for:

* semantic-type analysis (``semantic_analyzer.analyze_context``)
* L1 CJK candidate propose (``span_decoder._call_llm_propose``)
* evaluation / rate-and-propose (``span_decoder._call_llm``)
* VLM OCR (``scripts/eval_wechat_pipeline.vlm_ocr``)

Because the endpoint is non-deterministic across calls, any source-level
fix / control comparison is dominated by candidate-pool drift, not the
change under test (see ``memory/feedback_pipeline_nondeterminism``).

This module provides a single choke-point at the ``client.chat.completions
.create(...)`` call so we can:

1. **record** mode — call the real endpoint, capture the response, and
   append it to a per-run jsonl file.
2. **replay** mode — load the jsonl into a dict keyed by a stable hash of
   the request kwargs, and return the captured response without any
   network I/O. Missing keys fail fast by default.
3. **off** mode — passthrough; the cache module is a no-op.

Scheme: **HTTP-layer** interception. All four call sites funnel through
``client.chat.completions.create``; replacing that single function keeps
the patch small and covers LLM + VLM + legacy paths uniformly.

Key design
----------
The cache key is ``sha256`` over a canonical JSON dump of::

    {
        "model": str,
        "temperature": float,
        "max_tokens": int | None,
        "messages": <normalized>,
    }

Message normalization preserves the base64 image bytes embedded in
``image_url.url`` — so identical image pixels hash to identical keys
regardless of the *file path* they came from (key property for VLM
replay). ``json.dumps(..., sort_keys=True, ensure_ascii=False)`` gives a
stable byte stream across Python runs.

Storage format
--------------
``results/phase7_wechat/cache/<run_id>.jsonl`` — one JSON line per call::

    {
        "key": "<sha256 hex>",
        "response": {"content": "...", "total_tokens": 123},
        "meta": {
            "model": "gemini-3-flash",
            "temperature": 0.7,
            "max_tokens": 400,
            "message_digest": "...",   # short hash, for grep-level debugging
            "timestamp": "2026-04-20T12:34:56Z",
        },
    }

Schema is **additive**: replay only reads ``key`` + ``response`` so
record files remain readable after adding meta fields.

Scope notes
-----------
* No TTL / LRU. A cache file belongs to one run and is treated as
  immutable on replay.
* Record mode does **not** short-circuit duplicate keys — every call
  still hits the network. We only write; we never read-back during
  record. This keeps record mode identical to ``off`` in behavior.
* On duplicate keys within the replay file (e.g. two identical prompts
  in one run) we deterministically pop entries in FIFO order so replay
  reproduces any call-order-dependent drift in the original run. If the
  file has N entries for a key, we return them in record order and then
  fail on the (N+1)th lookup.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any


logger = logging.getLogger(__name__)


__all__ = [
    "CallCache",
    "CacheMiss",
    "make_key",
    "normalize_messages",
    "cached_chat_completions_create",
    "set_active_cache",
    "get_active_cache",
    "clear_active_cache",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CacheMiss(RuntimeError):
    """Raised in ``replay`` mode when a request key has no cached entry."""


# ---------------------------------------------------------------------------
# Key derivation
# ---------------------------------------------------------------------------


def normalize_messages(messages: Any) -> Any:
    """Return a JSON-safe, canonical form of the ``messages`` argument.

    ``openai`` SDK accepts both plain dicts and its own typed objects.
    This walker recursively coerces everything into primitives and
    preserves nested content-part structure (text + image_url) so that
    identical inputs hash identically. Base64 image payloads in
    ``image_url.url`` pass through untouched — that's the whole point;
    pixel content is part of the key.
    """
    if isinstance(messages, list):
        return [normalize_messages(m) for m in messages]
    if isinstance(messages, tuple):
        return [normalize_messages(m) for m in messages]
    if isinstance(messages, dict):
        return {str(k): normalize_messages(v) for k, v in messages.items()}
    if hasattr(messages, "model_dump"):
        # pydantic BaseModel (openai typed params object)
        try:
            return normalize_messages(messages.model_dump())
        except Exception:
            pass
    if hasattr(messages, "__dict__"):
        try:
            return normalize_messages(vars(messages))
        except Exception:
            pass
    if isinstance(messages, (str, int, float, bool)) or messages is None:
        return messages
    return str(messages)


def make_key(
    *,
    model: str,
    messages: Any,
    temperature: float | None,
    max_tokens: int | None,
) -> str:
    """Compute the stable ``sha256`` hash used as cache key.

    Only the four fields listed in the signature participate. Other
    OpenAI params (e.g. ``top_p`` / ``stop``) are not set by the pipeline
    so they would collapse to ``None`` and not discriminate — we exclude
    them from the canonical form to avoid breaking old caches if a new
    field is added with a default later (additive compatibility).
    """
    canonical = {
        "model": str(model),
        "temperature": float(temperature) if temperature is not None else None,
        "max_tokens": int(max_tokens) if max_tokens is not None else None,
        "messages": normalize_messages(messages),
    }
    payload = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _short_message_digest(messages: Any) -> str:
    """A short content digest used for human-readable grepping in logs."""
    payload = json.dumps(normalize_messages(messages), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Captured response envelope
# ---------------------------------------------------------------------------


def _extract_captured_response(response: Any) -> dict[str, Any]:
    """Pull out the fields used downstream so we don't need to serialize
    the full opaque OpenAI response object."""
    content = ""
    try:
        msg = response.choices[0].message
        raw = getattr(msg, "content", "")
        content = "" if raw is None else str(raw)
    except Exception:
        logger.warning("call_cache: failed to extract content", exc_info=True)
    total_tokens = 0
    usage = getattr(response, "usage", None)
    if usage is not None:
        try:
            total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        except Exception:
            total_tokens = 0
    finish_reason = None
    try:
        finish_reason = response.choices[0].finish_reason
    except Exception:
        pass
    return {
        "content": content,
        "total_tokens": total_tokens,
        "finish_reason": finish_reason,
    }


def _build_replay_response(record: dict[str, Any]) -> SimpleNamespace:
    """Reconstruct a minimal stand-in that matches the attribute access
    pattern used by the decoder: ``resp.choices[0].message.content`` and
    ``resp.usage.total_tokens``."""
    content = record.get("content", "")
    total_tokens = int(record.get("total_tokens", 0) or 0)
    finish_reason = record.get("finish_reason")
    message = SimpleNamespace(content=content, role="assistant")
    choice = SimpleNamespace(message=message, finish_reason=finish_reason, index=0)
    usage = SimpleNamespace(
        total_tokens=total_tokens,
        prompt_tokens=0,
        completion_tokens=total_tokens,
    )
    return SimpleNamespace(
        choices=[choice],
        usage=usage,
        model="replay",
        id="replay",
    )


# ---------------------------------------------------------------------------
# CallCache
# ---------------------------------------------------------------------------


@dataclass
class CallCache:
    """Thread-safe record / replay cache.

    ``mode`` is one of ``"off"``, ``"record"``, or ``"replay"``.
    """

    mode: str = "off"
    path: Path | None = None
    fail_on_miss: bool = True

    # Internal state ------------------------------------------------------
    _replay_buckets: dict[str, deque] = field(default_factory=dict)
    _record_lock: threading.Lock = field(default_factory=threading.Lock)
    _n_hits: int = 0
    _n_misses: int = 0
    _n_records: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("off", "record", "replay"):
            raise ValueError(
                f"CallCache.mode must be off/record/replay, got {self.mode!r}"
            )
        if self.mode in ("record", "replay") and self.path is None:
            raise ValueError("CallCache requires 'path' in record/replay mode")
        if self.mode == "record":
            assert self.path is not None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Truncate any pre-existing file so record mode is repeatable.
            # (Appending would mix old + new responses and corrupt keys.)
            self.path.write_text("", encoding="utf-8")
        if self.mode == "replay":
            self._load_replay_file()

    # --------------------------------------------------------------- I/O

    def _load_replay_file(self) -> None:
        assert self.path is not None
        if not self.path.exists():
            raise FileNotFoundError(
                f"CallCache replay file not found: {self.path}"
            )
        with open(self.path, encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning(
                        "CallCache: skipping malformed line %d in %s",
                        line_num,
                        self.path,
                    )
                    continue
                key = entry.get("key")
                response = entry.get("response")
                if not key or response is None:
                    continue
                self._replay_buckets.setdefault(key, deque()).append(response)

        total = sum(len(q) for q in self._replay_buckets.values())
        logger.info(
            "CallCache: loaded %d responses (%d unique keys) from %s",
            total,
            len(self._replay_buckets),
            self.path,
        )

    def _append_record(
        self,
        *,
        key: str,
        response_dict: dict[str, Any],
        meta: dict[str, Any],
    ) -> None:
        assert self.path is not None
        entry = {
            "key": key,
            "response": response_dict,
            "meta": meta,
        }
        serialized = json.dumps(entry, ensure_ascii=False)
        with self._record_lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(serialized + "\n")
            self._n_records += 1

    # ----------------------------------------------------------- Interface

    def intercept(
        self,
        *,
        client: Any,
        model: str,
        messages: Any,
        temperature: float | None,
        max_tokens: int | None,
        **extra: Any,
    ) -> Any:
        """The main entry point. Returns a response that matches the
        ``openai.OpenAI.chat.completions.create`` API surface used by the
        pipeline."""
        key = make_key(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        if self.mode == "replay":
            bucket = self._replay_buckets.get(key)
            if not bucket:
                with self._record_lock:
                    self._n_misses += 1
                if self.fail_on_miss:
                    raise CacheMiss(
                        f"CallCache replay miss: key={key[:16]}... "
                        f"model={model} msg_digest={_short_message_digest(messages)} "
                        f"max_tokens={max_tokens}. "
                        f"Run record mode first against the same source state."
                    )
                logger.warning(
                    "CallCache replay miss (non-fatal): key=%s — falling back to live call",
                    key[:16],
                )
                return self._live_call(
                    client=client,
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **extra,
                )
            response_dict = bucket.popleft()
            with self._record_lock:
                self._n_hits += 1
            return _build_replay_response(response_dict)

        # record or off: make the real call.
        response = self._live_call(
            client=client,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **extra,
        )

        if self.mode == "record":
            response_dict = _extract_captured_response(response)
            meta = {
                "model": str(model),
                "temperature": (
                    float(temperature) if temperature is not None else None
                ),
                "max_tokens": int(max_tokens) if max_tokens is not None else None,
                "message_digest": _short_message_digest(messages),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self._append_record(key=key, response_dict=response_dict, meta=meta)

        return response

    @staticmethod
    def _live_call(
        *,
        client: Any,
        model: str,
        messages: Any,
        temperature: float | None,
        max_tokens: int | None,
        **extra: Any,
    ) -> Any:
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        kwargs.update(extra)
        return client.chat.completions.create(**kwargs)

    # ------------------------------------------------------------- Stats

    def stats(self) -> dict[str, int]:
        return {
            "mode_hits": self._n_hits,
            "mode_misses": self._n_misses,
            "records_written": self._n_records,
        }


# ---------------------------------------------------------------------------
# Module-level active cache
# ---------------------------------------------------------------------------

_ACTIVE_CACHE: CallCache | None = None
_ACTIVE_LOCK = threading.Lock()


def set_active_cache(cache: CallCache | None) -> None:
    """Install (or clear) the globally-active cache used by
    ``cached_chat_completions_create``. ``None`` disables interception."""
    global _ACTIVE_CACHE
    with _ACTIVE_LOCK:
        _ACTIVE_CACHE = cache


def get_active_cache() -> CallCache | None:
    with _ACTIVE_LOCK:
        return _ACTIVE_CACHE


def clear_active_cache() -> None:
    set_active_cache(None)


# ---------------------------------------------------------------------------
# The public choke-point called from every LLM / VLM call site
# ---------------------------------------------------------------------------


def cached_chat_completions_create(
    client: Any,
    *,
    model: str,
    messages: Any,
    temperature: float | None = None,
    max_tokens: int | None = None,
    **extra: Any,
) -> Any:
    """Drop-in wrapper for ``client.chat.completions.create`` that
    transparently routes through the active cache.

    Behavior
    --------
    * If ``get_active_cache()`` returns ``None`` or the cache is in
      ``off`` mode, this is a straight passthrough.
    * Otherwise, ``CallCache.intercept`` handles record / replay
      according to the cache's mode.

    All four pipeline call sites (semantic analyzer proposer, L1 propose
    direct client call, legacy ``lm_client.chat`` path via adapter, and
    VLM OCR) should invoke this helper instead of hitting
    ``client.chat.completions.create`` directly.
    """
    cache = get_active_cache()
    if cache is None or cache.mode == "off":
        return CallCache._live_call(
            client=client,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **extra,
        )
    return cache.intercept(
        client=client,
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        **extra,
    )
