"""Pluggable LLM proposer with OpenAI-compatible API.

Wraps the standard ``openai`` Python SDK so that switching models only
requires changing :class:`ProposerConfig` — no decode/scoring code changes.

Supports local servers (LM Studio, vLLM), Poe API, OpenAI, and any other
OpenAI-compatible endpoint.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ProposerConfig:
    """Everything needed to connect to an OpenAI-compatible LLM endpoint."""

    api_base: str  # e.g. "http://127.0.0.1:8000/v1" or "https://api.poe.com/v1"
    model: str  # e.g. "Qwen/Qwen3.5-9B" or "gemini-3-flash"
    api_key: str | None = None
    proxy_url: str | None = None  # HTTP proxy for regions that need it
    max_tokens_per_call: int = 200
    temperature: float = 0.7


# ---------------------------------------------------------------------------
# Proposer
# ---------------------------------------------------------------------------


@dataclass
class ProposalResult:
    """Return value of :meth:`Proposer.propose`."""

    text: str  # cleaned response text (think tags stripped)
    token_usage: int  # total tokens for this call


class Proposer:
    """Stateless OpenAI-compatible LLM proposer with cumulative token tracking.

    Usage::

        cfg = ProposerConfig(api_base="https://api.poe.com/v1",
                             model="gemini-3-flash", api_key="...")
        proposer = Proposer(cfg)
        result = proposer.propose("你的 prompt")
        print(result.text, result.token_usage)
        print(proposer.token_usage())
    """

    def __init__(self, config: ProposerConfig) -> None:
        self.config = config
        self._cumulative_tokens: int = 0
        self._cumulative_calls: int = 0
        self._client = self._build_client(config)

    # -- public API ---------------------------------------------------------

    def propose(self, prompt: str) -> ProposalResult:
        """Send a single prompt to the LLM and return cleaned text + token count."""
        # Route through the cache choke-point (Phase 10 T-A-INFRA). When no
        # cache is active or mode=off, this is a straight passthrough to
        # ``self._client.chat.completions.create``. In record/replay modes
        # it enables same-state control runs.
        from cn_pixel.lm.call_cache import cached_chat_completions_create

        response = cached_chat_completions_create(
            self._client,
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens_per_call,
        )

        raw_content = response.choices[0].message.content or ""
        text = _strip_think_tags(raw_content)

        tokens = 0
        if response.usage:
            tokens = response.usage.total_tokens or 0

        self._cumulative_tokens += tokens
        self._cumulative_calls += 1

        return ProposalResult(text=text, token_usage=tokens)

    def token_usage(self) -> dict[str, int]:
        """Return cumulative token statistics across all calls."""
        return {
            "total_tokens": self._cumulative_tokens,
            "total_calls": self._cumulative_calls,
        }

    def reset_usage(self) -> None:
        """Reset cumulative counters."""
        self._cumulative_tokens = 0
        self._cumulative_calls = 0

    # -- construction helpers -----------------------------------------------

    @staticmethod
    def _build_client(config: ProposerConfig) -> Any:
        """Create an ``openai.OpenAI`` client with optional proxy."""
        import openai

        # Normalize base URL: ensure it ends with /v1
        base = config.api_base.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"

        kwargs: dict[str, Any] = {
            "base_url": base,
            "api_key": config.api_key or "no-key",
        }

        if config.proxy_url:
            import httpx

            kwargs["http_client"] = httpx.Client(
                proxy=config.proxy_url,
                timeout=httpx.Timeout(60.0, connect=10.0),
            )

        return openai.OpenAI(**kwargs)

    @classmethod
    def from_lm_client(
        cls,
        lm_client: Any,
        model: str,
        max_tokens: int = 200,
        temperature: float = 0.7,
    ) -> "Proposer":
        """Create a Proposer from an existing LMStudioClient for backward compat."""
        config = ProposerConfig(
            api_base=lm_client.base_url,
            model=model,
            api_key=getattr(lm_client, "api_key", None),
            proxy_url=getattr(lm_client, "proxy_url", None),
            max_tokens_per_call=max_tokens,
            temperature=temperature,
        )
        return cls(config)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks from reasoning models."""
    return re.sub(r"<think>.*?(</think>\s*|$)", "", text, flags=re.DOTALL).strip()
