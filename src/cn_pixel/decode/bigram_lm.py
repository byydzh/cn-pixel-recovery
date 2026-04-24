"""Character bigram language model for Viterbi decoding.

Provides transition log-probabilities for Chinese character sequences.
Built from corpus text with Laplace smoothing.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


class BigramLM:
    """Character-level bigram language model with Laplace smoothing.

    Provides log P(c2 | c1) for any character pair.
    Uses Laplace (add-alpha) smoothing for unseen bigrams.
    """

    def __init__(
        self,
        bigram_counts: dict[str, dict[str, int]],
        unigram_counts: dict[str, int],
        vocab_size: int,
        alpha: float = 1.0,
    ):
        self._bigram = bigram_counts      # {c1: {c2: count}}
        self._unigram = unigram_counts    # {c: count}
        self._vocab_size = vocab_size
        self._alpha = alpha
        # Precompute denominators for each c1
        self._denom = {
            c1: sum(c2_counts.values()) + alpha * vocab_size
            for c1, c2_counts in bigram_counts.items()
        }
        self._default_denom = alpha * vocab_size

    def log_prob(self, c1: str, c2: str) -> float:
        """Log probability of c2 following c1: log P(c2 | c1)."""
        count = self._bigram.get(c1, {}).get(c2, 0)
        denom = self._denom.get(c1, self._default_denom)
        return math.log((count + self._alpha) / denom)

    def log_prob_start(self, c: str) -> float:
        """Log probability of c being the first character: log P(c)."""
        total = sum(self._unigram.values())
        count = self._unigram.get(c, 0)
        return math.log((count + self._alpha) / (total + self._alpha * self._vocab_size))

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @classmethod
    def build_from_texts(cls, texts: Iterable[str], alpha: float = 1.0) -> BigramLM:
        """Build bigram model from an iterable of text strings."""
        bigram_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        unigram_counts: dict[str, int] = defaultdict(int)
        vocab: set[str] = set()

        for text in texts:
            for c in text:
                unigram_counts[c] += 1
                vocab.add(c)
            for i in range(len(text) - 1):
                bigram_counts[text[i]][text[i + 1]] += 1

        # Convert defaultdicts to regular dicts for serialization
        bigram_regular = {c1: dict(c2s) for c1, c2s in bigram_counts.items()}
        unigram_regular = dict(unigram_counts)

        return cls(bigram_regular, unigram_regular, len(vocab), alpha)

    @classmethod
    def build_from_jsonl_dir(
        cls,
        data_dir: str | Path,
        alpha: float = 1.0,
        text_keys: tuple[str, ...] = ("text", "content", "comment"),
    ) -> BigramLM:
        """Build from all .jsonl files recursively under data_dir.

        Extracts text from fields specified by text_keys.
        """
        data_dir = Path(data_dir)
        texts: list[str] = []
        for p in sorted(data_dir.rglob("*.jsonl")):
            try:
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        d = json.loads(line)
                        for key in text_keys:
                            t = d.get(key, "")
                            if t and len(t) > 2:
                                texts.append(t)
            except Exception:
                # T78: one-shot corpus load, worth surfacing. Corrupt/
                # unreadable jsonl shouldn't abort the whole corpus build,
                # but the warning helps diagnose why a prior looks thin.
                logger.warning(
                    "T78: failed to read corpus file %s; skipping",
                    p,
                    exc_info=True,
                )
                continue
        return cls.build_from_texts(texts, alpha)

    def save(self, path: str | Path) -> None:
        """Save model to JSON file."""
        data = {
            "bigram": self._bigram,
            "unigram": self._unigram,
            "vocab_size": self._vocab_size,
            "alpha": self._alpha,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> BigramLM:
        """Load model from JSON file."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            bigram_counts=data["bigram"],
            unigram_counts=data["unigram"],
            vocab_size=data["vocab_size"],
            alpha=data.get("alpha", 1.0),
        )
