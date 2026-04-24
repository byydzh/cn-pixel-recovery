"""Recover pixelated Chinese text via visual fingerprint lattice + LLM semantic proposal."""

from .pipeline import RecoveryResult, recover_text

__all__ = ["RecoveryResult", "recover_text"]
