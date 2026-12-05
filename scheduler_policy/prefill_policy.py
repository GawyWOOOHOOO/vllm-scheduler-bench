# SPDX-License-Identifier: Apache-2.0
"""Experimental cap on uncached tokens for newly admitted prompt prefills.

This is intentionally independent of CUDA and vLLM imports. Existing partial
prefills and decode work retain upstream scheduling. Aging removes only this
policy's throttle; KV capacity, sequence limits, and FIFO still apply.
"""

import math
import os
from dataclasses import dataclass
from typing import Mapping, Optional


@dataclass(frozen=True)
class NewPrefillPolicy:
    mode: str = "default"
    static_tokens: int = 256
    max_tokens: int = 1024
    min_tokens: int = 64
    tokens_per_decode: int = 32
    max_wait_ms: float = 500.0

    def __post_init__(self) -> None:
        if self.mode not in ("default", "static", "adaptive"):
            raise ValueError("VLLM_NEW_PREFILL_MODE must be default, static or adaptive")
        if min(self.static_tokens, self.max_tokens, self.min_tokens) <= 0:
            raise ValueError("prefill token caps must be positive")
        if self.min_tokens > self.max_tokens or self.tokens_per_decode < 0:
            raise ValueError("invalid adaptive prefill cap range or slope")
        if not math.isfinite(self.max_wait_ms) or self.max_wait_ms < 0:
            raise ValueError("max_wait_ms must be finite and nonnegative")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "NewPrefillPolicy":
        env = os.environ if env is None else env
        prefix = "VLLM_NEW_PREFILL_"
        return cls(
            mode=env.get(prefix + "MODE", "default"),
            static_tokens=int(env.get(prefix + "STATIC_TOKENS", "256")),
            max_tokens=int(env.get(prefix + "MAX_TOKENS", "1024")),
            min_tokens=int(env.get(prefix + "MIN_TOKENS", "64")),
            tokens_per_decode=int(env.get(prefix + "TOKENS_PER_DECODE", "32")),
            max_wait_ms=float(env.get(prefix + "MAX_WAIT_MS", "500")),
        )

    def cap(self, available: int, decode_count: int,
            oldest_wait_ms: float) -> int:
        """Return a nonnegative cap that never exceeds the upstream budget."""
        if available < 0 or decode_count < 0:
            raise ValueError("available tokens and decode count must be nonnegative")
        if self.mode == "default":
            return available
        if self.mode == "static":
            return min(available, self.static_tokens)
        if self.max_wait_ms > 0 and oldest_wait_ms >= self.max_wait_ms:
            return available
        target = max(self.min_tokens,
                     self.max_tokens - decode_count * self.tokens_per_decode)
        return min(available, target)
