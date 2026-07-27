"""Runs a single critic with retry + graceful degradation.

Per the build guide: if a critic's API call fails, the system should still
produce a verdict from the remaining critics, with a note that one
dimension has lower confidence -- not crash the whole arbitration.
"""
from __future__ import annotations

import time
from typing import Optional

from src.llm_providers import LLMProvider
from src.models import Critique, Dimension, Severity

MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 0.5


def run_critic(
    dimension: Dimension,
    output_text: str,
    original_prompt: Optional[str],
    context: Optional[str],
    provider: LLMProvider,
) -> Critique:
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return provider.critique(dimension, output_text, original_prompt, context)
        except Exception as exc:  # noqa: BLE001 - a failed critic degrades, it doesn't crash the run
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))

    # Exhausted retries: degrade gracefully. A neutral, low-confidence
    # critique so this dimension doesn't silently vanish from the verdict --
    # it shows up as "we couldn't get an opinion here" instead.
    return Critique(
        dimension=dimension,
        critic_model=f"{provider.name}:unavailable",
        score=3.0,
        issues=[],
        confidence=1.0,
        reasoning=f"This critic failed after {MAX_RETRIES + 1} attempt(s) and was degraded: {last_error}",
        latency_ms=0.0,
        error=str(last_error),
    )
