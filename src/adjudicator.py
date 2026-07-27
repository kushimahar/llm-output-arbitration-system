"""Runs the adjudicator with a safety-net fallback to the offline heuristic.

If the configured adjudicator provider is a real LLM and its call fails
(rate limit, timeout, malformed response after instructor's retries), the
run still needs to produce *a* verdict -- so it degrades to the
deterministic mock adjudicator rather than losing the whole arbitration.
"""
from __future__ import annotations

from typing import List, Optional

from src.llm_providers import LLMProvider
from src.mock_heuristics import mock_adjudicate, mock_clean_pass_verdict
from src.models import Critique, Disagreement, Severity, Verdict

CLEAN_SCORE_THRESHOLD = 4.5


def is_unanimous_clean_pass(critiques: List[Critique]) -> bool:
    """Short-circuit condition: every critic scored highly and raised
    nothing above LOW severity -- there's nothing to arbitrate."""
    if any(c.score < CLEAN_SCORE_THRESHOLD for c in critiques):
        return False
    for c in critiques:
        if any(i.severity != Severity.LOW for i in c.issues):
            return False
    return True


def run_adjudicator(
    output_text: str,
    original_prompt: Optional[str],
    context: Optional[str],
    critiques: List[Critique],
    disagreements: List[Disagreement],
    provider: LLMProvider,
) -> Verdict:
    if is_unanimous_clean_pass(critiques):
        return mock_clean_pass_verdict(critiques)

    try:
        return provider.adjudicate(output_text, original_prompt, context, critiques, disagreements)
    except Exception as exc:  # noqa: BLE001
        verdict = mock_adjudicate(output_text, original_prompt, context, critiques, disagreements)
        verdict.summary = (
            f"[Adjudicator LLM call failed ({exc}); fell back to the deterministic heuristic "
            f"adjudicator so this arbitration still completes.] " + verdict.summary
        )
        return verdict
