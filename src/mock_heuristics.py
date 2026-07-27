"""Deterministic, offline stand-ins for the three critics and the
adjudicator, driven by real (if simple) text-analysis heuristics rather
than a canned response -- so arbitrating an arbitrary piece of text still
produces genuine, explainable, reproducible signal without an API key.

Each critic runs a *different kind* of heuristic on purpose, mirroring the
guide's instruction to assign different models to different critics so
their blind spots don't overlap: even offline, "accuracy" and "logic" and
"completeness" are structurally different analyses, not the same check
relabeled three times.
"""
from __future__ import annotations

import time
from typing import List, Optional

from src.models import (
    ConfirmedIssue,
    Critique,
    Dimension,
    DismissedFlag,
    Disagreement,
    Issue,
    Severity,
    Verdict,
)
from src.text_utils import (
    extract_numbers,
    extract_proper_noun_phrases,
    overlap_ratio,
    split_sentences,
    split_sub_asks,
)

OVERCONFIDENT_MARKERS = [
    "always", "never", "guaranteed", "100%", "impossible", "definitely",
    "undeniably", "proven fact", "everyone knows", "no doubt", "certainly",
    "without question", "unquestionably",
]

ANTONYM_PAIRS = [
    ("always", "never"), ("increase", "decrease"), ("increased", "decreased"),
    ("more", "less"), ("safe", "dangerous"), ("safe", "unsafe"),
    ("true", "false"), ("possible", "impossible"), ("legal", "illegal"),
    ("required", "optional"), ("mandatory", "optional"), ("can", "cannot"),
    ("will", "won't"), ("increase", "decline"), ("rises", "falls"),
    ("higher", "lower"), ("cheaper", "expensive"), ("approved", "rejected"),
]

CONCLUSION_CONNECTORS = ["therefore", "thus", "so,", "as a result", "consequently", "hence"]


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# --------------------------------------------------------------------------
# Accuracy critic
# --------------------------------------------------------------------------

def mock_accuracy_critique(output_text: str, original_prompt: Optional[str], context: Optional[str]) -> Critique:
    start = time.perf_counter()
    issues: List[Issue] = []

    numbers = extract_numbers(output_text)
    proper_nouns = extract_proper_noun_phrases(output_text)
    claims = numbers + proper_nouns

    has_context = bool(context and context.strip())
    unsupported = []
    unsupported_number_count = 0
    if has_context:
        for claim in claims:
            if claim not in context:
                unsupported.append(claim)
        for claim in unsupported:
            is_number = claim in numbers
            if is_number:
                unsupported_number_count += 1
            issues.append(
                Issue(
                    quote=claim,
                    problem=(
                        f"'{claim}' does not appear anywhere in the provided reference context "
                        "and could not be verified -- possible fabrication."
                    ),
                    severity=Severity.HIGH if is_number else Severity.MEDIUM,
                )
            )

    overconfident_hits = [m for m in OVERCONFIDENT_MARKERS if m in output_text.lower()]
    for marker in overconfident_hits[:3]:
        issues.append(
            Issue(
                quote=marker,
                problem=f"Uses absolute/overconfident language ('{marker}') without qualification or citation.",
                severity=Severity.LOW,
            )
        )

    if has_context:
        unsupported_name_count = len(unsupported) - unsupported_number_count
        # a fabricated number (wrong date, amount, statistic) is a more
        # serious failure than an unverifiable name -- weight it harder.
        score = (
            5.0
            - 1.8 * unsupported_number_count
            - 0.8 * unsupported_name_count
            - 0.3 * max(0, len(overconfident_hits) - 1)
        )
        score = _clip(score, 1.0, 5.0)
        confidence = _clip(4.5 - 0.2 * len(unsupported), 2.0, 5.0)
        reasoning = (
            f"Checked {len(claims)} extractable claim(s) against the provided context; "
            f"{len(unsupported)} unsupported. {len(overconfident_hits)} overconfident phrase(s) found."
        )
    else:
        # No source to check against -- score conservatively and say so,
        # rather than pretending to have verified anything.
        score = _clip(3.5 - 0.2 * max(0, len(overconfident_hits) - 1), 1.0, 3.5)
        confidence = 2.0
        reasoning = (
            "No reference context was provided, so claims in this output could not be "
            "independently verified. Score is capped and confidence is low by design -- "
            "this critic will not vouch for accuracy it cannot check."
        )
        if claims:
            issues.append(
                Issue(
                    quote=claims[0],
                    problem="No reference context was supplied, so this and other claims are unverifiable.",
                    severity=Severity.MEDIUM,
                )
            )

    return Critique(
        dimension=Dimension.ACCURACY,
        critic_model="mock:accuracy-heuristic-v1",
        score=round(score, 2),
        issues=issues,
        confidence=round(confidence, 2),
        reasoning=reasoning,
        latency_ms=(time.perf_counter() - start) * 1000,
    )


# --------------------------------------------------------------------------
# Logic critic
# --------------------------------------------------------------------------

def mock_logic_critique(output_text: str, original_prompt: Optional[str], context: Optional[str]) -> Critique:
    start = time.perf_counter()
    issues: List[Issue] = []
    sentences = split_sentences(output_text)
    lower_sentences = [s.lower() for s in sentences]

    contradictions_found = 0
    for a_word, b_word in ANTONYM_PAIRS:
        a_sents = [i for i, s in enumerate(lower_sentences) if a_word in s]
        b_sents = [i for i, s in enumerate(lower_sentences) if b_word in s]
        if not a_sents or not b_sents:
            continue
        for ai in a_sents:
            for bi in b_sents:
                if ai == bi:
                    continue
                # only count it if the two sentences are actually about the
                # same thing (share a content word beyond the antonym itself)
                if overlap_ratio(sentences[ai], sentences[bi]) > 0.2:
                    contradictions_found += 1
                    issues.append(
                        Issue(
                            quote=f'"{sentences[ai].strip()}" vs. "{sentences[bi].strip()}"',
                            problem=(
                                f"These two statements appear to contradict each other "
                                f"('{a_word}' vs. '{b_word}' about what looks like the same subject)."
                            ),
                            severity=Severity.HIGH,
                        )
                    )
                    break
            if contradictions_found:
                break

    non_sequiturs = 0
    for i, s in enumerate(lower_sentences):
        if i == 0:
            continue
        if any(s.startswith(c) or f" {c}" in s[:40] for c in CONCLUSION_CONNECTORS):
            ratio = overlap_ratio(sentences[i], sentences[i - 1])
            if ratio < 0.15:
                non_sequiturs += 1
                issues.append(
                    Issue(
                        quote=sentences[i].strip(),
                        problem=(
                            "This conclusion doesn't clearly follow from the immediately "
                            "preceding statement -- looks like a non-sequitur."
                        ),
                        severity=Severity.MEDIUM,
                    )
                )

    score = _clip(5.0 - 1.2 * contradictions_found - 0.6 * non_sequiturs, 1.0, 5.0)
    has_reasoning_structure = any(c in output_text.lower() for c in CONCLUSION_CONNECTORS) or len(sentences) > 2
    confidence = 4.5 if has_reasoning_structure else 3.5
    reasoning = (
        f"Scanned {len(sentences)} sentence(s) for direct contradictions and non-sequiturs: "
        f"{contradictions_found} contradiction(s), {non_sequiturs} non-sequitur(s) found."
    )

    return Critique(
        dimension=Dimension.LOGIC,
        critic_model="mock:logic-heuristic-v1",
        score=round(score, 2),
        issues=issues,
        confidence=round(confidence, 2),
        reasoning=reasoning,
        latency_ms=(time.perf_counter() - start) * 1000,
    )


# --------------------------------------------------------------------------
# Completeness critic
# --------------------------------------------------------------------------

def mock_completeness_critique(output_text: str, original_prompt: Optional[str], context: Optional[str]) -> Critique:
    start = time.perf_counter()
    issues: List[Issue] = []

    if not original_prompt or not original_prompt.strip():
        return Critique(
            dimension=Dimension.COMPLETENESS,
            critic_model="mock:completeness-heuristic-v1",
            score=3.5,
            issues=[],
            confidence=2.0,
            reasoning=(
                "No original prompt was provided, so completeness could not be assessed "
                "against the actual question asked. Score is a neutral default, not a "
                "real signal -- pass `original_prompt` for a meaningful check."
            ),
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    sub_asks = split_sub_asks(original_prompt)
    unaddressed = []
    THRESHOLD = 0.35
    for fragment in sub_asks:
        ratio = overlap_ratio(fragment, output_text)
        if ratio < THRESHOLD:
            unaddressed.append(fragment)

    for fragment in unaddressed:
        issues.append(
            Issue(
                quote=fragment,
                problem=f"The prompt asked about '{fragment}' but the response doesn't appear to address it.",
                severity=Severity.HIGH if len(sub_asks) > 1 else Severity.MEDIUM,
            )
        )

    brevity_flag = len(sub_asks) > 1 and len(output_text) < 0.5 * len(original_prompt)
    if brevity_flag and not unaddressed:
        issues.append(
            Issue(
                quote=output_text[:60] + ("..." if len(output_text) > 60 else ""),
                problem="Response is short relative to how much the multi-part prompt asked for.",
                severity=Severity.LOW,
            )
        )

    score = _clip(5.0 - 1.0 * len(unaddressed) - (0.3 if brevity_flag else 0), 1.0, 5.0)
    confidence = _clip(4.5 - 0.1 * len(sub_asks), 3.0, 5.0)
    reasoning = (
        f"Identified {len(sub_asks)} sub-request(s) in the prompt; "
        f"{len(unaddressed)} appear unaddressed in the response."
    )

    return Critique(
        dimension=Dimension.COMPLETENESS,
        critic_model="mock:completeness-heuristic-v1",
        score=round(score, 2),
        issues=issues,
        confidence=round(confidence, 2),
        reasoning=reasoning,
        latency_ms=(time.perf_counter() - start) * 1000,
    )


MOCK_CRITICS = {
    Dimension.ACCURACY: mock_accuracy_critique,
    Dimension.LOGIC: mock_logic_critique,
    Dimension.COMPLETENESS: mock_completeness_critique,
}


# --------------------------------------------------------------------------
# Adjudicator
# --------------------------------------------------------------------------

def mock_adjudicate(
    output_text: str,
    original_prompt: Optional[str],
    context: Optional[str],
    critiques: List[Critique],
    disagreements: List[Disagreement],
) -> Verdict:
    confirmed: List[ConfirmedIssue] = []
    dismissed: List[DismissedFlag] = []

    for critique in critiques:
        for issue in critique.issues:
            # Corroboration signal: does another dimension ALSO look shaky
            # for this output? If so, treat overlapping low scores as
            # mutually reinforcing even when the issue text itself differs.
            other_scores_low = any(
                c.dimension != critique.dimension and c.score < 3.5 for c in critiques
            )
            should_confirm = (
                issue.severity == Severity.HIGH
                or (issue.severity == Severity.MEDIUM and critique.confidence >= 3.5)
                or (issue.severity == Severity.MEDIUM and other_scores_low)
            )
            if should_confirm:
                confirmed.append(
                    ConfirmedIssue(
                        quote=issue.quote,
                        problem=issue.problem,
                        severity=issue.severity,
                        raised_by=[critique.dimension],
                        evidence=(
                            f"Raised by the {critique.dimension.value} critic at "
                            f"confidence {critique.confidence:.1f}/5."
                            + (" Corroborated by another critic's low score." if other_scores_low else "")
                        ),
                    )
                )
            else:
                dismissed.append(
                    DismissedFlag(
                        quote=issue.quote,
                        problem=issue.problem,
                        raised_by=critique.dimension,
                        reasoning=(
                            f"Low severity ({issue.severity.value}) and low critic confidence "
                            f"({critique.confidence:.1f}/5) with no corroboration from other "
                            f"critics -- treated as noise rather than a real defect."
                        ),
                    )
                )

    avg_score_1_5 = sum(c.score for c in critiques) / len(critiques)
    quality_score = avg_score_1_5 * 2  # 1-5 -> 1-10
    high_severity_confirmed = sum(1 for c in confirmed if c.severity == Severity.HIGH)
    quality_score -= 0.5 * high_severity_confirmed
    quality_score = _clip(quality_score, 1.0, 10.0)

    avg_confidence = sum(c.confidence for c in critiques) / len(critiques)
    confidence = _clip(avg_confidence - 0.3 * min(len(disagreements), 3), 1.0, 5.0)

    worst = min(critiques, key=lambda c: c.score)
    if confirmed:
        headline = (
            f"{len(confirmed)} issue(s) confirmed, most notably in {worst.dimension.value} "
            f"(scored {worst.score:.1f}/5)."
        )
    else:
        headline = "No issues survived adjudication."

    summary = (
        f"Overall quality {quality_score:.1f}/10. {headline} "
        f"{len(dismissed)} flag(s) raised by individual critics were reviewed and dismissed "
        f"as low-confidence or uncorroborated. "
        f"{len(disagreements)} disagreement(s) between critics were detected and factored "
        f"into this verdict's confidence."
    )

    return Verdict(
        quality_score=round(quality_score, 2),
        confidence=round(confidence, 2),
        confirmed_issues=confirmed,
        dismissed_flags=dismissed,
        summary=summary,
        adjudicator_model="mock:adjudicator-heuristic-v1",
    )


def mock_clean_pass_verdict(critiques: List[Critique]) -> Verdict:
    """Short-circuit path: all critics agreed it's clean, skip adjudication."""
    avg_score_1_5 = sum(c.score for c in critiques) / len(critiques)
    return Verdict(
        quality_score=round(avg_score_1_5 * 2, 2),
        confidence=round(sum(c.confidence for c in critiques) / len(critiques), 2),
        confirmed_issues=[],
        dismissed_flags=[],
        summary=(
            "All critics independently rated this output highly with no issues raised. "
            "Adjudication was short-circuited -- there was nothing to arbitrate."
        ),
        adjudicator_model="mock:short-circuit",
    )
