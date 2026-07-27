"""Meta-analysis over stored arbitrations: which critic finds the most
issues, which gets overruled most often, and how often the critics agree
vs. disagree. This is the data that tells you whether a critic is pulling
its weight or just adding noise."""
from __future__ import annotations

from collections import Counter
from typing import List

from src.models import AnalyticsSummary, ArbitrationResult, CriticAnalytics, Dimension


def compute_analytics(results: List[ArbitrationResult]) -> AnalyticsSummary:
    if not results:
        return AnalyticsSummary(
            total_arbitrations=0,
            avg_quality_score=0.0,
            short_circuit_rate=0.0,
            agreement_rate=0.0,
            avg_disagreements_per_run=0.0,
            disagreement_type_counts={},
            per_dimension={},
        )

    total = len(results)
    avg_quality = sum(r.verdict.quality_score for r in results) / total
    short_circuit_rate = sum(1 for r in results if r.short_circuited) / total
    agreement_rate = sum(1 for r in results if not r.disagreements) / total
    avg_disagreements = sum(len(r.disagreements) for r in results) / total

    disagreement_counter = Counter()
    for r in results:
        for d in r.disagreements:
            disagreement_counter[d.type.value] += 1

    per_dimension = {}
    for dim in Dimension:
        critiques = [c for r in results for c in r.critiques if c.dimension == dim]
        if not critiques:
            continue

        issues_raised = sum(len(c.issues) for c in critiques)
        confirmed = sum(
            1
            for r in results
            for ci in r.verdict.confirmed_issues
            if dim in ci.raised_by
        )
        dismissed = sum(
            1 for r in results for df in r.verdict.dismissed_flags if df.raised_by == dim
        )
        denom = confirmed + dismissed
        overrule_rate = dismissed / denom if denom else 0.0
        error_rate = sum(1 for c in critiques if c.error) / len(critiques)

        per_dimension[dim.value] = CriticAnalytics(
            dimension=dim,
            total_runs=len(critiques),
            avg_score=round(sum(c.score for c in critiques) / len(critiques), 2),
            avg_confidence=round(sum(c.confidence for c in critiques) / len(critiques), 2),
            issues_raised=issues_raised,
            issues_confirmed=confirmed,
            issues_dismissed=dismissed,
            overrule_rate=round(overrule_rate, 3),
            error_rate=round(error_rate, 3),
        )

    return AnalyticsSummary(
        total_arbitrations=total,
        avg_quality_score=round(avg_quality, 2),
        short_circuit_rate=round(short_circuit_rate, 3),
        agreement_rate=round(agreement_rate, 3),
        avg_disagreements_per_run=round(avg_disagreements, 2),
        disagreement_type_counts=dict(disagreement_counter),
        per_dimension=per_dimension,
    )
