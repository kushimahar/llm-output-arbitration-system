"""Compares the three critiques and flags where the critics disagree.

Per the build guide: disagreements are the interesting cases. Three
patterns are flagged:
  - score_spread:   raw dimension scores diverge widely (>=2 pts on a 1-5 scale)
  - issue_dispute:  one critic raised a real issue, another found nothing at all
  - severity_gap:   critics that both found problems disagree sharply on how
                     bad the worst one is
"""
from __future__ import annotations

from itertools import combinations
from typing import List

from src.models import Critique, Disagreement, DisagreementType, Severity

SCORE_SPREAD_THRESHOLD = 2.0
_SEVERITY_RANK = {Severity.LOW: 1, Severity.MEDIUM: 3, Severity.HIGH: 5}
SEVERITY_GAP_THRESHOLD = 2  # rank points, on the same 1-5-ish scale as the guide's example


def detect_disagreements(critiques: List[Critique]) -> List[Disagreement]:
    disagreements: List[Disagreement] = []

    scores = [(c.dimension, c.score) for c in critiques]
    max_dim, max_score = max(scores, key=lambda x: x[1])
    min_dim, min_score = min(scores, key=lambda x: x[1])
    if max_score - min_score >= SCORE_SPREAD_THRESHOLD:
        disagreements.append(
            Disagreement(
                type=DisagreementType.SCORE_SPREAD,
                dimensions_involved=[max_dim, min_dim],
                description=(
                    f"{max_dim.value} scored this {max_score:.1f}/5 while {min_dim.value} scored "
                    f"it {min_score:.1f}/5 -- a {max_score - min_score:.1f}-point spread."
                ),
            )
        )

    for a, b in combinations(critiques, 2):
        a_has_issues = len(a.issues) > 0
        b_has_issues = len(b.issues) > 0
        if a_has_issues != b_has_issues:
            with_issues, without_issues = (a, b) if a_has_issues else (b, a)
            notable = [i for i in with_issues.issues if i.severity != Severity.LOW]
            if notable or with_issues.issues:
                disagreements.append(
                    Disagreement(
                        type=DisagreementType.ISSUE_DISPUTE,
                        dimensions_involved=[with_issues.dimension, without_issues.dimension],
                        description=(
                            f"{with_issues.dimension.value} raised {len(with_issues.issues)} issue(s) "
                            f"(e.g. \"{with_issues.issues[0].problem}\") that {without_issues.dimension.value} "
                            f"did not flag at all."
                        ),
                    )
                )

        if a.issues and b.issues:
            a_worst = max(_SEVERITY_RANK[i.severity] for i in a.issues)
            b_worst = max(_SEVERITY_RANK[i.severity] for i in b.issues)
            if abs(a_worst - b_worst) >= SEVERITY_GAP_THRESHOLD:
                worse, milder = (a, b) if a_worst > b_worst else (b, a)
                disagreements.append(
                    Disagreement(
                        type=DisagreementType.SEVERITY_GAP,
                        dimensions_involved=[worse.dimension, milder.dimension],
                        description=(
                            f"{worse.dimension.value}'s most severe finding is high-severity, while "
                            f"{milder.dimension.value}'s worst finding is comparatively minor -- "
                            f"they disagree on how serious this output's problems are."
                        ),
                    )
                )

    return disagreements
