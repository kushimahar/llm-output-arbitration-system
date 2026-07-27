"""Typed data contracts shared across the arbitration pipeline.

Every component -- critics, the disagreement detector, the adjudicator, the
graph, storage, the API, and the Streamlit UI -- speaks these Pydantic
models instead of passing dicts around.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Dimension(str, Enum):
    ACCURACY = "accuracy"
    LOGIC = "logic"
    COMPLETENESS = "completeness"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# --------------------------------------------------------------------------
# Critic output
# --------------------------------------------------------------------------

class Issue(BaseModel):
    quote: str = Field(description="The exact span from the output this issue refers to")
    problem: str = Field(description="What's wrong with it")
    severity: Severity


class Critique(BaseModel):
    dimension: Dimension
    critic_model: str  # e.g. "openai:gpt-4o-mini" or "mock:accuracy-heuristic-v1"
    score: float = Field(ge=1, le=5)
    issues: List[Issue] = Field(default_factory=list)
    confidence: float = Field(ge=1, le=5, description="Critic's confidence in its own assessment")
    reasoning: str = ""
    latency_ms: float = 0.0
    error: Optional[str] = None  # set if this critic's call failed and was gracefully degraded


# --------------------------------------------------------------------------
# Disagreement detection
# --------------------------------------------------------------------------

class DisagreementType(str, Enum):
    ISSUE_DISPUTE = "issue_dispute"          # one critic flagged something, others didn't
    SEVERITY_GAP = "severity_gap"            # severities differ meaningfully on overlapping issues
    SCORE_SPREAD = "score_spread"            # raw dimension scores diverge widely


class Disagreement(BaseModel):
    type: DisagreementType
    dimensions_involved: List[Dimension]
    description: str


# --------------------------------------------------------------------------
# Adjudication
# --------------------------------------------------------------------------

class ConfirmedIssue(BaseModel):
    quote: str
    problem: str
    severity: Severity
    raised_by: List[Dimension]
    evidence: str = ""


class DismissedFlag(BaseModel):
    quote: str
    problem: str
    raised_by: Dimension
    reasoning: str = Field(description="Why the adjudicator overruled this")


class Verdict(BaseModel):
    quality_score: float = Field(ge=1, le=10)
    confidence: float = Field(ge=1, le=5)
    confirmed_issues: List[ConfirmedIssue] = Field(default_factory=list)
    dismissed_flags: List[DismissedFlag] = Field(default_factory=list)
    summary: str
    adjudicator_model: str = ""


# --------------------------------------------------------------------------
# Top-level request / result
# --------------------------------------------------------------------------

class ArbitrationRequest(BaseModel):
    output_text: str = Field(description="The LLM-generated output being evaluated")
    original_prompt: Optional[str] = Field(
        default=None, description="The prompt/question the output is answering, if known"
    )
    context: Optional[str] = Field(
        default=None,
        description="Reference material the output should be grounded in (source docs, "
        "retrieved context, etc.) -- used by the accuracy critic to verify claims",
    )
    label: Optional[str] = Field(default=None, description="Optional human label, e.g. for demo cases")


class ArbitrationResult(BaseModel):
    arbitration_id: str
    timestamp: datetime
    request: ArbitrationRequest
    critiques: List[Critique]
    disagreements: List[Disagreement]
    verdict: Verdict
    total_latency_ms: float
    short_circuited: bool = Field(
        default=False, description="True if all critics agreed it was clean and the adjudicator was skipped"
    )


class CriticAnalytics(BaseModel):
    dimension: Dimension
    total_runs: int
    avg_score: float
    avg_confidence: float
    issues_raised: int
    issues_confirmed: int
    issues_dismissed: int
    overrule_rate: float  # issues_dismissed / (issues_confirmed + issues_dismissed)
    error_rate: float


class AnalyticsSummary(BaseModel):
    total_arbitrations: int
    avg_quality_score: float
    short_circuit_rate: float
    agreement_rate: float  # fraction of runs with zero detected disagreements
    avg_disagreements_per_run: float
    disagreement_type_counts: Dict[str, int]
    per_dimension: Dict[str, CriticAnalytics]
