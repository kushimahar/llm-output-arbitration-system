from src.mock_heuristics import (
    mock_accuracy_critique,
    mock_adjudicate,
    mock_clean_pass_verdict,
    mock_completeness_critique,
    mock_logic_critique,
)
from src.models import Severity


def test_accuracy_flags_unsupported_numeric_claim_against_context():
    critique = mock_accuracy_critique(
        output_text="The bridge was completed in 1957.",
        original_prompt=None,
        context="The bridge was completed in 1937 after four years of construction.",
    )
    assert critique.score < 4.0
    assert any("1957" in i.quote for i in critique.issues)
    assert any(i.severity == Severity.HIGH for i in critique.issues)


def test_accuracy_supports_claim_present_in_context():
    critique = mock_accuracy_critique(
        output_text="The bridge was completed in 1937.",
        original_prompt=None,
        context="The bridge was completed in 1937 after four years of construction.",
    )
    assert critique.score == 5.0
    assert critique.issues == []


def test_accuracy_without_context_is_capped_and_low_confidence():
    critique = mock_accuracy_critique(
        output_text="The bridge was completed in 1937.", original_prompt=None, context=None
    )
    assert critique.score <= 3.5
    assert critique.confidence <= 2.5


def test_accuracy_flags_overconfident_language():
    critique = mock_accuracy_critique(
        output_text="This is always true and 100% guaranteed to never fail.",
        original_prompt=None,
        context=None,
    )
    assert len(critique.issues) >= 2


def test_logic_flags_direct_contradiction():
    critique = mock_logic_critique(
        output_text=(
            "Sales always increase in Q4 due to holiday demand. "
            "However, our Q4 sales actually decrease every year due to holiday demand."
        ),
        original_prompt=None,
        context=None,
    )
    assert critique.score < 4.0
    assert any(i.severity == Severity.HIGH for i in critique.issues)


def test_logic_clean_output_scores_high():
    critique = mock_logic_critique(
        output_text="Water boils at 100C at sea level. At altitude, pressure drops and so does the boiling point.",
        original_prompt=None,
        context=None,
    )
    assert critique.score == 5.0
    assert critique.issues == []


def test_completeness_flags_unaddressed_sub_ask():
    critique = mock_completeness_critique(
        output_text="Our Basic plan costs $10/month.",
        original_prompt="What does the Basic plan cost, and does it include priority support?",
        context=None,
    )
    assert any("priority" in i.quote.lower() or "support" in i.quote.lower() for i in critique.issues)


def test_completeness_without_prompt_is_neutral_and_low_confidence():
    critique = mock_completeness_critique(output_text="Some answer.", original_prompt=None, context=None)
    assert critique.score == 3.5
    assert critique.confidence <= 2.5
    assert critique.issues == []


def test_adjudicate_confirms_high_severity_and_dismisses_low_severity_solo_flags():
    accuracy = mock_accuracy_critique(
        output_text="Revenue hit $5,000,000 always and forever.", original_prompt=None, context="Revenue hit $1,000,000."
    )
    logic = mock_logic_critique(output_text="Revenue hit $5,000,000.", original_prompt=None, context=None)
    completeness = mock_completeness_critique(output_text="Revenue hit $5,000,000.", original_prompt=None, context=None)

    verdict = mock_adjudicate(
        "Revenue hit $5,000,000.", None, "Revenue hit $1,000,000.", [accuracy, logic, completeness], []
    )
    assert verdict.quality_score < 8.0
    assert len(verdict.confirmed_issues) >= 1
    assert any(ci.severity == Severity.HIGH for ci in verdict.confirmed_issues)


def test_clean_pass_verdict_has_no_issues():
    from src.models import Critique, Dimension

    critiques = [
        Critique(dimension=d, critic_model="mock:test", score=5.0, issues=[], confidence=5.0)
        for d in Dimension
    ]
    verdict = mock_clean_pass_verdict(critiques)
    assert verdict.quality_score == 10.0
    assert verdict.confirmed_issues == []
    assert verdict.adjudicator_model == "mock:short-circuit"
