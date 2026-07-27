from src.adjudicator import is_unanimous_clean_pass, run_adjudicator
from src.llm_providers import MockLLMProvider
from src.models import Critique, Dimension, Issue, Severity


def _clean_critique(dim):
    return Critique(dimension=dim, critic_model="mock:test", score=5.0, issues=[], confidence=5.0)


def test_is_unanimous_clean_pass_true_when_all_high_and_no_issues():
    critiques = [_clean_critique(d) for d in Dimension]
    assert is_unanimous_clean_pass(critiques) is True


def test_is_unanimous_clean_pass_false_if_any_score_low():
    critiques = [_clean_critique(d) for d in Dimension]
    critiques[0].score = 3.0
    assert is_unanimous_clean_pass(critiques) is False


def test_is_unanimous_clean_pass_false_if_medium_severity_issue_present():
    critiques = [_clean_critique(d) for d in Dimension]
    critiques[0].issues = [Issue(quote="x", problem="y", severity=Severity.MEDIUM)]
    assert is_unanimous_clean_pass(critiques) is False


def test_is_unanimous_clean_pass_true_with_only_low_severity_issue():
    critiques = [_clean_critique(d) for d in Dimension]
    critiques[0].issues = [Issue(quote="x", problem="y", severity=Severity.LOW)]
    assert is_unanimous_clean_pass(critiques) is True


def test_run_adjudicator_short_circuits_for_clean_pass():
    critiques = [_clean_critique(d) for d in Dimension]
    verdict = run_adjudicator("output", None, None, critiques, [], MockLLMProvider())
    assert verdict.adjudicator_model == "mock:short-circuit"
    assert verdict.quality_score == 10.0


def test_run_adjudicator_falls_back_to_heuristic_when_provider_raises():
    class ExplodingProvider:
        name = "exploding"

        def adjudicate(self, *args, **kwargs):
            raise RuntimeError("simulated API failure")

    critiques = [_clean_critique(d) for d in Dimension]
    critiques[0].score = 2.0  # forces past the clean-pass short-circuit
    verdict = run_adjudicator("output", None, None, critiques, [], ExplodingProvider())
    assert "fell back" in verdict.summary
    assert verdict.quality_score >= 1.0
