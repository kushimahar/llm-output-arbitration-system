"""End-to-end tests through the real LangGraph pipeline (mock providers,
no API keys needed) against the four scripted demo scenarios. These pin
down the directional story the whole project is built to demonstrate."""
from src.demo_cases import DEMO_CASES
from src.graph import arbitrate
from src.models import Dimension


def _score_for(result, dimension):
    return next(c.score for c in result.critiques if c.dimension == dimension)


def test_factually_incorrect_case_is_caught_by_accuracy_critic():
    result = arbitrate(DEMO_CASES["factually_incorrect"])
    assert _score_for(result, Dimension.ACCURACY) < 3.0
    assert len(result.verdict.confirmed_issues) >= 1
    assert any(ci.severity.value == "high" for ci in result.verdict.confirmed_issues)
    assert not result.short_circuited


def test_logically_flawed_case_is_caught_by_logic_critic():
    result = arbitrate(DEMO_CASES["logically_flawed"])
    assert _score_for(result, Dimension.LOGIC) < 4.0
    logic_critique = next(c for c in result.critiques if c.dimension == Dimension.LOGIC)
    assert any(i.severity.value == "high" for i in logic_critique.issues)
    # completeness is unaffected -- this failure is specific to reasoning,
    # not to whether the question got answered
    assert _score_for(result, Dimension.COMPLETENESS) == 5.0


def test_misses_the_point_case_is_caught_by_completeness_critic():
    result = arbitrate(DEMO_CASES["misses_the_point"])
    assert _score_for(result, Dimension.COMPLETENESS) < 5.0
    assert any(
        "support" in ci.problem.lower() or "priority" in ci.problem.lower()
        for ci in result.verdict.confirmed_issues
    )


def test_genuinely_good_case_short_circuits_with_perfect_score():
    result = arbitrate(DEMO_CASES["genuinely_good"])
    assert result.short_circuited is True
    assert result.verdict.quality_score == 10.0
    assert result.verdict.confirmed_issues == []
    assert all(c.score == 5.0 for c in result.critiques)


def test_bad_cases_score_worse_than_the_good_case():
    good = arbitrate(DEMO_CASES["genuinely_good"]).verdict.quality_score
    for key in ["factually_incorrect", "logically_flawed", "misses_the_point"]:
        bad = arbitrate(DEMO_CASES[key]).verdict.quality_score
        assert bad < good, f"{key} scored {bad}, expected < good case's {good}"


def test_all_three_critics_run_and_report_distinct_models():
    result = arbitrate(DEMO_CASES["factually_incorrect"])
    dims = {c.dimension for c in result.critiques}
    assert dims == set(Dimension)
    for c in result.critiques:
        assert c.critic_model.startswith("mock:")
        assert c.error is None


def test_result_is_persisted_with_stable_id_format():
    result = arbitrate(DEMO_CASES["genuinely_good"])
    assert result.arbitration_id.startswith("arb-")
    assert result.total_latency_ms > 0
