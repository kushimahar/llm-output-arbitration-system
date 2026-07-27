from src.analytics import compute_analytics
from src.demo_cases import DEMO_CASES
from src.graph import arbitrate
from src.models import Dimension


def test_empty_results_returns_zeroed_summary():
    summary = compute_analytics([])
    assert summary.total_arbitrations == 0
    assert summary.per_dimension == {}


def test_analytics_over_all_demo_cases():
    results = [arbitrate(req) for req in DEMO_CASES.values()]
    summary = compute_analytics(results)

    assert summary.total_arbitrations == 4
    assert 0.0 <= summary.agreement_rate <= 1.0
    assert set(summary.per_dimension.keys()) == {d.value for d in Dimension}

    # the genuinely-good case has zero disagreements; the other three each
    # have at least one, so agreement_rate should reflect exactly 1/4
    assert summary.agreement_rate == 0.25

    accuracy_stats = summary.per_dimension[Dimension.ACCURACY.value]
    assert accuracy_stats.total_runs == 4
    assert accuracy_stats.issues_raised >= 1


def test_overrule_rate_is_between_zero_and_one():
    results = [arbitrate(req) for req in DEMO_CASES.values()]
    summary = compute_analytics(results)
    for stats in summary.per_dimension.values():
        assert 0.0 <= stats.overrule_rate <= 1.0
