from src.disagreement import detect_disagreements
from src.models import Critique, Dimension, DisagreementType, Issue, Severity


def _critique(dim, score, issues=None, confidence=4.0):
    return Critique(
        dimension=dim, critic_model="mock:test", score=score, issues=issues or [], confidence=confidence
    )


def test_no_disagreement_when_all_critics_agree():
    critiques = [
        _critique(Dimension.ACCURACY, 5.0),
        _critique(Dimension.LOGIC, 4.8),
        _critique(Dimension.COMPLETENESS, 5.0),
    ]
    assert detect_disagreements(critiques) == []


def test_score_spread_detected_above_threshold():
    critiques = [
        _critique(Dimension.ACCURACY, 5.0),
        _critique(Dimension.LOGIC, 2.5),
        _critique(Dimension.COMPLETENESS, 5.0),
    ]
    disagreements = detect_disagreements(critiques)
    assert any(d.type == DisagreementType.SCORE_SPREAD for d in disagreements)


def test_score_spread_not_flagged_below_threshold():
    critiques = [
        _critique(Dimension.ACCURACY, 4.5),
        _critique(Dimension.LOGIC, 3.5),
        _critique(Dimension.COMPLETENESS, 4.0),
    ]
    disagreements = detect_disagreements(critiques)
    assert not any(d.type == DisagreementType.SCORE_SPREAD for d in disagreements)


def test_issue_dispute_when_one_critic_finds_issues_and_another_finds_none():
    issue = Issue(quote="x", problem="something's wrong", severity=Severity.MEDIUM)
    critiques = [
        _critique(Dimension.ACCURACY, 3.0, issues=[issue]),
        _critique(Dimension.LOGIC, 5.0, issues=[]),
        _critique(Dimension.COMPLETENESS, 5.0, issues=[]),
    ]
    disagreements = detect_disagreements(critiques)
    dispute_dims = {tuple(sorted(d.dimensions_involved)) for d in disagreements if d.type == DisagreementType.ISSUE_DISPUTE}
    assert (Dimension.ACCURACY, Dimension.LOGIC) in dispute_dims or (Dimension.LOGIC, Dimension.ACCURACY) in dispute_dims


def test_severity_gap_between_critics_with_issues():
    high_issue = Issue(quote="a", problem="bad", severity=Severity.HIGH)
    low_issue = Issue(quote="b", problem="minor", severity=Severity.LOW)
    critiques = [
        _critique(Dimension.ACCURACY, 3.0, issues=[high_issue]),
        _critique(Dimension.LOGIC, 4.0, issues=[low_issue]),
        _critique(Dimension.COMPLETENESS, 5.0, issues=[]),
    ]
    disagreements = detect_disagreements(critiques)
    assert any(d.type == DisagreementType.SEVERITY_GAP for d in disagreements)
