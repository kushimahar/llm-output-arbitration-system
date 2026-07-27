from src.demo_cases import DEMO_CASES
from src.graph import arbitrate
from src.storage import count_arbitrations, get_arbitration, list_recent, save_arbitration


def test_save_and_retrieve_round_trip(tmp_path):
    db_path = tmp_path / "test.db"
    result = arbitrate(DEMO_CASES["genuinely_good"])
    save_arbitration(result, db_path=db_path)

    fetched = get_arbitration(result.arbitration_id, db_path=db_path)
    assert fetched is not None
    assert fetched.arbitration_id == result.arbitration_id
    assert fetched.verdict.quality_score == result.verdict.quality_score


def test_get_missing_arbitration_returns_none(tmp_path):
    db_path = tmp_path / "test.db"
    assert get_arbitration("does-not-exist", db_path=db_path) is None


def test_list_recent_orders_newest_first(tmp_path):
    db_path = tmp_path / "test.db"
    results = [arbitrate(req) for req in list(DEMO_CASES.values())[:2]]
    for r in results:
        save_arbitration(r, db_path=db_path)

    recent = list_recent(10, db_path=db_path)
    assert len(recent) == 2
    assert recent[0].timestamp >= recent[1].timestamp


def test_count_arbitrations(tmp_path):
    db_path = tmp_path / "test.db"
    assert count_arbitrations(db_path=db_path) == 0
    save_arbitration(arbitrate(DEMO_CASES["genuinely_good"]), db_path=db_path)
    assert count_arbitrations(db_path=db_path) == 1
