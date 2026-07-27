import functools

import pytest
from fastapi.testclient import TestClient

import src.api as api_module
import src.storage as storage_module


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Redirects every storage call the API makes to an isolated temp DB,
    so API tests never touch (or depend on) the real local dev database."""
    db_path = tmp_path / "test_api.db"
    for fn_name in ("save_arbitration", "get_arbitration", "list_recent", "count_arbitrations"):
        real_fn = getattr(storage_module, fn_name)
        monkeypatch.setattr(api_module, fn_name, functools.partial(real_fn, db_path=db_path))
    return TestClient(api_module.app)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_arbitrate_returns_full_result(client):
    response = client.post(
        "/v1/arbitrate",
        json={"output_text": "The sky is blue due to Rayleigh scattering.", "original_prompt": "Why is the sky blue?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["arbitration_id"].startswith("arb-")
    assert len(body["critiques"]) == 3
    assert "quality_score" in body["verdict"]


def test_arbitrate_rejects_empty_output(client):
    response = client.post("/v1/arbitrate", json={"output_text": "   "})
    assert response.status_code == 422


def test_get_arbitration_round_trip(client):
    created = client.post("/v1/arbitrate", json={"output_text": "Paris is the capital of France."}).json()
    fetched = client.get(f"/v1/arbitrations/{created['arbitration_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["arbitration_id"] == created["arbitration_id"]


def test_get_missing_arbitration_is_404(client):
    response = client.get("/v1/arbitrations/does-not-exist")
    assert response.status_code == 404


def test_list_arbitrations_reflects_recent_writes(client):
    client.post("/v1/arbitrate", json={"output_text": "Output one."})
    client.post("/v1/arbitrate", json={"output_text": "Output two."})
    response = client.get("/v1/arbitrations")
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_batch_arbitration(client):
    response = client.post(
        "/v1/arbitrate/batch",
        json={"requests": [{"output_text": "Output A."}, {"output_text": "Output B."}]},
    )
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_batch_rejects_empty_list(client):
    response = client.post("/v1/arbitrate/batch", json={"requests": []})
    assert response.status_code == 422


def test_analytics_after_some_runs(client):
    client.post("/v1/arbitrate", json={"output_text": "Some output to evaluate."})
    response = client.get("/v1/analytics")
    assert response.status_code == 200
    assert response.json()["total_arbitrations"] == 1


def test_demo_cases_endpoint_lists_all_four(client):
    response = client.get("/v1/demo-cases")
    assert response.status_code == 200
    assert set(response.json().keys()) == {
        "factually_incorrect", "logically_flawed", "misses_the_point", "genuinely_good",
    }
