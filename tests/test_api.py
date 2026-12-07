"""REST API contract tests (FastAPI TestClient, synthetic model)."""
import pytest
from fastapi.testclient import TestClient

from conftest import txn
import api.main as api


@pytest.fixture()
def client(trained_service):
    api.set_service(trained_service)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_and_feedback(client, synthetic_df):
    body = {**txn(synthetic_df.iloc[7000]), "transaction_id": "api-1"}
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    out = r.json()
    assert out["transaction_id"] == "api-1" and 0 <= out["risk"] <= 1
    assert client.post("/feedback", json={"transaction_id": "api-1", "is_fraud": False}).status_code == 200
    assert client.post("/feedback", json={"transaction_id": "api-1", "is_fraud": False}).status_code == 404


def test_batch(client, synthetic_df):
    rows = [txn(r) for _, r in synthetic_df.iloc[7100:7110].iterrows()]
    r = client.post("/predict/batch", json={"transactions": rows})
    assert r.status_code == 200 and len(r.json()) == 10


def test_validation_error(client):
    assert client.post("/predict", json={"V1": 0.3}).status_code == 422
    bad = {**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": -1}
    assert client.post("/predict", json=bad).status_code == 422


def test_stats_and_drift(client):
    s = client.get("/stats").json()
    assert {"transactions_scored", "alerts", "drift_alarms", "model_version"} <= set(s)
    d = client.get("/drift").json()
    assert {"alarms", "events", "psi"} <= set(d)
