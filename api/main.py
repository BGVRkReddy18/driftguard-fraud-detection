"""DriftGuard REST API.

    uvicorn api.main:app --reload          # http://localhost:8000/docs for interactive docs

Endpoints
---------
GET  /health                  liveness + model version
POST /predict                 score one transaction
POST /predict/batch           score up to 1,000 transactions
POST /feedback                confirmed outcome of an earlier transaction (fraud / not fraud)
GET  /stats                   live counters: alerts, precision, recall, drift alarms, PSI
GET  /drift                   drift alarms, detector firings, model switches, PSI per feature
POST /retrain                 retrain on recent confirmed labels now (switches only if better)
"""
from __future__ import annotations
import os
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model

from driftguard.data import V_COLS
from driftguard.service import FraudService

MODEL_PATH = os.environ.get("DG_MODEL", "artifacts/model.joblib")

_fields = {c: (float, Field(..., description=f"PCA component {c}")) for c in V_COLS}
_fields["Amount"] = (float, Field(..., ge=0, description="Transaction amount"))
_fields["transaction_id"] = (Optional[str], Field(None, description="Your id (generated if empty)"))
Transaction = create_model("Transaction", **_fields)


class Prediction(BaseModel):
    transaction_id: str
    score: float = Field(description="Blended model score (higher = riskier)")
    risk: float = Field(description="0-1 risk; 0.5 = exactly at the alert threshold")
    alert: bool = Field(description="Send to the fraud team for review")
    threshold: float
    reasons: list[str] = Field(description="Features that drove the alert")
    model_version: str
    latency_ms: float


class Feedback(BaseModel):
    transaction_id: str
    is_fraud: bool


class Batch(BaseModel):
    transactions: list[Transaction] = Field(..., max_length=1000)


app = FastAPI(title="DriftGuard Fraud Detection API", version="2.0.0",
              description="Real-time credit-card fraud scoring that adapts to changing fraud "
                          "patterns using delayed feedback and drift detection.")
state: dict = {}


def service() -> FraudService:
    svc = state.get("svc")
    if svc is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(503, f"model not found at {MODEL_PATH}; run "
                                     "`python -m driftguard.train` first")
        svc = state["svc"] = FraudService.load(MODEL_PATH)
    return svc


def set_service(svc: FraudService):
    """Inject a service (used by tests and the dashboard)."""
    state["svc"] = svc


@app.get("/health")
def health():
    ok = "svc" in state or os.path.exists(MODEL_PATH)
    return {"status": "ok" if ok else "model_missing",
            "model_version": state["svc"].version if "svc" in state else None}


def _score(svc, t: BaseModel) -> Prediction:
    t0 = time.perf_counter()
    d = t.model_dump()
    try:
        r = svc.score(d, d.get("transaction_id"))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return Prediction(**r, latency_ms=round((time.perf_counter() - t0) * 1000, 2))


@app.post("/predict", response_model=Prediction)
def predict(t: Transaction):
    return _score(service(), t)


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(b: Batch):
    svc = service()
    return [_score(svc, t) for t in b.transactions]


@app.post("/feedback")
def feedback(f: Feedback):
    r = service().feedback(f.transaction_id, f.is_fraud)
    if not r["accepted"]:
        raise HTTPException(404, r["reason"])
    return r


@app.get("/stats")
def stats():
    return service().stats()


@app.get("/drift")
def drift():
    return service().drift()


@app.post("/retrain")
def retrain():
    return service().retrain()
