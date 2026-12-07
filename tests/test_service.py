"""Scoring service, drift monitor and live replay (synthetic data: no download needed)."""
import numpy as np
import pytest

from conftest import txn
from driftguard.monitoring import PSIMonitor
from driftguard.replay import Replayer
from driftguard.service import FraudService, to_vector


def test_validation_quality(trained_service):
    assert trained_service.validation["pr_auc_blend"] > 0.5


def test_fraud_scores_higher(trained_service, synthetic_df):
    live = synthetic_df.iloc[6000:8000]
    s = np.array([trained_service.score(txn(r))["score"] for _, r in live.iterrows()])
    y = live["Class"].to_numpy()
    assert s[y == 1].mean() > s[y == 0].mean()


def test_alert_rate_respects_budget(small_cfg, synthetic_df):
    from driftguard.data import FEATURES
    hist = synthetic_df.iloc[:6000]
    svc = FraudService.train(hist[FEATURES].to_numpy(), hist["Class"].to_numpy(), FEATURES,
                             small_cfg, log=lambda *a: None)
    live = synthetic_df.iloc[6000:12000]
    alerts = sum(svc.score(txn(r))["alert"] for _, r in live.iterrows())
    assert alerts <= 3 * small_cfg.alert_rate * len(live) + 5


def test_feedback_roundtrip(trained_service, synthetic_df):
    r = trained_service.score(txn(synthetic_df.iloc[9000]), "abc-1")
    assert set(r) >= {"transaction_id", "score", "risk", "alert", "reasons", "model_version"}
    assert trained_service.feedback("abc-1", True)["accepted"]
    assert not trained_service.feedback("abc-1", True)["accepted"]       # only once
    assert not trained_service.feedback("never-seen", False)["accepted"]


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        to_vector({"V1": 1.0})
    with pytest.raises(ValueError):
        to_vector({**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": -5})


def test_save_load(trained_service, synthetic_df, tmp_path):
    p = tmp_path / "m.joblib"
    trained_service.save(str(p))
    svc2 = FraudService.load(str(p))
    t = txn(synthetic_df.iloc[10000])
    assert svc2.score(t)["score"] == pytest.approx(trained_service.score(t)["score"], abs=1e-6)


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(5000, 2))
    m = PSIMonitor(ref, ["a", "b"], window=2000)
    for x in rng.normal(size=(2000, 2)) + [1.0, 0.0]:
        m.update(x)
    psi = m.psi()
    assert psi["a"] > 0.2 > psi["b"]


def test_replay_runs(trained_service, synthetic_df, small_cfg):
    rep = Replayer(synthetic_df, 6000, trained_service, "sudden", label_delay_h=1, cfg=small_cfg,
                   max_rows=3000)
    rep.step(3000)
    assert rep.done and len(rep.frame()) == 3000
    st = trained_service.stats()
    assert st["labels_received"] > 0 and st["transactions_scored"] >= 3000
