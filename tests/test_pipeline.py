"""Unit tests for the leakage guarantees. Run: pytest -q  (needs creditcard.csv in the repo root)."""
import os
import numpy as np
import pytest

from driftguard.config import Config
from driftguard.data import load_ulb, make_stream, drift_profile
from driftguard.metrics import detection_metrics, recall_at_k

DATA = os.environ.get("DG_DATA", "creditcard.csv")
pytestmark = pytest.mark.skipif(not os.path.exists(DATA), reason="dataset not found")


@pytest.fixture(scope="module")
def df():
    return load_ulb(DATA)


def test_chronological_split(df):
    S = make_stream(df, Config(), "sudden", 0)
    assert S.t_fit.max() <= S.t_val.min() <= S.t_val.max() <= S.t.min()
    assert np.all(np.diff(S.t) >= 0)


def test_drift_only_touches_stream(df):
    cfg = Config()
    A, B = make_stream(df, cfg, "none", 0), make_stream(df, cfg, "sudden", 0)
    assert np.array_equal(A.X_fit, B.X_fit) and np.array_equal(A.X_val, B.X_val)
    p0 = B.change_points[0]
    assert np.array_equal(A.X[:p0], B.X[:p0])         # nothing changes before the drift
    assert not np.array_equal(A.X[p0:], B.X[p0:])


def test_labels_untouched(df):
    cfg = Config()
    assert np.array_equal(make_stream(df, cfg, "none", 0).y, make_stream(df, cfg, "recurring", 0).y)


def test_profiles():
    cfg = Config()
    s, cps, _ = drift_profile(1000, "recurring", cfg)
    assert len(cps) == 4 and s.max() == 1.0


def test_detection_metrics():
    r = detection_metrics([120, 900], [100], tol=50, n=10000)
    assert r["detected"] == 1 and r["mean_delay_tx"] == 20 and r["false_alarms"] == 1


def test_recall_at_k_perfect():
    y = np.zeros(1000, int); y[::100] = 1
    assert recall_at_k(y, y.astype(float), 0.01, block=1000) == 1.0
