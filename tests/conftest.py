import numpy as np
import pandas as pd
import pytest

from driftguard.data import V_COLS


@pytest.fixture(scope="session")
def synthetic_df():
    """Small fake card dataset (same columns as creditcard.csv) so tests run without the real data."""
    rng = np.random.default_rng(0)
    n = 12000
    y = (rng.random(n) < 0.02).astype(int)
    X = rng.normal(size=(n, 28))
    X[y == 1, :4] += 3.0                                   # frauds are separable on V1-V4
    df = pd.DataFrame(X, columns=V_COLS)
    df["Time"] = np.sort(rng.uniform(0, 48 * 3600, n))
    df["Amount"] = rng.gamma(2.0, 40.0, n)
    df["Class"] = y
    df["Amount_log"] = np.log1p(df["Amount"])
    return df


@pytest.fixture(scope="session")
def small_cfg():
    from driftguard.config import Config
    return Config(n_estimators=40, warm_legit=1500, min_train=500, recent_window=5000,
                  thr_window=1000, hold_min_frauds=2, cooldown=1000)


@pytest.fixture(scope="session")
def trained_service(synthetic_df, small_cfg):
    from driftguard.data import FEATURES
    from driftguard.service import FraudService
    hist = synthetic_df.iloc[:6000]
    return FraudService.train(hist[FEATURES].to_numpy(), hist["Class"].to_numpy(), FEATURES,
                              small_cfg, log=lambda *a: None)


def txn(row):
    d = {c: float(row[c]) for c in V_COLS}
    d["Amount"] = float(row["Amount"])
    return d
