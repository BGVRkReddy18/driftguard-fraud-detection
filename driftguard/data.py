"""Data loading, strictly time-ordered splitting and synthetic drift injection.

Leakage rules enforced here
---------------------------
* rows are sorted by `Time` and split chronologically (no shuffling);
* all statistics used to drive the drift injection are computed on the *training* window only;
* no resampling / synthetic oversampling is ever applied to the stream.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from .config import Config

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["Amount_log"]
SCENARIOS = ("none", "sudden", "gradual", "recurring")


@dataclass
class StreamData:
    scenario: str
    seed: int
    feature_names: list
    X_fit: np.ndarray
    y_fit: np.ndarray
    t_fit: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    t_val: np.ndarray
    amt_val: np.ndarray
    X: np.ndarray            # stream features (after drift injection)
    y: np.ndarray
    t: np.ndarray
    amt: np.ndarray
    strength: np.ndarray     # drift strength in [0, 1] for every stream row
    change_points: list      # ground-truth drift onsets (stream positions)
    tolerance: int           # detection tolerance (transactions)
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def drift_mask(self) -> np.ndarray:
        return self.strength >= 0.5


def load_ulb(path: str, drop_duplicates: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    if drop_duplicates:
        df = df.drop_duplicates()
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    df["Amount_log"] = np.log1p(df["Amount"].to_numpy())
    return df


def drift_profile(n: int, scenario: str, cfg: Config):
    """Return (strength[n], change_points, extra_tolerance)."""
    idx = np.arange(n)
    if scenario == "none":
        return np.zeros(n), [], 0
    if scenario == "sudden":
        p0 = int(cfg.drift_start_frac * n)
        return (idx >= p0).astype(float), [p0], 0
    if scenario == "gradual":
        p0 = int(cfg.drift_start_frac * n)
        L = max(int(cfg.gradual_len_frac * n), 1)
        return np.clip((idx - p0) / L, 0.0, 1.0), [p0], L
    if scenario == "recurring":
        d = int(cfg.recurring_len_frac * n)
        p = int(0.20 * n)
        cps = [p, p + d, p + 2 * d, p + 3 * d]
        on = ((idx >= cps[0]) & (idx < cps[1])) | ((idx >= cps[2]) & (idx < cps[3]))
        return on.astype(float), cps, 0
    raise ValueError(f"unknown scenario {scenario}")


def inject_drift(X, y, strength, mu0, sd0, mimic_cols, shift_cols, shift_sign, cfg: Config):
    """Concept + covariate drift.

    * Fraud mimicry (concept drift in P(x|fraud)): on the `mimic_cols` the fraud rows are pulled
      towards the legitimate mean by `alpha * strength`.
    * Covariate shift (drift in P(x)): `shift_cols` of *all* rows move by `shift_sigma * strength`
      legit-standard-deviations.
    """
    Xd = X.copy()
    f = np.where((y == 1) & (strength > 0))[0]      # untouched where drift is inactive
    if len(f):
        s = strength[f][:, None]
        Xd[np.ix_(f, mimic_cols)] = mu0[mimic_cols] + (1.0 - cfg.mimic_alpha * s) * (
            X[np.ix_(f, mimic_cols)] - mu0[mimic_cols])
    Xd[:, shift_cols] += cfg.shift_sigma * strength[:, None] * sd0[shift_cols] * shift_sign
    return Xd


def make_stream(df: pd.DataFrame, cfg: Config, scenario: str = "sudden", seed: int = 0) -> StreamData:
    n_total = len(df)
    n_train = int(cfg.train_frac * n_total)
    n_fit = int((1.0 - cfg.val_frac_of_train) * n_train)

    X_all = df[FEATURES].to_numpy(dtype=np.float64)
    y_all = df["Class"].to_numpy(dtype=np.int64)
    t_all = df["Time"].to_numpy(dtype=np.float64)
    a_all = df["Amount"].to_numpy(dtype=np.float64)

    X_fit, y_fit, t_fit = X_all[:n_fit], y_all[:n_fit], t_all[:n_fit]
    X_val, y_val, t_val, a_val = (X_all[n_fit:n_train], y_all[n_fit:n_train],
                                  t_all[n_fit:n_train], a_all[n_fit:n_train])
    n_stream = int(cfg.stream_frac * (n_total - n_train))
    sl = slice(n_train, n_train + n_stream)
    X_s, y_s, t_s, a_s = X_all[sl], y_all[sl], t_all[sl], a_all[sl]

    # chronological sanity check (leakage guard)
    assert t_fit.max() <= t_val.min() and t_val.max() <= t_s.min(), "time order violated"

    rng = np.random.default_rng(seed)
    strength, cps, extra_tol = drift_profile(n_stream, scenario, cfg)
    meta = {}
    if scenario != "none":
        # statistics from the training window ONLY
        Xtr = np.vstack([X_fit, X_val])
        ytr = np.concatenate([y_fit, y_val])
        mu0 = Xtr[ytr == 0].mean(0)
        sd0 = Xtr[ytr == 0].std(0) + 1e-9
        mu1 = Xtr[ytr == 1].mean(0)
        effect = np.abs(mu1 - mu0) / sd0
        v_idx = np.arange(len(V_COLS))
        order = v_idx[np.argsort(-effect[v_idx])]
        mimic_cols = order[:cfg.n_mimic_features]
        rest = np.setdiff1d(v_idx, mimic_cols)
        shift_cols = rng.choice(rest, size=cfg.n_shift_features, replace=False)
        shift_sign = rng.choice([-1.0, 1.0], size=cfg.n_shift_features)
        X_s = inject_drift(X_s, y_s, strength, mu0, sd0, mimic_cols, shift_cols, shift_sign, cfg)
        meta = dict(mimic_cols=[FEATURES[i] for i in mimic_cols],
                    shift_cols=[FEATURES[i] for i in shift_cols])

    tol = int(cfg.detect_tol_frac * n_stream) + extra_tol
    return StreamData(scenario, seed, list(FEATURES), X_fit, y_fit, t_fit, X_val, y_val, t_val, a_val,
                      X_s, y_s, t_s, a_s, strength, cps, tol, meta)
