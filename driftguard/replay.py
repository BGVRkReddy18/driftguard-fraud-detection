"""Live replay: feeds unseen transactions to the scoring service as if they were arriving now,
and sends back the confirmed outcome later (analyst review for alerts, chargeback otherwise).

Used by the dashboard; works with the in-process service or with the REST API (ApiClient).
"""
from __future__ import annotations
import heapq
from collections import deque

import numpy as np
import pandas as pd

from .config import Config
from .data import FEATURES, V_COLS, drift_profile, inject_drift


class ApiClient:
    """Same interface as FraudService, but over HTTP (dashboard -> API container)."""

    def __init__(self, url: str):
        import requests
        self.url, self.s = url.rstrip("/"), requests.Session()

    def score(self, txn, txn_id=None):
        r = self.s.post(f"{self.url}/predict", json={**txn, "transaction_id": txn_id}, timeout=10)
        r.raise_for_status()
        return r.json()

    def feedback(self, txn_id, is_fraud):
        r = self.s.post(f"{self.url}/feedback", json={"transaction_id": txn_id, "is_fraud": bool(is_fraud)}, timeout=10)
        return r.json() if r.ok else {"accepted": False}

    def stats(self):
        return self.s.get(f"{self.url}/stats", timeout=10).json()

    def drift(self):
        return self.s.get(f"{self.url}/drift", timeout=10).json()


class Replayer:
    SCENARIOS = ("none", "sudden", "gradual")

    def __init__(self, df: pd.DataFrame, train_rows: int, service, scenario: str = "sudden",
                 label_delay_h: float = 6.0, feedback_delay_h: float = 1.0, max_rows: int | None = None,
                 cfg: Config | None = None, seed: int = 0):
        cfg = cfg or Config()
        hist, live = df.iloc[:train_rows], df.iloc[train_rows:]
        if max_rows:
            live = live.iloc[:max_rows]
        X = live[FEATURES].to_numpy(float)
        y = live["Class"].to_numpy(int)
        self.strength, self.change_points, _ = drift_profile(len(y), scenario, cfg)
        if scenario != "none":
            # the same synthetic fraud-pattern change used in the offline benchmark
            Xh, yh = hist[FEATURES].to_numpy(float), hist["Class"].to_numpy(int)
            mu0, sd0 = Xh[yh == 0].mean(0), Xh[yh == 0].std(0) + 1e-9
            effect = np.abs(Xh[yh == 1].mean(0) - mu0) / sd0
            v = np.arange(len(V_COLS))
            mimic = v[np.argsort(-effect[v])][:cfg.n_mimic_features]
            rng = np.random.default_rng(seed)
            shift = rng.choice(np.setdiff1d(v, mimic), cfg.n_shift_features, replace=False)
            sign = rng.choice([-1.0, 1.0], cfg.n_shift_features)
            X = inject_drift(X, y, self.strength, mu0, sd0, mimic, shift, sign, cfg)
        self.X, self.y = X, y
        self.t = live["Time"].to_numpy(float)
        self.amount = live["Amount"].to_numpy(float)
        self.svc = service
        self.delay, self.fb_delay = label_delay_h * 3600, feedback_delay_h * 3600
        self.i = 0
        self.heap = []
        self.log = []                      # one row per transaction (for charts)
        self.alerts = deque(maxlen=200)    # recent alerts (for the table)
        self.n = len(y)

    @property
    def done(self):
        return self.i >= self.n

    def _txn(self, k):
        d = dict(zip(V_COLS, self.X[k, :28].tolist()))
        d["Amount"] = float(np.expm1(self.X[k, 28]))
        return d

    def step(self, n: int = 500):
        end = min(self.i + n, self.n)
        for k in range(self.i, end):
            t = self.t[k]
            while self.heap and self.heap[0][0] <= t:            # deliver matured labels
                _, j = heapq.heappop(self.heap)
                self.svc.feedback(f"r{j}", bool(self.y[j]))
            r = self.svc.score(self._txn(k), f"r{k}")
            a = bool(r["alert"])
            heapq.heappush(self.heap, (t + (self.fb_delay if a else self.delay), k))
            self.log.append((k, t, r["score"], a, int(self.y[k]), self.strength[k]))
            if a:
                self.alerts.appendleft(dict(position=k, hour=round(t / 3600, 2),
                                            amount=round(self.amount[k], 2), risk=r["risk"],
                                            actually_fraud=bool(self.y[k]),
                                            reasons=", ".join(r.get("reasons", []))))
        self.i = end

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.log, columns=["position", "time_s", "score", "alert", "fraud", "drift"])
