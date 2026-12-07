"""Input-data drift monitoring with the Population Stability Index (PSI).

PSI compares the distribution of each feature in a recent window with the training data:
    PSI = sum_b (p_recent[b] - p_ref[b]) * ln(p_recent[b] / p_ref[b])
over quantile bins fixed on the training data. Rule of thumb: < 0.1 stable, 0.1-0.2 moderate,
> 0.2 significant shift. It needs no labels, so it is available immediately.
"""
from __future__ import annotations
from collections import deque
import numpy as np


class PSIMonitor:
    def __init__(self, X_ref: np.ndarray, feature_names, bins: int = 10, window: int = 5000):
        self.names = list(feature_names)
        qs = np.linspace(0, 1, bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X_ref[:, k], qs)) for k in range(X_ref.shape[1])]
        self.ref = [self._hist(X_ref[:, k], k) for k in range(X_ref.shape[1])]
        q1, med, q3 = np.quantile(X_ref, [0.25, 0.5, 0.75], axis=0)
        self.ref_median, self.ref_scale = med, (q3 - q1) + 1e-9
        self.recent = deque(maxlen=window)

    def _hist(self, v, k):
        c = np.bincount(np.searchsorted(self.edges[k], v, side="right"),
                        minlength=len(self.edges[k]) + 1).astype(float)
        return (c + 0.5) / (c.sum() + 0.5 * len(c))          # smoothed, no empty bins

    def update(self, x):
        self.recent.append(np.asarray(x, dtype=np.float64))

    def psi(self) -> dict:
        """PSI of every feature on the current window ({} until 500 rows were seen)."""
        if len(self.recent) < 500:
            return {}
        R = np.asarray(self.recent)
        out = {}
        for k, name in enumerate(self.names):
            p, q = self._hist(R[:, k], k), self.ref[k]
            out[name] = float(np.sum((p - q) * np.log(p / q)))
        return out
