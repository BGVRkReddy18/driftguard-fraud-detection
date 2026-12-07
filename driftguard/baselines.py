"""Baselines evaluated under exactly the same prequential, delayed-label protocol."""
from __future__ import annotations
import numpy as np

from .compat import make_arf
from .models import (BatchModel, OnlineHAT, LabelBuffer, BlockScorer, warm_start, logit)


class StaticBatch:
    """Train once on the initial window; never updated."""
    name = "Static-GBM"

    def __init__(self, cfg, seed=0, name=None):
        self.cfg, self.seed = cfg, seed
        self.name = name or self.name
        self.alarms = []

    def fit_initial(self, S):
        self.batch = BatchModel(self.cfg, self.seed).fit(S.X_fit, S.y_fit)
        self.val_scores = self.batch.predict_logit(S.X_val)

    def attach(self, X):
        self.scores = self.batch.predict_logit(X)

    def score(self, i, x, t):
        return float(self.scores[i])

    def learn(self, j, y, src, pos, alerted):
        pass

    def info(self):
        return dict(batch_backend=self.batch.backend)


class PeriodicBatch(BlockScorer):
    """Retrain the batch model every `retrain_every` transactions on the most recent matured labels."""
    name = "Periodic-GBM"

    def __init__(self, cfg, seed=0, name=None):
        self.cfg, self.seed = cfg, seed
        self.name = name or self.name
        self.alarms, self.n_retrain, self.last = [], 0, 0

    def fit_initial(self, S):
        self.batch = BatchModel(self.cfg, self.seed).fit(S.X_fit, S.y_fit)
        self.val_scores = self.batch.predict_logit(S.X_val)

    def attach(self, X):
        self._init_cache(X)
        self.buf = LabelBuffer(len(X), window=self.cfg.recent_window)

    def score(self, i, x, t):
        return float(self._batch_score(self.batch, i))

    def learn(self, j, y, src, pos, alerted):
        cfg = self.cfg
        self.buf.add(j, int(y))
        if pos - self.last >= cfg.retrain_every:
            self.last = pos
            idx, old = self.buf.indices(recent=cfg.recent_window, min_frauds=cfg.min_frauds)
            yy = self.buf.y[idx].astype(int)
            if len(idx) >= cfg.min_train and yy.sum() >= 5:
                w = np.where(yy == 1, cfg.pos_weight, 1.0)
                w[old & (yy == 1)] *= cfg.old_fraud_weight
                self.batch = BatchModel(cfg, self.seed).fit(self.Xs[idx], yy, w)
                self.invalidate()
                self.n_retrain += 1

    def info(self):
        return dict(n_retrain=self.n_retrain, batch_backend=self.batch.backend)


class OnlineARF:
    """Adaptive Random Forest (River) -- plain, no imbalance handling."""

    def __init__(self, names, cfg, seed=0):
        self.names = list(names)
        self.m = make_arf(cfg.arf_models, seed)

    def _d(self, x):
        return dict(zip(self.names, x.tolist()))

    def learn(self, x, y):
        self.m.learn_one(self._d(x), int(y))

    def predict(self, x):
        p = self.m.predict_proba_one(self._d(x))
        return float(p.get(1, p.get(True, 0.0))) if p else 0.0


class OnlineRiver:
    """Pure online learner (HAT or ARF). `warm=False` reproduces the common 'cold start,
    no imbalance handling' setup that many streaming fraud demos use."""

    def __init__(self, cfg, kind="hat", warm=False, seed=0, name=None):
        self.cfg, self.kind, self.warm, self.seed = cfg, kind, warm, seed
        self.name = name or ("HAT-warm" if warm else "HAT-cold") if kind == "hat" else (name or "ARF")
        self.alarms = []

    def fit_initial(self, S):
        cfg = self.cfg
        names = S.feature_names
        if self.kind == "hat":
            pw = cfg.online_pos_weight if self.warm else 1.0
            self.m = OnlineHAT(names, np.arange(len(names)), cfg, self.seed, pw)
        else:
            self.m = OnlineARF(names, cfg, self.seed)
        if self.warm:
            warm_start(self.m, S.X_fit, S.y_fit, cfg.warm_legit, self.seed)
            self.val_scores = np.array([self.m.predict(x) for x in S.X_val])
            warm_start(self.m, S.X_val, S.y_val, cfg.warm_legit, self.seed)
        else:
            self.val_scores = np.zeros(len(S.X_val))

    def attach(self, X):
        self.Xs = X

    def score(self, i, x, t):
        return self.m.predict(x)

    def learn(self, j, y, src, pos, alerted):
        self.m.learn(self.Xs[j], y)

    def info(self):
        return {}
