"""Batch learner, online (River) learner wrapper, labelled-sample buffer and helpers."""
from __future__ import annotations
from collections import deque
import numpy as np

from .compat import make_hat


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))


# --------------------------------------------------------------------------- batch
class BatchModel:
    """Gradient-boosted trees (LightGBM if installed, else scikit-learn HistGradientBoosting).
    Class imbalance is handled with cost-sensitive sample weights -- never with resampling."""

    def __init__(self, cfg, seed=0):
        self.cfg, self.seed = cfg, seed
        self.feat_idx = None
        self.model = None
        self.backend = None

    def _make(self):
        cfg = self.cfg
        if cfg.batch_backend in ("auto", "lightgbm"):
            try:
                import lightgbm as lgb
                self.backend = "lightgbm"
                return lgb.LGBMClassifier(
                    n_estimators=cfg.n_estimators, learning_rate=cfg.learning_rate,
                    num_leaves=cfg.num_leaves, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, min_child_samples=20, random_state=self.seed,
                    n_jobs=cfg.n_jobs, verbose=-1)
            except ImportError:
                if cfg.batch_backend == "lightgbm":
                    raise
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.backend = "sklearn-hgb"
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                              max_leaf_nodes=cfg.num_leaves, random_state=self.seed)

    def fit(self, X, y, sample_weight=None, feat_idx=None):
        self.feat_idx = np.arange(X.shape[1]) if feat_idx is None else np.asarray(feat_idx)
        if sample_weight is None:
            sample_weight = np.where(y == 1, self.cfg.pos_weight, 1.0)
        self.model = self._make()
        self.model.fit(X[:, self.feat_idx], y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        Xf = X[:, self.feat_idx]
        if self.backend == "lightgbm" and len(Xf) <= 2000:
            # small batches: a single thread avoids thread start-up cost (~8 ms -> ~0.03 ms/row)
            return self.model.booster_.predict(Xf, num_threads=1)
        return self.model.predict_proba(Xf)[:, 1]

    def predict_logit(self, X):
        """Raw log-odds (no clipping, so very confident scores stay distinguishable)."""
        Xf = X[:, self.feat_idx]
        if self.backend == "lightgbm":
            nt = 1 if len(Xf) <= 2000 else 0
            return self.model.booster_.predict(Xf, raw_score=True, num_threads=nt)
        return self.model.decision_function(Xf)


# --------------------------------------------------------------------------- online
class OnlineHAT:
    """River Hoeffding Adaptive Tree on a (sub)set of features, with cost-sensitive learning."""

    def __init__(self, names, feat_idx, cfg, seed=0, pos_weight=1.0):
        self.idx = np.asarray(feat_idx)
        self.names = [names[k] for k in self.idx]
        self.pw = float(pos_weight)
        self.model = make_hat(cfg.hat_grace_period, cfg.hat_delta, cfg.hat_max_size_mb, seed)
        self._has_w = True

    def _d(self, x):
        return dict(zip(self.names, x[self.idx].tolist()))

    def learn(self, x, y):
        d, y = self._d(x), int(y)
        w = self.pw if y == 1 else 1.0
        if self._has_w:
            try:
                self.model.learn_one(d, y, w=w)
                return
            except TypeError:
                self._has_w = False
        for _ in range(max(int(round(w)), 1)):
            self.model.learn_one(d, y)

    def predict(self, x):
        p = self.model.predict_proba_one(self._d(x))
        return float(p.get(1, p.get(True, 0.0))) if p else 0.0


def warm_start(model, X, y, n_legit, seed=0):
    """Replay a training window into an online learner: all frauds + a random sub-sample of
    legitimate rows (chronological order preserved)."""
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(neg) > n_legit:
        neg = rng.choice(neg, size=n_legit, replace=False)
    for j in np.sort(np.concatenate([pos, neg])):
        model.learn(X[j], y[j])


# --------------------------------------------------------------------------- buffer
class LabelBuffer:
    """Matured (labelled) samples. Only labels that have actually arrived are ever stored."""

    def __init__(self, n, window, fraud_keep=600):
        self.y = np.full(n, -1, dtype=np.int8)
        self.win = deque(maxlen=window)
        self.frauds = deque(maxlen=fraud_keep)

    def add(self, j, y):
        self.y[j] = y
        self.win.append(j)
        if y == 1:
            self.frauds.append(j)

    def indices(self, recent=None, min_frauds=0):
        """Chronologically sorted indices of the most recent `recent` matured samples, topped up
        with older frauds until at least `min_frauds` frauds are present.
        Returns (idx, old_mask) where old_mask marks the topped-up (older) frauds."""
        w = np.fromiter(self.win, dtype=np.int64, count=len(self.win))
        if recent is not None:
            w = w[-recent:]
        idx = np.sort(w)
        old = np.array([], dtype=np.int64)
        nf = int(self.y[idx].sum()) if len(idx) else 0
        if nf < min_frauds and len(self.frauds):
            fr = np.fromiter(self.frauds, dtype=np.int64, count=len(self.frauds))
            cand = np.sort(np.setdiff1d(fr, idx))
            if len(cand):
                old = cand[-(min_frauds - nf):]
        allidx = np.sort(np.concatenate([idx, old]))
        old_mask = np.isin(allidx, old)
        return allidx, old_mask


class BlockScorer:
    """Mixin: score a batch model (log-odds) in micro-blocks (fast), invalidated after model swaps."""
    block = 1000

    def _init_cache(self, X):
        self.Xs = X
        self._cache = None
        self._cache_start = -1

    def invalidate(self):
        self._cache = None
        self._cache_start = -1

    def _batch_score(self, model, i):
        if self._cache is None or not (self._cache_start <= i < self._cache_start + len(self._cache)):
            self._cache = model.predict_logit(self.Xs[i:i + self.block])
            self._cache_start = i
        return self._cache[i - self._cache_start]
