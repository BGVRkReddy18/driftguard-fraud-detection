"""Adaptive feature re-selection on the most recent *matured* labelled data."""
from __future__ import annotations
import numpy as np
from sklearn.feature_selection import mutual_info_classif


def _rank(v):
    order = np.argsort(np.argsort(v))
    return order / max(len(v) - 1, 1)


def reselect_features(X, y, k, seed=0, max_legit_per_fraud=25, min_legit=3000):
    """Rank features by the mean of (i) mutual information and (ii) standardised class separation
    and return the indices of the top-k (sorted). Legit rows are sub-sampled for speed."""
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_neg = min(len(neg), max(min_legit, max_legit_per_fraud * max(len(pos), 1)))
    neg = rng.choice(neg, size=n_neg, replace=False)
    idx = np.concatenate([pos, neg])
    Xs, ys = X[idx], y[idx]
    mi = mutual_info_classif(Xs, ys, random_state=seed)
    sd = Xs[ys == 0].std(0) + 1e-9
    sep = np.abs(Xs[ys == 1].mean(0) - Xs[ys == 0].mean(0)) / sd
    score = _rank(mi) + _rank(sep)
    k = min(k, X.shape[1])
    return np.sort(np.argsort(-score)[:k])
