"""Shows how a common mistake (oversampling before a random split) inflates fraud-model scores.

Protocol A (LEAKY, a common tutorial setup):
    oversample the minority class on the *whole* data set  ->  random split  ->  train / test.
    Synthetic neighbours of test-set frauds end up in the training set (and vice versa).
Protocol B (random split, resampling after the split on the training part only).
Protocol C (LEAK-FREE, used in this project): chronological split, resampling (if any) on the training part only,
    test on the untouched, real, later transactions.

Same learner (scikit-learn HistGradientBoosting, fixed seed) in all protocols, so the only
difference is the evaluation protocol.
Run:  python -m driftguard.leakage_demo --data creditcard.csv --out results
"""
from __future__ import annotations
import argparse
import json
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from .data import load_ulb, FEATURES


def smote(Xmin, n_new, k=5, seed=0):
    """Plain SMOTE (Chawla et al., 2002): interpolate between a minority point and one of its
    k nearest minority neighbours."""
    rng = np.random.default_rng(seed)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(Xmin))).fit(Xmin)
    _, nbr = nn.kneighbors(Xmin)
    base = rng.integers(0, len(Xmin), n_new)
    pick = rng.integers(1, nbr.shape[1], n_new)
    lam = rng.random((n_new, 1))
    return Xmin[base] + lam * (Xmin[nbr[base, pick]] - Xmin[base])


def balance(X, y, seed=0):
    """Oversample the minority class to 1:1 with SMOTE."""
    pos, neg = X[y == 1], X[y == 0]
    new = smote(pos, len(neg) - len(pos), seed=seed)
    Xb = np.vstack([X, new])
    yb = np.concatenate([y, np.ones(len(new), dtype=y.dtype)])
    return Xb, yb


def _fit_eval(Xtr, ytr, Xte, yte, seed):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    yhat = (p >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(yte, yhat), precision=precision_score(yte, yhat, zero_division=0),
                recall=recall_score(yte, yhat), f1=f1_score(yte, yhat),
                roc_auc=roc_auc_score(yte, p), pr_auc=average_precision_score(yte, p),
                n_test=len(yte), n_test_pos=int(yte.sum()))


def run(path, seed=0, test_frac=0.30, drop_duplicates=True):
    df = load_ulb(path, drop_duplicates)
    X = df[FEATURES].to_numpy(float)
    y = df["Class"].to_numpy(int)
    out = {}

    # A) leaky: balance whole data set, then random split
    Xb, yb = balance(X, y, seed)
    Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=test_frac, stratify=yb, random_state=seed)
    out["A: oversample all -> random split (leaky)"] = _fit_eval(Xtr, ytr, Xte, yte, seed)

    # B) random split, then balance train only, test on real transactions
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_frac, stratify=y, random_state=seed)
    Xtrb, ytrb = balance(Xtr, ytr, seed)
    out["B: random split -> oversample train"] = _fit_eval(Xtrb, ytrb, Xte, yte, seed)

    # C) chronological split, balance train only, test on later real transactions
    cut = int((1 - test_frac) * len(df))
    Xtrb, ytrb = balance(X[:cut], y[:cut], seed)
    out["C: chronological split -> oversample train (leak-free)"] = _fit_eval(Xtrb, ytrb, X[cut:], y[cut:], seed)

    # D) chronological split, no resampling (cost-sensitive weights)
    w = np.where(y[:cut] == 1, 20.0, 1.0)
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    m.fit(X[:cut], y[:cut], sample_weight=w)
    p = m.predict_proba(X[cut:])[:, 1]
    yhat = (p >= 0.5).astype(int)
    yt = y[cut:]
    out["D: chronological split -> class weights (leak-free)"] = dict(
        accuracy=accuracy_score(yt, yhat), precision=precision_score(yt, yhat, zero_division=0),
        recall=recall_score(yt, yhat), f1=f1_score(yt, yhat), roc_auc=roc_auc_score(yt, p),
        pr_auc=average_precision_score(yt, p), n_test=len(yt), n_test_pos=int(yt.sum()))
    return pd.DataFrame(out).T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="creditcard.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = run(a.data, a.seed)
    pd.set_option("display.width", 200)
    print(res.round(4))
    res.to_csv(os.path.join(a.out, "leakage_demo.csv"))
