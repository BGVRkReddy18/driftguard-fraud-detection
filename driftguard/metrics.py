"""Evaluation metrics: PR-AUC, recall@k, cost loss, detection delay / false alarms."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def safe_ap(y, s):
    y = np.asarray(y)
    return float(average_precision_score(y, s)) if y.sum() > 0 else float("nan")


def safe_auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def recall_at_k(y, s, k_frac, block=5000):
    """Block-wise recall@k: inside every block of `block` transactions the top-`k_frac` scores
    are alerts (an analyst budget per block). Returns total frauds caught / total frauds."""
    y = np.asarray(y)
    caught, total = 0, int(y.sum())
    for a in range(0, len(y), block):
        yb, sb = y[a:a + block], s[a:a + block]
        m = max(int(round(k_frac * len(yb))), 1)
        top = np.argpartition(-sb, m - 1)[:m]
        caught += int(yb[top].sum())
    return caught / total if total else float("nan")


def cost_metrics(y, alerts, amount, fa_cost):
    """Cost = sum(amount of missed frauds) + fa_cost * (#false alerts).
    `cost_ratio` is relative to the do-nothing cost (all fraud amounts lost)."""
    y = np.asarray(y).astype(bool)
    alerts = np.asarray(alerts).astype(bool)
    missed = float(amount[y & ~alerts].sum())
    fa = int((~y & alerts).sum())
    base = float(amount[y].sum())
    cost = missed + fa_cost * fa
    return dict(cost=cost, missed_amount=missed, false_alerts=fa, fraud_amount=base,
                cost_ratio=cost / base if base > 0 else float("nan"),
                precision=float((y & alerts).sum() / max(alerts.sum(), 1)),
                alert_recall=float((y & alerts).sum() / max(y.sum(), 1)))


def detection_metrics(alarms, change_points, tol, n, t=None):
    """Match every ground-truth change point to the first alarm in [cp, cp + tol]."""
    alarms = sorted(int(a) for a in alarms)
    delays, delays_s = [], []
    for cp in change_points:
        hits = [a for a in alarms if cp <= a <= cp + tol]
        if hits:
            delays.append(hits[0] - cp)
            if t is not None:
                delays_s.append(float(t[min(hits[0], len(t) - 1)] - t[cp]))
    false_alarms = [a for a in alarms if not any(cp <= a <= cp + tol for cp in change_points)]
    ncp = len(change_points)
    return dict(n_alarms=len(alarms), n_change_points=ncp, detected=len(delays),
                detection_rate=(len(delays) / ncp) if ncp else float("nan"),
                mean_delay_tx=float(np.mean(delays)) if delays else float("nan"),
                mean_delay_s=float(np.mean(delays_s)) if delays_s else float("nan"),
                false_alarms=len(false_alarms),
                far_per_10k=len(false_alarms) / (n / 1e4) if ncp else float("nan"))


def rolling_alert_recall(y, alerts, window=20000, step=5000):
    """Fraction of frauds alerted inside each rolling window (for recovery plots)."""
    xs, vals = [], []
    for a in range(0, len(y) - window + 1, step):
        yb, ab = y[a:a + window], alerts[a:a + window]
        if yb.sum() >= 3:
            xs.append(a + window // 2)
            vals.append(float((yb.astype(bool) & ab.astype(bool)).sum() / yb.sum()))
    return np.array(xs), np.array(vals)


def full_report(S, scores, alerts, alarms, cfg, runtime_s):
    """All benchmark metrics for one (method, scenario, seed) run."""
    y, n = S.y, S.n
    rep = dict(n=n, frauds=int(y.sum()), pr_auc=safe_ap(y, scores), roc_auc=safe_auc(y, scores))
    mask = S.drift_mask
    if mask.any():
        rep["pr_auc_drift"] = safe_ap(y[mask], scores[mask])
        rep["pr_auc_pre"] = safe_ap(y[~mask], scores[~mask]) if (~mask).any() else float("nan")
    else:
        rep["pr_auc_drift"] = float("nan")
        rep["pr_auc_pre"] = rep["pr_auc"]
    for k in cfg.recall_k:
        rep[f"recall@{k * 100:g}%"] = recall_at_k(y, scores, k, cfg.recall_block)
    rep.update(cost_metrics(y, alerts, S.amt, cfg.fa_cost))
    rep.update(detection_metrics(alarms, S.change_points, S.tolerance, n, S.t))
    rep["runtime_s"] = runtime_s
    rep["throughput_tx_s"] = n / runtime_s if runtime_s > 0 else float("nan")
    return rep
