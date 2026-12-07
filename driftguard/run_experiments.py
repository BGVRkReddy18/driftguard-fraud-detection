"""Offline benchmark: compares DriftGuard with simpler approaches on a replayed stream.

Examples
--------
  python -m driftguard.run_experiments --exp main      --data creditcard.csv --seeds 0 1 2
  python -m driftguard.run_experiments --exp ablation  --scenarios sudden gradual
  python -m driftguard.run_experiments --exp delay     --delays 0 1 6 12
  python -m driftguard.run_experiments --exp detectors
  python -m driftguard.run_experiments --exp all --stream_frac 0.5      # faster, half-length stream
"""
from __future__ import annotations
import argparse
import json
import os
import time
from collections import defaultdict
import numpy as np
import pandas as pd

from .config import Config
from .data import load_ulb, make_stream, SCENARIOS
from .detectors import DriftEnsemble
from .driftguard import DriftGuard
from .baselines import StaticBatch, PeriodicBatch, OnlineRiver
from .stream import evaluate, run_stream, measure_memory
from .metrics import detection_metrics


# --------------------------------------------------------------------- registry
def registry(cfg, seed):
    return {
        "Static-GBM":     lambda: StaticBatch(cfg, seed),
        "Periodic-GBM":   lambda: PeriodicBatch(cfg, seed),
        "HAT-cold":       lambda: OnlineRiver(cfg, "hat", warm=False, seed=seed),
        "HAT-warm":       lambda: OnlineRiver(cfg, "hat", warm=True, seed=seed),
        "ARF":            lambda: OnlineRiver(cfg, "arf", warm=False, seed=seed),
        "DriftGuard":     lambda: DriftGuard(cfg, seed, "DriftGuard"),
        "DG-noEnsemble":  lambda: DriftGuard(cfg, seed, "DG-noEnsemble", ensemble=False),
        "DG-noReselect":  lambda: DriftGuard(cfg, seed, "DG-noReselect", reselect=False),
        "DG-noSwitch":    lambda: DriftGuard(cfg, seed, "DG-noSwitch", switch=False),
        "DG-noFeedback":  lambda: DriftGuard(cfg, seed, "DG-noFeedback", use_feedback=False),
        "DG-batchOnly":   lambda: DriftGuard(cfg, seed, "DG-batchOnly", use_online=False),
        "DG-onlineOnly":  lambda: DriftGuard(cfg, seed, "DG-onlineOnly", use_batch=False),
    }


MAIN_METHODS = ["Static-GBM", "Periodic-GBM", "HAT-cold", "ARF", "DriftGuard"]
ABLATION_METHODS = ["DriftGuard", "DG-noEnsemble", "DG-noReselect", "DG-noSwitch",
                    "DG-noFeedback", "DG-batchOnly", "DG-onlineOnly"]


def _write(path, rows):
    """Rewrite the whole table (methods report different extra fields -> union of columns)."""
    pd.DataFrame(rows).to_csv(path, index=False)


# --------------------------------------------------------------------- main / ablation
def run_grid(df, cfg, scenarios, seeds, methods, out, tag, save_arrays=True, label_delay_s=None,
             extra=None, rows=None):
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "arrays"), exist_ok=True)
    csv = os.path.join(out, f"{tag}.csv")
    rows = [] if rows is None else rows
    for sc in scenarios:
        for seed in seeds:
            S = make_stream(df, cfg, sc, seed)
            for m in methods:
                t0 = time.time()
                model = registry(cfg, seed)[m]()
                rep, res = evaluate(model, S, cfg, label_delay_s=label_delay_s)
                rep.update(dict(scenario=sc, seed=seed, method=m))
                if extra:
                    rep.update(extra)
                rows.append(rep)
                _write(csv, rows)
                if save_arrays and seed == seeds[0]:
                    np.savez_compressed(os.path.join(out, "arrays", f"{tag}_{sc}_{m}.npz"),
                                        scores=res.scores, alerts=res.alerts, alarms=np.array(res.alarms),
                                        y=S.y, strength=S.strength, cps=np.array(S.change_points))
                print(f"[{tag}] {sc:9s} seed={seed} {m:14s} PR-AUC={rep['pr_auc']:.4f} "
                      f"cost_ratio={rep['cost_ratio']:.3f} alarms={rep['n_alarms']} "
                      f"{rep['throughput_tx_s']:.0f} tx/s ({time.time() - t0:.0f}s)", flush=True)
    return pd.read_csv(csv)


# --------------------------------------------------------------------- label-delay sweep
def run_delay(df, cfg, scenarios, seeds, delays_h, out):
    rows = []
    for d in delays_h:
        run_grid(df, cfg, scenarios, seeds, ["Static-GBM", "Periodic-GBM", "DriftGuard"], out,
                 "delay_sweep", save_arrays=False, label_delay_s=d * 3600.0, extra=dict(delay_h=d),
                 rows=rows)


# --------------------------------------------------------------------- detector benchmark
def replay_detectors(S, res, cfg, names, vote_k, signal):
    ens = DriftEnsemble(cfg, names=names, vote_k=vote_k)
    ev, p = res.events, 0
    for i in range(S.n):
        while p < len(ev) and ev[p][0] == i:
            _, j, a = ev[p]
            yj = S.y[j]
            if signal == "miss":
                if yj == 1:
                    ens.feed_label(0.0 if a else 1.0, i)
            else:
                ens.feed_label(float(bool(a) != bool(yj)), i)
            if a:
                ens.feed_feedback(0.0 if yj == 1 else 1.0, i)
            p += 1
        if ens.has_score_detector:
            ens.feed_score(float(res.scores[i]), i)
        ens.poll(i)
    return ens.alarms


def run_detectors(df, cfg, scenarios, seeds, out):
    """All detectors observe the *same* prequential stream (static batch model), so differences
    are due to the detectors only."""
    os.makedirs(out, exist_ok=True)
    configs = [("ADWIN", ("adwin",), 1), ("EDDM", ("eddm",), 1), ("HDDM_A", ("hddm",), 1),
               ("FBPREC", ("fbprec",), 1), ("KSWIN", ("kswin",), 1),
               ("Labels-only(k=2)", ("adwin", "eddm", "hddm"), 2),
               ("Ensemble(k=2)", cfg.detectors, 2), ("Ensemble(k=1)", cfg.detectors, 1)]
    rows = []
    for sc in scenarios:
        for seed in seeds:
            S = make_stream(df, cfg, sc, seed)
            model = StaticBatch(cfg, seed)
            model.fit_initial(S)
            res = run_stream(model, S, cfg, record_events=True)
            for signal in ("miss", "error"):
                for nm, names, k in configs:
                    if names in (("kswin",), ("fbprec",)) and signal == "error":
                        continue        # these do not use the miss/error signal
                    alarms = replay_detectors(S, res, cfg, names, k, signal)
                    r = detection_metrics(alarms, S.change_points, S.tolerance, S.n, S.t)
                    r.update(dict(scenario=sc, seed=seed, detector=nm, signal=signal))
                    rows.append(r)
                    print(f"[detectors] {sc:9s} seed={seed} {signal:5s} {nm:14s} "
                          f"rate={r['detection_rate']:.2f} delay={r['mean_delay_tx']:.0f} "
                          f"FA={r['false_alarms']}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "detectors.csv"), index=False)
    return d


# --------------------------------------------------------------------- summaries
def summarize(csv_path, out_path, metrics=None):
    d = pd.read_csv(csv_path)
    metrics = metrics or ["pr_auc", "pr_auc_drift", "recall@0.5%", "recall@1%", "cost_ratio",
                          "detection_rate", "mean_delay_tx", "far_per_10k", "throughput_tx_s"]
    metrics = [m for m in metrics if m in d.columns]
    g = d.groupby(["scenario", "method"])[metrics].agg(["mean", "std"])
    g.to_csv(out_path)
    return g


def significance(csv_path, ref="DriftGuard"):
    """Paired Wilcoxon signed-rank test of PR-AUC (pairs = scenario x seed)."""
    from scipy.stats import wilcoxon
    d = pd.read_csv(csv_path)
    piv = d.pivot_table(index=["scenario", "seed"], columns="method", values="pr_auc")
    rows = []
    for m in piv.columns:
        if m == ref or ref not in piv.columns:
            continue
        diff = (piv[ref] - piv[m]).dropna()
        if len(diff) >= 6 and np.any(diff != 0):
            stat, p = wilcoxon(diff)
            rows.append(dict(baseline=m, n_pairs=len(diff), mean_diff=diff.mean(), p_value=p))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="main", choices=["main", "ablation", "delay", "detectors", "all"])
    ap.add_argument("--data", default="creditcard.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--delays", nargs="+", type=float, default=[0, 1, 6, 12])
    ap.add_argument("--stream_frac", type=float, default=1.0)
    ap.add_argument("--signal", default="error", choices=["miss", "error"])
    a = ap.parse_args()

    cfg = Config(data_path=a.data, stream_frac=a.stream_frac, detector_signal=a.signal)
    df = load_ulb(cfg.data_path, cfg.drop_duplicates)
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg.to_dict(), open(os.path.join(a.out, "config.json"), "w"), indent=2, default=list)
    print(f"{len(df)} transactions, {int(df.Class.sum())} frauds")

    if a.exp in ("main", "all"):
        run_grid(df, cfg, a.scenarios, a.seeds, a.methods or MAIN_METHODS, a.out, "main")
        print(summarize(os.path.join(a.out, "main.csv"), os.path.join(a.out, "main_summary.csv")).round(4))
        sig = significance(os.path.join(a.out, "main.csv"))
        sig.to_csv(os.path.join(a.out, "main_significance.csv"), index=False)
        print(sig)
    if a.exp in ("ablation", "all"):
        run_grid(df, cfg, a.scenarios, a.seeds, a.methods or ABLATION_METHODS, a.out, "ablation")
        summarize(os.path.join(a.out, "ablation.csv"), os.path.join(a.out, "ablation_summary.csv"))
    if a.exp in ("delay", "all"):
        run_delay(df, cfg, [s for s in a.scenarios if s != "none"][:1] or ["sudden"], a.seeds, a.delays, a.out)
    if a.exp in ("detectors", "all"):
        run_detectors(df, cfg, [s for s in a.scenarios if s != "none"], a.seeds, a.out)


if __name__ == "__main__":
    main()
