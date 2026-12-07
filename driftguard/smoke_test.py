"""Fast end-to-end check (a few minutes). Run FIRST, before the full experiments:
      python -m driftguard.smoke_test --data creditcard.csv
It runs every component on a 10%-length stream and fails loudly on API / logic errors."""
from __future__ import annotations
import argparse
import numpy as np

from .config import Config
from .data import load_ulb, make_stream
from .stream import evaluate
from .run_experiments import registry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="creditcard.csv")
    ap.add_argument("--methods", nargs="+",
                    default=["Static-GBM", "Periodic-GBM", "HAT-cold", "ARF", "DriftGuard"])
    a = ap.parse_args()
    cfg = Config(data_path=a.data, stream_frac=0.15, n_estimators=80, warm_legit=4000,
                 retrain_every=5000, min_train=2000, recent_window=15000, min_frauds=25,
                 hold_min_frauds=3, eval_window=1500, min_probation=1000, cooldown=3000,
                 shadow_replay_legit=1500)
    df = load_ulb(cfg.data_path)
    S = make_stream(df, cfg, "sudden", 0)
    print(f"stream n={S.n}, frauds={int(S.y.sum())}, change points={S.change_points}")
    for m in a.methods:
        model = registry(cfg, 0)[m]()
        rep, res = evaluate(model, S, cfg)
        assert np.isfinite(res.scores).all(), f"{m}: non-finite scores"
        print(f"OK {m:14s} PR-AUC={rep['pr_auc']:.3f} alerts={int(res.alerts.sum())} "
              f"alarms={rep['n_alarms']} {rep['throughput_tx_s']:.0f} tx/s")
    print("smoke test passed")


if __name__ == "__main__":
    main()
