"""Benchmark charts. Run after run_experiments:  python -m driftguard.plots --results results"""
from __future__ import annotations
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metrics import rolling_alert_recall

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3})
COLORS = {"Static-GBM": "#7f7f7f", "Periodic-GBM": "#1f77b4", "HAT-cold": "#ff7f0e",
          "ARF": "#2ca02c", "DriftGuard": "#d62728"}


def fig_recovery(res_dir, scenario, out, methods=("Static-GBM", "Periodic-GBM", "HAT-cold", "ARF", "DriftGuard")):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    cps = []
    for m in methods:
        f = os.path.join(res_dir, "arrays", f"main_{scenario}_{m}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        x, v = rolling_alert_recall(z["y"], z["alerts"])
        ax.plot(x, v, label=m, color=COLORS.get(m), lw=1.4 if m == "DriftGuard" else 0.9)
        cps = z["cps"]
    for cp in cps:
        ax.axvline(cp, color="k", ls="--", lw=0.8)
    ax.set_xlabel("Stream position (transactions)")
    ax.set_ylabel("Alert recall (20k window)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_bars(csv, out, metric="pr_auc"):
    d = pd.read_csv(csv)
    piv = d.groupby(["scenario", "method"])[metric].mean().unstack("method")
    cols = [m for m in COLORS if m in piv.columns]
    ax = piv[cols].plot(kind="bar", figsize=(3.5, 2.4), color=[COLORS[c] for c in cols], width=0.8)
    ax.set_ylabel(metric.replace("_", "-").upper())
    ax.set_xlabel("")
    ax.legend(fontsize=6, ncol=2)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()


def fig_detectors(csv, out):
    d = pd.read_csv(csv)
    d = d[d.signal == "miss"]
    g = d.groupby("detector")[["detection_rate", "mean_delay_tx", "far_per_10k"]].mean()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0))
    for ax, c, t in zip(axes, g.columns, ["Detection rate", "Mean delay (tx)", "False alarms / 10k tx"]):
        g[c].plot(kind="bar", ax=ax, color="#4c72b0")
        ax.set_title(t)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_delay(csv, out):
    d = pd.read_csv(csv)
    g = d.groupby(["delay_h", "method"])["pr_auc"].mean().unstack("method")
    ax = g.plot(marker="o", figsize=(3.5, 2.3), color=[COLORS.get(c) for c in g.columns])
    ax.set_xlabel("Label delay (hours)")
    ax.set_ylabel("PR-AUC")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    r = a.results
    fig_dir = os.path.join(r, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    if os.path.exists(os.path.join(r, "main.csv")):
        fig_bars(os.path.join(r, "main.csv"), os.path.join(fig_dir, "fig_prauc_bars.png"))
        for sc in ("sudden", "gradual", "recurring"):
            fig_recovery(r, sc, os.path.join(fig_dir, f"fig_recovery_{sc}.png"))
    if os.path.exists(os.path.join(r, "detectors.csv")):
        fig_detectors(os.path.join(r, "detectors.csv"), os.path.join(fig_dir, "fig_detectors.png"))
    if os.path.exists(os.path.join(r, "delay_sweep.csv")):
        fig_delay(os.path.join(r, "delay_sweep.csv"), os.path.join(fig_dir, "fig_delay.png"))
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()
