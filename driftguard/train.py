"""Train the fraud model and save it for the API and dashboard.

    python -m driftguard.train --data creditcard.csv --out artifacts

Uses the oldest `--train_frac` of the data (time-ordered, no shuffling, no resampling). The rest
of the data is never seen in training: the dashboard replays it as a live transaction feed.
"""
from __future__ import annotations
import argparse
import json
import os

from .config import Config
from .data import load_ulb, FEATURES
from .service import FraudService


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="creditcard.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--train_frac", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    cfg = Config(data_path=a.data, train_frac=a.train_frac)
    df = load_ulb(a.data, cfg.drop_duplicates)
    n_train = int(a.train_frac * len(df))
    hist = df.iloc[:n_train]
    print(f"{len(df):,} transactions loaded; training on the oldest {n_train:,}")
    svc = FraudService.train(hist[FEATURES].to_numpy(float), hist["Class"].to_numpy(int),
                             FEATURES, cfg, a.seed, val_frac=cfg.val_frac_of_train)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "model.joblib")
    svc.save(path)
    meta = dict(model_version=svc.version, trained_at=svc.trained_at, data=os.path.basename(a.data),
                train_rows=n_train, train_end_time=float(hist["Time"].iloc[-1]),
                features=FEATURES, validation=svc.validation, train_seconds=svc.train_seconds)
    with open(os.path.join(a.out, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB) and metadata.json")


if __name__ == "__main__":
    main()
