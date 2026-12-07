# 🛡️ DriftGuard — Real-Time Fraud Detection That Adapts

DriftGuard scores credit-card transactions in real time, learns from fraud-team feedback as it
arrives, and **notices when fraudsters change their behaviour** so the model can be updated
before losses pile up.

It is a complete, runnable system: training pipeline → REST API → live monitoring dashboard,
packaged with Docker, tests and CI.

**🔴 Live demo:** [open the dashboard](https://driftguard-fraud-detection-e3xynukozz2no7odf2a8vh.streamlit.app/)
— pick a scenario and press **Start** (the model trains for ~30 s when the app wakes up).

[![CI](https://github.com/BGVRkReddy18/driftguard-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/BGVRkReddy18/driftguard-fraud-detection/actions/workflows/ci.yml)

![Dashboard](docs/dashboard.png)

---

## Why this project

Most fraud-detection demos train a classifier once on a shuffled dataset and report 99.9 %
accuracy. Real fraud systems face three problems those demos ignore:

| Real-world problem | How DriftGuard handles it |
|---|---|
| **Fraud patterns change** (concept drift): a model trained last month slowly goes blind | A drift-detection ensemble watches prediction errors and the score stream, and triggers retraining |
| **Labels arrive late**: a missed fraud is only confirmed by a chargeback hours or days later | The system learns only from labels that have actually arrived (1 h for analyst-reviewed alerts, 6 h for chargebacks) |
| **Fraud teams have limited capacity** | Alerts are capped to a fixed review budget (top 0.5 % riskiest transactions) |
| **Data leakage** inflates offline scores | Strictly time-ordered splits, no oversampling, a demo showing how much leakage inflates results |

## Architecture

```mermaid
flowchart LR
    subgraph Offline
        D[(Historical<br/>transactions)] --> T[train.py<br/>LightGBM + online tree]
        T --> M[(model.joblib)]
    end
    subgraph Online
        C[Client / payment system] -- POST /predict --> A[FastAPI service]
        M --> A
        A -- score, alert, reasons --> C
        F[Fraud team / chargebacks] -- POST /feedback --> A
        A --> L[Online learner<br/>updates per label]
        A --> DD[Drift ensemble<br/>ADWIN · EDDM · HDDM · KSWIN · feedback monitor]
        DD -- alarm --> R[Retrain candidate<br/>switch only if better]
        R --> A
        A --> P[PSI data-drift monitor]
    end
    A -- /stats /drift --> UI[Streamlit dashboard]
```

**Scoring.** Each transaction gets a blended score: 80 % from a LightGBM model trained on
history, 20 % from a River Hoeffding Adaptive Tree that keeps learning from every confirmed
label. Transactions above a rolling threshold (top 0.5 %) become alerts, with the three features
that drove the score.

**Adapting.** When the drift ensemble fires, the online model gets more weight right away and a
new LightGBM model is trained on recent confirmed labels. The new model goes live **only if it
beats the current one on the newest held-out data**, so false alarms cannot make things worse.

**Monitoring.** The API exposes live precision, recall, alert rate, drift alarms, model switches
and per-feature PSI (Population Stability Index); the dashboard visualises them.

## Quick start

Download `creditcard.csv` from
[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
and put it in `data/`.

**With Docker**
```bash
docker compose run --rm train        # trains and saves artifacts/model.joblib (under a minute)
docker compose up --build            # API on :8000, dashboard on :8501
```

**Without Docker**
```bash
pip install -r requirements.txt
make train                           # python -m driftguard.train --data data/creditcard.csv
make api                             # http://localhost:8000/docs
make dashboard                       # http://localhost:8501
make test
```

## API

Interactive docs at `http://localhost:8000/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/predict` | Score one transaction |
| `POST` | `/predict/batch` | Score up to 1,000 transactions |
| `POST` | `/feedback` | Report the confirmed outcome of an earlier transaction |
| `GET` | `/stats` | Live counters: alerts, precision, recall, drift alarms, model version |
| `GET` | `/drift` | Drift alarms, detector firings, model switches, PSI per feature |
| `POST` | `/retrain` | Retrain on recent labels now (switches only if better) |
| `GET` | `/health` | Liveness check |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"transaction_id": "t-1001", "Amount": 129.99, "V1": -1.36, "V2": -0.07, ... "V28": -0.02}'
```
```json
{"transaction_id": "t-1001", "score": 15.62, "risk": 1.0, "alert": true,
 "threshold": 2.93, "reasons": ["V14", "V12", "V10"], "model_version": "dg-20261207110040",
 "latency_ms": 0.3}
```
```bash
curl -X POST localhost:8000/feedback -H "Content-Type: application/json" \
     -d '{"transaction_id": "t-1001", "is_fraud": true}'
```

Scoring plus learning from feedback takes about **0.25 ms per transaction** in-process on a laptop CPU.

## Results

Offline benchmark on the 198,609 transactions that come after the training period
(time-ordered replay, 6-hour chargeback delay, 0.5 % alert budget). A sudden change in fraud
behaviour is injected a third of the way in. PR-AUC is the main metric because only 0.17 % of
transactions are fraud. Cost = lost fraud amount + €5 per false alert, relative to catching nothing.

| Fraud behaviour | Approach | PR-AUC | Frauds caught (alerts) | Cost ratio ↓ |
|---|---|---|---|---|
| Sudden change | Static model (train once) | 0.655 | 75.1 % | 0.430 |
| | Retrain every 20k transactions | 0.716 | **81.8 %** | **0.418** |
| | **DriftGuard** | **0.720** | 77.7 % | 0.420 |
| Gradual change | Static model | 0.666 | 76.2 % | 0.428 |
| | Retrain every 20k transactions | **0.702** | **80.7 %** | **0.401** |
| | **DriftGuard** | 0.670 | 75.5 % | 0.435 |
| No change | Static model | **0.751** | 78.8 % | 0.421 |
| | Retrain every 20k transactions | 0.739 | **80.3 %** | **0.397** |
| | **DriftGuard** | 0.750 | 79.6 % | 0.414 |

*One run per row (seed 0); full numbers in `results/benchmark.csv`. Reproduce with `make benchmark`. "Frauds caught" = share of frauds that were alerted under the 0.5 % budget.*

**What this shows, honestly:** adapting clearly beats a model that is never updated once fraud
behaviour changes (+10 % PR-AUC after a sudden change). DriftGuard ranks frauds best after a
sudden change, but plain scheduled retraining is a strong baseline and wins on the gradual
scenario and on cost. With a 6-hour chargeback delay, any approach can only learn the new
pattern hours after it starts; the drift alarms mainly decide *when* to retrain. Making the
detectors fire less often on normal day/night variation is the clearest next improvement.

In the live replay through the service (same sudden-change stream), DriftGuard raised alerts on
0.53 % of transactions, caught 214 of 269 frauds (80 %), and replaced its model 6 times, each
time only after the new model won on recent held-out data.

**Leakage check** (`python -m driftguard.leakage_demo`): oversampling before a random split
reports PR-AUC **1.00**; the same model evaluated honestly on later transactions scores **0.81**.

## Project structure

```
driftguard/            core library
  service.py           real-time scoring service (score, feedback, retrain, stats)
  train.py             training CLI → artifacts/model.joblib
  models.py            LightGBM batch model, River online tree, label buffer
  detectors.py         drift-detection ensemble with voting
  monitoring.py        PSI data-drift monitor
  replay.py            replays unseen transactions as a live feed (dashboard)
  driftguard.py        the same system in simulation form for the offline benchmark
  baselines.py         static model, periodic retraining, pure online learners
  run_experiments.py   offline benchmark
  data.py              time-ordered splitting and drift simulation
  leakage_demo.py      shows how leakage inflates scores
api/main.py            FastAPI app
dashboard/app.py       Streamlit dashboard
tests/                 pytest suite (runs on synthetic data, no download needed)
notebooks/             Colab notebook for running the benchmark in the cloud
```

## Design decisions

* **Hybrid batch + online model.** Gradient boosting is strong but static; a Hoeffding tree
  adapts per label but is weaker on its own. Blending gives accuracy now and adaptability later.
* **Validated model switching.** Retraining is triggered by drift alarms, but a new model goes
  live only if it wins on a time-ordered hold-out. This makes false alarms cheap.
* **Alert threshold re-computed with current weights.** When the blend weights change after an
  alarm, past scores are re-weighted before computing the threshold; otherwise alert volume spikes.
* **PSI as a warning, not a trigger.** Card data shifts strongly with the time of day, so input
  drift alone produced too many false alarms in testing. It is shown on the dashboard instead.

## Limitations

* The dataset has anonymised PCA features (V1–V28) and covers only two days, so the change in
  fraud behaviour and the label delays are simulated.
* The service keeps state in memory in a single process. A production version would put
  pending transactions and labels in a database (e.g. Redis/Postgres) and the model in a registry.

## Tech stack

Python · LightGBM · River (online learning) · scikit-learn · FastAPI · Streamlit · Plotly ·
Docker · GitHub Actions · pytest
