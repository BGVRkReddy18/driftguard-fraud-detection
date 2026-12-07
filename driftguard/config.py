"""Central configuration. Every hyper-parameter of the system lives here."""
from __future__ import annotations
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # ------------------------------------------------------------------ data
    data_path: str = "creditcard.csv"
    drop_duplicates: bool = True        # ULB has 1,081 exact duplicate rows
    train_frac: float = 0.30            # first 30% (by time) = initial batch window
    val_frac_of_train: float = 0.20     # last 20% of that window = validation (time-ordered)
    stream_frac: float = 1.0            # use only the first x% of the stream (quick runs)

    # ------------------------------------------------- synthetic drift injection
    drift_start_frac: float = 0.35      # sudden / gradual drift start (fraction of stream)
    gradual_len_frac: float = 0.20      # length of the gradual transition
    recurring_len_frac: float = 0.15    # length of each on/off segment (recurring)
    n_mimic_features: int = 8           # fraud mimicry: most discriminative V-features
    n_shift_features: int = 6           # covariate shift on other V-features
    mimic_alpha: float = 0.6            # fraud moves 60% of the way to the legit mean
    shift_sigma: float = 0.5            # covariate shift in std-devs of legit class
    detect_tol_frac: float = 0.12       # a drift must be flagged within 12% of stream length

    # ------------------------------------------------------------ label delay
    label_delay_s: float = 6 * 3600     # non-alerted transactions: label after 6 h (chargeback)
    feedback_delay_s: float = 3600      # alerted transactions: analyst label after 1 h

    # ------------------------------------------------------------- alerting
    alert_rate: float = 0.005           # analyst budget: top-0.5% scores are alerts
    thr_window: int = 5000              # rolling window used for the alert threshold
    thr_update: int = 100
    fa_cost: float = 5.0                # cost of one false alert (analyst review)
    recall_k: tuple = (0.001, 0.005, 0.01)
    recall_block: int = 5000

    # --------------------------------------------------------- base learners
    pos_weight: float = 20.0            # cost-sensitive weight (batch learners)
    online_pos_weight: float = 20.0     # cost-sensitive weight (online learners)
    batch_backend: str = "auto"         # auto | lightgbm | sklearn
    n_estimators: int = 300
    learning_rate: float = 0.05
    num_leaves: int = 31
    n_jobs: int = 2                     # LightGBM threads (-1 = all cores is ~100x slower when the CPU is shared)
    hat_grace_period: int = 100
    hat_delta: float = 1e-5
    hat_max_size_mb: float = 50.0
    warm_legit: int = 20000             # legit rows replayed to warm-start online trees

    # -------------------------------------------------------- drift ensemble
    detectors: tuple = ("adwin", "eddm", "hddm", "fbprec", "kswin")
    detector_signal: str = "error"      # error: all matured errors (incl. 1 h analyst feedback) | miss
    vote_k: int = 1                     # >= k detectors must fire ...
    vote_window: int = 2000             # ... within this many transactions
    cooldown: int = 10000               # ignore new alarms for this many transactions
    adwin_delta: float = 0.002
    kswin_alpha: float = 1e-4
    kswin_window: int = 1000
    kswin_stat: int = 200
    fbprec_delta: float = 0.002         # ADWIN on analyst feedback (false-alert indicator)
    psi_bins: int = 10                  # input-drift monitor: quantile bins from training data
    psi_window: int = 20000             # ... PSI computed on the latest n transactions (~3 h)
    psi_warn: float = 0.2               # PSI > 0.2 = significant shift (industry rule of thumb)

    # ------------------------------------------------- DriftGuard adaptation
    w_batch: float = 0.80               # base blend weights (standardised log-odds)
    w_online: float = 0.15
    w_feedback: float = 0.05
    z_clip: float = 3.0                 # online-tree scores are clipped to +-z_clip (they are spiky)
    boost_shift: float = 0.30           # after an alarm: shift 30% of batch weight to online
    boost_halflife: int = 10000         # ... decaying with this half-life (transactions)
    recent_window: int = 40000          # matured labelled samples used for retraining
    min_frauds: int = 60
    min_train: int = 5000
    hold_min_frauds: int = 6
    old_fraud_weight: float = 0.5
    k_features: int = 20                # adaptive feature re-selection: keep top-k
    switch_margin: float = 0.0          # candidate must beat current batch AP by this margin
    retry_every: int = 500
    max_pending: int = 60000
    shadow_replay_legit: int = 4000
    eval_window: int = 4000
    eval_every: int = 250
    min_probation: int = 3000
    max_probation: int = 30000
    min_eval_frauds: int = 6
    promote_margin: float = 0.02

    # --------------------------------------------------------------- baselines
    retrain_every: int = 20000          # periodic retraining period (transactions)
    arf_models: int = 10

    def to_dict(self):
        return asdict(self)
