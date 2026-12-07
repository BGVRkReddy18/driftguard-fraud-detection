"""Real-time fraud scoring service.

This is the production-facing side of DriftGuard. It wraps the same building blocks used in the
offline simulation (gradient-boosted batch model + online Hoeffding Adaptive Tree + drift
ensemble) behind three calls:

    svc = FraudService.train(X, y, feature_names, cfg)      # or FraudService.load(path)
    res = svc.score(transaction)            # -> fraud score, alert yes/no, top reasons
    svc.feedback(transaction_id, is_fraud)  # confirmed label arrives later (analyst / chargeback)

What happens behind the scenes
------------------------------
* Every transaction is scored by a blend of the batch model and the online model.
* An alert is raised when the score is in the top ``alert_rate`` of recent scores (a fixed
  daily review budget for the fraud team).
* When a confirmed label comes back, the online model learns from it immediately and the drift
  detectors are updated with whether the earlier decision was right.
* When the drift ensemble raises an alarm, the online model gets more weight straight away, and a
  candidate batch model is retrained on recent labelled data. The candidate replaces the live
  model only if it is better on a time-ordered hold-out set.
* Input-data drift is tracked per feature with PSI for the dashboard.
"""
from __future__ import annotations
import threading
import time
from collections import OrderedDict, deque
from dataclasses import asdict

import numpy as np

from .config import Config
from .data import FEATURES, V_COLS
from .detectors import DriftEnsemble
from .metrics import safe_ap
from .models import BatchModel, OnlineHAT, warm_start, logit
from .monitoring import PSIMonitor

MODEL_VERSION_PREFIX = "dg"


def to_vector(txn: dict) -> np.ndarray:
    """Transaction dict (V1..V28, Amount) -> model feature vector (V1..V28, Amount_log)."""
    try:
        v = [float(txn[c]) for c in V_COLS]
        amount = float(txn["Amount"])
    except KeyError as e:
        raise ValueError(f"missing field {e.args[0]}") from None
    if amount < 0:
        raise ValueError("Amount must be >= 0")
    return np.array(v + [np.log1p(amount)], dtype=np.float64)


class FraudService:
    """Thread-safe online fraud scorer with delayed-feedback learning and drift adaptation."""

    def __init__(self, cfg: Config | None = None, seed: int = 0):
        self.cfg = cfg or Config()
        self.seed = seed
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, X, y, feature_names=FEATURES, cfg: Config | None = None, seed: int = 0,
              val_frac: float = 0.2, log=print):
        """Fit on time-ordered historical data (oldest first). The newest `val_frac` is held out
        to calibrate score normalisation and the initial alert threshold."""
        svc = cls(cfg, seed)
        c = svc.cfg
        X, y = np.asarray(X, float), np.asarray(y, int)
        cut = int((1 - val_frac) * len(y))
        X_fit, y_fit, X_val, y_val = X[:cut], y[:cut], X[cut:], y[cut:]
        svc.names = list(feature_names)
        t0 = time.time()
        log(f"training batch model on {len(y_fit):,} rows ({int(y_fit.sum())} frauds)")
        svc.batch = BatchModel(c, seed).fit(X_fit, y_fit)
        lb = svc.batch.predict_logit(X_val)
        log("warm-starting the online model")
        svc.online = OnlineHAT(svc.names, np.arange(len(svc.names)), c, seed, c.online_pos_weight)
        warm_start(svc.online, X_fit, y_fit, c.warm_legit, seed)
        lo = logit([svc.online.predict(x) for x in X_val])
        warm_start(svc.online, X_val, y_val, c.warm_legit, seed)
        svc.norm = {"b": (float(lb.mean()), float(lb.std() + 1e-9)),
                    "o": (float(lo.mean()), float(lo.std() + 1e-9))}
        zc = svc.cfg.z_clip
        val_z = np.column_stack([(lb - svc.norm["b"][0]) / svc.norm["b"][1],
                                 np.clip((lo - svc.norm["o"][0]) / svc.norm["o"][1], -zc, zc)])
        val_scores = val_z @ np.array(svc._weights_for(0.0))
        svc.validation = {
            "rows": int(len(y_val)), "frauds": int(y_val.sum()),
            "pr_auc_batch": safe_ap(y_val, lb), "pr_auc_blend": safe_ap(y_val, val_scores)}
        svc.psi = PSIMonitor(X, svc.names, c.psi_bins, c.psi_window)
        svc.trained_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        svc.train_seconds = round(time.time() - t0, 1)
        svc.version = f"{MODEL_VERSION_PREFIX}-{time.strftime('%Y%m%d%H%M%S')}"
        svc._reset_runtime(val_z)
        log(f"done in {svc.train_seconds}s, validation PR-AUC {svc.validation['pr_auc_blend']:.3f}")
        return svc

    def _reset_runtime(self, val_z):
        c = self.cfg
        self.recent_z = deque([tuple(r) for r in np.asarray(val_z)[-c.thr_window:]], maxlen=c.thr_window)
        self.boost = 0.0
        self._update_threshold()
        self.det = DriftEnsemble(c, seed=self.seed)
        self.pending = OrderedDict()             # txn id -> (x, alerted)   (awaiting a label)
        self.labelled = deque(maxlen=c.recent_window)   # (x, y) of confirmed transactions
        self.events = deque(maxlen=200)          # drift alarms, model switches (for the dashboard)
        self.n_scored = self.n_alerts = self.n_feedback = 0
        self.n_tp = self.n_fp = self.n_fn = 0
        self.model_switches = 0
        self.retrain_pending_since = None        # set by a drift alarm until a retrain happens
        self._next_id = 0

    # ------------------------------------------------------------------ scoring
    def _weights_for(self, boost):
        c = self.cfg
        wb, wo = c.w_batch, c.w_online + c.w_feedback
        shift = c.boost_shift * boost * wb
        return wb - shift, wo + shift

    def _weights(self):
        return self._weights_for(self.boost)

    def _update_threshold(self):
        """Alert threshold = top `alert_rate` quantile of recent scores, re-computed with the
        current blend weights (so a weight change after a drift alarm cannot flood alerts)."""
        Z = np.asarray(self.recent_z)
        self.threshold = float(np.quantile(Z @ np.array(self._weights()), 1 - self.cfg.alert_rate))

    def score(self, txn: dict, txn_id: str | None = None) -> dict:
        x = to_vector(txn)
        with self.lock:
            zb = (float(self.batch.predict_logit(x[None, :])[0]) - self.norm["b"][0]) / self.norm["b"][1]
            zo = (float(logit(self.online.predict(x))) - self.norm["o"][0]) / self.norm["o"][1]
            zo = float(np.clip(zo, -self.cfg.z_clip, self.cfg.z_clip))
            wb, wo = self._weights()
            s = wb * zb + wo * zo
            alert = s > self.threshold
            # bookkeeping
            if txn_id is None:
                txn_id = f"tx-{self._next_id}"
            self._next_id += 1
            self.pending[str(txn_id)] = (x, bool(alert))
            while len(self.pending) > self.cfg.max_pending:
                self.pending.popitem(last=False)
            self.recent_z.append((zb, zo))
            self.n_scored += 1
            self.n_alerts += int(alert)
            if self.n_scored % self.cfg.thr_update == 0:
                self._update_threshold()
            self.det.feed_score(zb, self.n_scored)
            if self.det.poll(self.n_scored):
                self._on_alarm("score distribution changed")
            self.psi.update(x)
            self.boost *= 0.5 ** (1.0 / self.cfg.boost_halflife)
            prob = float(1 / (1 + np.exp(-(s - self.threshold))))   # 0.5 at the alert threshold
        return {"transaction_id": str(txn_id), "score": round(float(s), 4),
                "risk": round(prob, 4), "alert": bool(alert),
                "threshold": round(self.threshold, 4),
                "reasons": self._reasons(x) if alert else [],
                "model_version": self.version}

    def _reasons(self, x, k=3):
        """Top features pushing this transaction towards fraud (gain-weighted deviation)."""
        m = self.batch.model
        imp = getattr(m, "feature_importances_", None)
        if imp is None:
            return []
        imp = np.asarray(imp, float)
        idx = self.batch.feat_idx
        dev = np.abs(x[idx] - self.psi.ref_median[idx]) / self.psi.ref_scale[idx]
        top = np.argsort(-(imp * dev))[:k]
        return [self.names[idx[j]] for j in top]

    # ----------------------------------------------------------------- feedback
    def feedback(self, txn_id: str, is_fraud: bool) -> dict:
        """Confirmed outcome of an earlier scored transaction."""
        with self.lock:
            item = self.pending.pop(str(txn_id), None)
            if item is None:
                return {"accepted": False, "reason": "unknown or already labelled transaction id"}
            x, alerted = item
            y = int(bool(is_fraud))
            self.n_feedback += 1
            self.n_tp += int(alerted and y == 1)
            self.n_fp += int(alerted and y == 0)
            self.n_fn += int((not alerted) and y == 1)
            err = float(alerted != bool(y))
            if self.cfg.detector_signal == "miss":
                if y == 1:
                    self.det.feed_label(0.0 if alerted else 1.0, self.n_scored)
            else:
                self.det.feed_label(err, self.n_scored)
            if alerted:
                self.det.feed_feedback(0.0 if y == 1 else 1.0, self.n_scored)
            self.online.learn(x, y)
            self.labelled.append((x, y))
            alarm = self.det.poll(self.n_scored)
            if alarm:
                self._on_alarm("prediction errors increased")
            elif self.retrain_pending_since is not None and self.n_feedback % self.cfg.retry_every == 0:
                if self.n_scored - self.retrain_pending_since > self.cfg.max_pending:
                    self.retrain_pending_since = None
                else:
                    self._try_retrain()
        return {"accepted": True, "drift_alarm": bool(alarm)}

    # ---------------------------------------------------------------- adaptation
    def _on_alarm(self, why):
        self.boost = 1.0
        self._update_threshold()
        votes = self.det.alarm_votes[-1] if self.det.alarm_votes else ()
        self.events.append({"type": "drift_alarm", "at_transaction": self.n_scored,
                            "detectors": list(votes), "reason": why, "time": time.time()})
        self.retrain_pending_since = self.n_scored
        self._try_retrain()

    def _try_retrain(self):
        r = self.retrain()
        if "type" in r:                          # a candidate was trained (switched or rejected)
            self.retrain_pending_since = None

    def retrain(self, force: bool = False) -> dict:
        """Train a candidate batch model on recent confirmed labels; switch only if it is better
        on the newest 25 % (time-ordered hold-out)."""
        c = self.cfg
        with self.lock:
            if len(self.labelled) < c.min_train:
                return {"switched": False, "reason": f"need {c.min_train} labelled rows, have {len(self.labelled)}"}
            X = np.array([a for a, _ in self.labelled])
            y = np.array([b for _, b in self.labelled])
            cut = int(0.75 * len(y))
            if y[:cut].sum() < 5 or y[cut:].sum() < c.hold_min_frauds:
                return {"switched": False, "reason": "not enough confirmed frauds yet"}
            cand = BatchModel(c, self.seed).fit(X[:cut], y[:cut])
            ap_c = safe_ap(y[cut:], cand.predict_proba(X[cut:]))
            ap_cur = safe_ap(y[cut:], self.batch.predict_proba(X[cut:]))
            better = ap_c > ap_cur + c.switch_margin
            if better or force:
                self.batch = BatchModel(c, self.seed).fit(X, y)
                lz = cand.predict_logit(X[cut:])
                self.norm["b"] = (float(lz.mean()), float(lz.std() + 1e-9))
                self.det.reset_score_detectors()
                self.model_switches += 1
                self.version = f"{MODEL_VERSION_PREFIX}-{time.strftime('%Y%m%d%H%M%S')}-r{self.model_switches}"
            ev = {"type": "model_switch" if (better or force) else "retrain_rejected",
                  "at_transaction": self.n_scored,
                  "reason": f"new model PR-AUC {ap_c:.3f} vs live {ap_cur:.3f} on recent data",
                  "pr_auc_live": round(ap_cur, 4),
                  "pr_auc_candidate": round(ap_c, 4), "time": time.time()}
            self.events.append(ev)
            return {"switched": bool(better or force), **ev}

    # ------------------------------------------------------------------- status
    def stats(self) -> dict:
        with self.lock:
            labelled_alerts = self.n_tp + self.n_fp
            frauds = self.n_tp + self.n_fn
            psi = self.psi.psi()
            top_psi = sorted(psi.items(), key=lambda kv: -kv[1])[:5]
            wb, wo = self._weights()
            return {
                "model_version": self.version, "trained_at": self.trained_at,
                "transactions_scored": self.n_scored, "alerts": self.n_alerts,
                "alert_rate": round(self.n_alerts / max(self.n_scored, 1), 5),
                "labels_received": self.n_feedback, "awaiting_label": len(self.pending),
                "precision": round(self.n_tp / labelled_alerts, 4) if labelled_alerts else None,
                "recall": round(self.n_tp / frauds, 4) if frauds else None,
                "drift_alarms": len(self.det.alarms), "model_switches": self.model_switches,
                "weights": {"batch": round(wb, 3), "online": round(wo, 3)},
                "threshold": round(self.threshold, 4),
                "data_drift_psi_top": [{"feature": f, "psi": round(v, 4),
                                        "status": "shift" if v > self.cfg.psi_warn else "ok"}
                                       for f, v in top_psi],
                "validation": self.validation,
            }

    def drift(self) -> dict:
        with self.lock:
            return {"alarms": self.det.log()["alarms"][-50:],
                    "detector_flags": self.det.log()["flags"][-200:],
                    "events": list(self.events),
                    "psi": self.psi.psi(), "psi_warn": self.cfg.psi_warn}

    # -------------------------------------------------------------- persistence
    def save(self, path: str):
        import joblib
        with self.lock:
            lock, self.lock = self.lock, None
            try:
                joblib.dump({"service": self, "config": asdict(self.cfg)}, path, compress=3)
            finally:
                self.lock = lock

    @classmethod
    def load(cls, path: str) -> "FraudService":
        import joblib
        svc = joblib.load(path)["service"]
        svc.lock = threading.RLock()
        return svc
