"""DriftGuard: leakage-free hybrid batch-online fraud detector with ensemble drift detection.

Architecture
--------------------------------
  scores   : z_b (batch GBM)  +  z_o (online Hoeffding Adaptive Tree, learns every matured label)
             +  z_f (feedback tree, learns only analyst-investigated alerts)
             blended as a weighted sum of standardised logits.
  monitors : ADWIN / EDDM / HDDM_A on delayed fraud labels (miss indicator), ADWIN on analyst
             feedback (false-alert rate), KSWIN on the label-free score stream;
             k-of-n voting with cool-down.
  on alarm : (1) boost: shift weight from the (stale) batch model to the online models,
             (2) adaptive feature re-selection on recent matured labels,
             (3) candidate batch model retrained on recent data and *switched in only if it beats
                 the current one on a time-ordered hold-out*,
             (4) a fresh shadow Hoeffding tree is trained in parallel and promoted if it beats the
                 incumbent on prequential matured labels.
Only labels that have actually matured are ever used for training or model selection.
"""
from __future__ import annotations
import copy
from collections import deque
import numpy as np

from .detectors import DriftEnsemble
from .features import reselect_features
from .metrics import safe_ap
from .models import BatchModel, OnlineHAT, LabelBuffer, BlockScorer, warm_start, logit


class DriftGuard(BlockScorer):
    def __init__(self, cfg, seed=0, name="DriftGuard", ensemble=True, reselect=True, switch=True,
                 use_feedback=True, use_online=True, use_batch=True):
        assert use_batch or use_online
        self.cfg, self.seed, self.name = cfg, seed, name
        self.ensemble, self.reselect, self.switch = ensemble, reselect, switch
        self.use_feedback = use_feedback and use_online
        self.use_online, self.use_batch = use_online, use_batch
        self.batch = self.online = self.fb = self.shadow = None
        self.det = None
        self.norm = {}
        self.boost = 0.0
        self.decay = 0.5 ** (1.0 / cfg.boost_halflife)
        self.switches, self.rejected, self.promotions, self.selected = [], [], [], []
        self.pending, self.pending_since, self.n_lab = False, 0, 0
        self.val_scores = np.array([])

    # ------------------------------------------------------------------ setup
    def _base_weights(self):
        c = self.cfg
        w = {}
        if self.use_batch:
            w["b"] = c.w_batch
        if self.use_online:
            w["o"] = c.w_online
        if self.use_feedback:
            w["f"] = c.w_feedback
        tot = sum(w.values())
        return {k: v / tot for k, v in w.items()}

    def _weights(self):
        w = self._base_weights()
        if "b" in w and len(w) > 1 and self.boost > 1e-3:
            shift = self.cfg.boost_shift * self.boost * w["b"]
            others = sum(v for k, v in w.items() if k != "b")
            for k in list(w):
                if k != "b":
                    w[k] += shift * w[k] / others
            w["b"] -= shift
        return w

    def fit_initial(self, S):
        cfg = self.cfg
        self.names = S.feature_names
        self.all_idx = np.arange(len(self.names))
        val_z = {}
        if self.use_batch:
            self.batch = BatchModel(cfg, self.seed).fit(S.X_fit, S.y_fit)
            lb = self.batch.predict_logit(S.X_val)
            self.norm["b"] = (float(lb.mean()), float(lb.std() + 1e-9))
            val_z["b"] = (lb - self.norm["b"][0]) / self.norm["b"][1]
        if self.use_online:
            self.online = OnlineHAT(self.names, self.all_idx, cfg, self.seed, cfg.online_pos_weight)
            warm_start(self.online, S.X_fit, S.y_fit, cfg.warm_legit, self.seed)
            lo = logit([self.online.predict(x) for x in S.X_val])
            self.norm["o"] = (float(lo.mean()), float(lo.std() + 1e-9))
            val_z["o"] = (lo - self.norm["o"][0]) / self.norm["o"][1]
            warm_start(self.online, S.X_val, S.y_val, cfg.warm_legit, self.seed)   # then learn val
            if self.use_feedback:
                self.fb = copy.deepcopy(self.online)
                self.norm["f"], val_z["f"] = self.norm["o"], val_z["o"]
        w = self._base_weights()
        self.val_scores = sum(w[k] * val_z[k] for k in w)

    def attach(self, X):
        cfg = self.cfg
        self._init_cache(X)
        self.buf = LabelBuffer(len(X), window=cfg.recent_window)
        self.zh = np.zeros((len(X), 3))      # per-model standardised scores (b, o, f)
        self.thr_dirty = False
        if self.ensemble:
            self.det = DriftEnsemble(cfg, seed=self.seed)
        else:
            self.det = DriftEnsemble(cfg, names=("adwin",), vote_k=1, seed=self.seed)

    @property
    def alarms(self):
        return self.det.alarms if self.det is not None else []

    def info(self):
        return dict(n_alarms=len(self.alarms), n_switches=len(self.switches),
                    n_rejected=len(self.rejected), n_promotions=len(self.promotions),
                    batch_backend=self.batch.backend if self.batch else None)

    # ---------------------------------------------------------------- scoring
    def score(self, i, x, t):
        z = {}
        cfg_zc = self.cfg.z_clip
        if self.use_batch:
            m, sd = self.norm["b"]
            z["b"] = (float(self._batch_score(self.batch, i)) - m) / sd
        if self.use_online:
            m, sd = self.norm["o"]
            z["o"] = float(np.clip((float(logit(self.online.predict(x))) - m) / sd, -cfg_zc, cfg_zc))
        if self.use_feedback:
            m, sd = self.norm["f"]
            z["f"] = float(np.clip((float(logit(self.fb.predict(x))) - m) / sd, -cfg_zc, cfg_zc))
        w = self._weights()
        s = sum(w[k] * z[k] for k in z)
        self.zh[i] = (z.get("b", 0.0), z.get("o", 0.0), z.get("f", 0.0))
        if self.det.has_score_detector:
            self.det.feed_score(z.get("b", s), i)      # label-free monitor on the batch score
        if self.det.poll(i):
            self._on_alarm(i)
        self.boost *= self.decay
        return float(s)

    # --------------------------------------------------------------- learning
    def learn(self, j, y, src, pos, alerted):
        cfg = self.cfg
        x = self.Xs[j]
        self.n_lab += 1
        # 1) drift monitoring on matured labels
        if cfg.detector_signal == "miss":
            if y == 1:
                self.det.feed_label(0.0 if alerted else 1.0, pos)
        else:
            self.det.feed_label(float(bool(alerted) != bool(y)), pos)
        if src == "feedback":
            self.det.feed_feedback(0.0 if y == 1 else 1.0, pos)
        if self.det.poll(pos):
            self._on_alarm(pos)
        # 2) shadow tree: predict-then-learn on the matured label
        if self.shadow is not None:
            s_main = self.online.predict(x) if self.online is not None else 0.0
            self.sh_win.append((float(y), s_main, self.shadow.predict(x)))
            self.shadow.learn(x, y)
            self.shadow_age += 1
            if self.shadow_age % cfg.eval_every == 0:
                self._maybe_promote(pos)
        # 3) online learners
        if self.use_online:
            self.online.learn(x, y)
            if self.use_feedback and src == "feedback":
                self.fb.learn(x, y)
        # 4) labelled buffer
        self.buf.add(j, int(y))
        # 5) pending adaptation (not enough matured data when the alarm fired)
        if self.pending:
            if pos - self.pending_since > cfg.max_pending:
                self.pending = False
            elif self.n_lab % cfg.retry_every == 0 and self._adapt(pos):
                self.pending = False

    # ------------------------------------------------------------- adaptation
    def window_scores(self, a, b):
        """Past scores re-computed with the *current* blend weights, so that the alert threshold
        stays consistent with the scores it is compared to after the weights change."""
        self.thr_dirty = False
        w = self._weights()
        return self.zh[a:b] @ np.array([w.get("b", 0.0), w.get("o", 0.0), w.get("f", 0.0)])

    def _on_alarm(self, pos):
        self.boost = 1.0
        self.thr_dirty = True
        if self.switch:
            self.pending, self.pending_since = True, pos
            if self._adapt(pos):
                self.pending = False

    def _adapt(self, pos):
        cfg = self.cfg
        idx, old = self.buf.indices(recent=cfg.recent_window, min_frauds=cfg.min_frauds)
        if len(idx) < cfg.min_train:
            return False
        y = self.buf.y[idx].astype(int)
        cut = int(0.75 * len(idx))                       # time-ordered hold-out (newest 25%)
        tr, ho, yt, yh = idx[:cut], idx[cut:], y[:cut], y[cut:]
        if yt.sum() < max(cfg.min_frauds // 2, 5) or yh.sum() < cfg.hold_min_frauds:
            return False
        sel = (reselect_features(self.Xs[tr], yt, cfg.k_features, self.seed + len(self.selected))
               if self.reselect else self.all_idx)
        self.selected.append((pos, [int(k) for k in sel]))

        if self.use_batch:
            w = np.where(yt == 1, cfg.pos_weight, 1.0)
            w[old[:cut] & (yt == 1)] *= cfg.old_fraud_weight
            cand = BatchModel(cfg, self.seed).fit(self.Xs[tr], yt, w, sel)
            p_c = cand.predict_proba(self.Xs[ho])
            ap_c = safe_ap(yh, p_c)
            ap_cur = safe_ap(yh, self.batch.predict_proba(self.Xs[ho]))
            if ap_c > ap_cur + cfg.switch_margin:
                wa = np.where(y == 1, cfg.pos_weight, 1.0)
                wa[old & (y == 1)] *= cfg.old_fraud_weight
                self.batch = BatchModel(cfg, self.seed).fit(self.Xs[idx], y, wa, sel)
                lz = cand.predict_logit(self.Xs[ho])
                self.norm["b"] = (float(lz.mean()), float(lz.std() + 1e-9))
                self.invalidate()
                if self.det.has_score_detector:
                    self.det.reset_score_detectors()
                self.switches.append(dict(pos=pos, ap_cur=ap_cur, ap_cand=ap_c, k=len(sel)))
            else:
                self.rejected.append(dict(pos=pos, ap_cur=ap_cur, ap_cand=ap_c))

        if self.use_online:
            sh = OnlineHAT(self.names, sel, cfg, self.seed + 7, cfg.online_pos_weight)
            warm_start(sh, self.Xs[idx], y, cfg.shadow_replay_legit, self.seed)
            self.shadow, self.shadow_age = sh, 0
            self.sh_win = deque(maxlen=cfg.eval_window)
        return True

    def _maybe_promote(self, pos):
        cfg = self.cfg
        if self.shadow_age > cfg.max_probation:
            self.shadow = None
            return
        if self.shadow_age < cfg.min_probation:
            return
        arr = np.asarray(self.sh_win, dtype=float)
        if arr[:, 0].sum() < cfg.min_eval_frauds:
            return
        ap_m, ap_s = safe_ap(arr[:, 0], arr[:, 1]), safe_ap(arr[:, 0], arr[:, 2])
        if ap_s > ap_m + cfg.promote_margin:
            self.online, self.shadow = self.shadow, None
            self.promotions.append(dict(pos=pos, ap_main=ap_m, ap_shadow=ap_s))
