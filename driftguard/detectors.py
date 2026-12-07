"""Ensemble of concept-drift detectors with k-of-n voting.

Three kinds of signals are monitored, ordered from slowest to fastest:

* label-based (ADWIN, EDDM, HDDM_A) -- fed when *delayed* labels mature. With
  ``signal="miss"`` they monitor the miss-indicator of the matured fraud labels (i.e. recall);
  with ``signal="error"`` they monitor the error indicator of all matured labels.
  Most of these labels arrive only after the chargeback delay (6 h by default).
* analyst feedback (FBPREC) -- ADWIN on the false-alert indicator of *investigated alerts*,
  whose labels arrive after the short feedback delay (1 h). A rising false-alert rate means
  frauds are no longer the highest-scored transactions.
* label-free, model output (KSWIN) -- a Kolmogorov-Smirnov window test on the model score stream.

Input-data drift (per-feature PSI) is tracked separately in ``monitoring.py``: on real card data
the feature distributions move a lot with the time of day, so it is reported on the dashboard
rather than used to trigger retraining.

An alarm is raised when at least ``vote_k`` distinct detectors fired within ``vote_window``
transactions; a ``cooldown`` suppresses repeated alarms. Every individual detector firing and
every ensemble alarm is logged (``flags``, ``alarms``) for the timeline figure.
"""
from __future__ import annotations
from .compat import make_detector, detector_update

LABEL_DETECTORS = ("adwin", "eddm", "hddm")
FEEDBACK_DETECTORS = ("fbprec",)
SCORE_DETECTORS = ("kswin",)


class DriftEnsemble:
    def __init__(self, cfg, names=None, vote_k=None, seed=0):
        self.cfg = cfg
        self.names = tuple(names if names is not None else cfg.detectors)
        self.vote_k = cfg.vote_k if vote_k is None else vote_k
        self.vote_window = cfg.vote_window
        self.cooldown = cfg.cooldown
        self.seed = seed
        self.dets = {n: make_detector(n, cfg, seed) for n in self.names}
        self.last_flag = {}
        self.cool_until = -1
        self.alarms = []
        self.alarm_votes = []    # detectors that voted for each alarm
        self.flags = []          # (position, detector): every individual firing

    # ----------------------------------------------------------------- inputs
    @property
    def has_score_detector(self) -> bool:
        return any(n in SCORE_DETECTORS for n in self.names)

    def feed_label(self, err: float, pos: int):
        for n in self.names:
            if n in LABEL_DETECTORS and detector_update(self.dets[n], err):
                self._flag(n, pos)

    def feed_feedback(self, false_alert: float, pos: int):
        """Outcome of an analyst-investigated alert (1 = false alert, 0 = confirmed fraud)."""
        for n in self.names:
            if n in FEEDBACK_DETECTORS and detector_update(self.dets[n], false_alert):
                self._flag(n, pos)

    def feed_score(self, s: float, pos: int):
        for n in self.names:
            if n in SCORE_DETECTORS and detector_update(self.dets[n], s):
                self._flag(n, pos)

    def reset_score_detectors(self):
        """Call after the scoring model is replaced (its score distribution changes)."""
        for n in self.names:
            if n in SCORE_DETECTORS:
                self.dets[n] = make_detector(n, self.cfg, self.seed)

    # ----------------------------------------------------------------- voting
    def _flag(self, name, pos):
        self.last_flag[name] = pos
        self.flags.append((pos, name))

    def poll(self, pos: int) -> bool:
        if pos < self.cool_until:
            return False
        votes = [n for n, p in self.last_flag.items() if pos - p <= self.vote_window]
        if len(votes) >= self.vote_k:
            self.alarms.append(pos)
            self.alarm_votes.append(tuple(sorted(votes)))
            self.cool_until = pos + self.cooldown
            self.last_flag.clear()
            return True
        return False

    def log(self):
        """Flags and alarms as plain lists (saved next to the results)."""
        return dict(flags=[(int(p), n) for p, n in self.flags],
                    alarms=[(int(p), "+".join(v)) for p, v in zip(self.alarms, self.alarm_votes)])
