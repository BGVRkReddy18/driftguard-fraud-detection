"""Prequential (test-then-train) evaluation with verification latency.

For every transaction i (in time order):
  1. all labels that have matured by time t_i are delivered to the model (learn);
  2. the model scores x_i *before* its label is known;
  3. the transaction is an alert if its score exceeds a rolling threshold computed from *past*
     scores only (fixed analyst budget `alert_rate`);
  4. its label is scheduled to arrive after `feedback_delay` (alerts, investigated by analysts)
     or `label_delay` (all others, e.g. chargebacks).
No label is ever visible before it has matured, and no future score influences a decision.
"""
from __future__ import annotations
import heapq
import time
from dataclasses import dataclass, field
import numpy as np

from .config import Config
from .metrics import full_report


@dataclass
class RunResult:
    scores: np.ndarray
    alerts: np.ndarray
    alarms: list
    runtime_s: float
    events: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    fit_time_s: float = 0.0


def run_stream(model, S, cfg: Config, label_delay_s=None, feedback_delay_s=None, record_events=False):
    delay = cfg.label_delay_s if label_delay_s is None else label_delay_s
    fb_delay = cfg.feedback_delay_s if feedback_delay_s is None else feedback_delay_s
    model.attach(S.X)
    n = S.n
    scores = np.empty(n)
    alerts = np.zeros(n, dtype=bool)
    heap, events = [], []
    vs = np.asarray(model.val_scores)
    thr = float(np.quantile(vs, 1.0 - cfg.alert_rate)) if len(vs) else np.inf
    t0 = time.perf_counter()
    for i in range(n):
        t = S.t[i]
        while heap and heap[0][0] <= t:
            _, j, src = heapq.heappop(heap)
            a = bool(alerts[j])
            model.learn(j, int(S.y[j]), src, i, a)
            if record_events:
                events.append((i, j, a))
        s = model.score(i, S.X[i], t)
        scores[i] = s
        if i >= cfg.thr_window and (i % cfg.thr_update == 0 or getattr(model, "thr_dirty", False)):
            win = (model.window_scores(i - cfg.thr_window, i) if hasattr(model, "window_scores")
                   else scores[i - cfg.thr_window:i])
            thr = float(np.quantile(win, 1.0 - cfg.alert_rate))
        a = s > thr
        alerts[i] = a
        heapq.heappush(heap, (t + (fb_delay if a else delay), i, "feedback" if a else "delayed"))
    runtime = time.perf_counter() - t0
    info = model.info() if hasattr(model, "info") else {}
    return RunResult(scores, alerts, list(model.alarms), runtime, events, info)


def evaluate(model, S, cfg, **kw):
    """Fit on the initial window, run the stream, return (metrics dict, RunResult)."""
    t0 = time.perf_counter()
    model.fit_initial(S)
    fit_t = time.perf_counter() - t0
    res = run_stream(model, S, cfg, **kw)
    res.fit_time_s = fit_t
    rep = full_report(S, res.scores, res.alerts, res.alarms, cfg, res.runtime_s)
    rep["fit_time_s"] = fit_t
    rep.update({k: v for k, v in res.info.items()})
    return rep, res


def measure_memory(factory, S, cfg, n_tx=20000):
    """Peak Python heap (MB) while fitting and streaming the first `n_tx` transactions."""
    import tracemalloc
    import copy
    S2 = copy.copy(S)
    for f in ("X", "y", "t", "amt", "strength"):
        setattr(S2, f, getattr(S, f)[:n_tx])
    tracemalloc.start()
    model = factory()
    model.fit_initial(S2)
    run_stream(model, S2, cfg)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6
