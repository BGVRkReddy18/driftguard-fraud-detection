"""Compatibility layer over the `river` API (works across River releases).

River moved detectors between modules over time (e.g. EDDM / HDDM_A now live in
`river.drift.binary`, which is NOT imported automatically), ARF moved to `river.forest`,
and `update()` sometimes returns a tuple and sometimes sets `drift_detected`.
Everything version-specific is isolated here. If a detector cannot be found in the installed
River, a small built-in implementation is used so the program never crashes.
"""
from __future__ import annotations
import importlib
import math
import warnings

# name requested -> implementation actually used (filled by make_detector; saved with results)
DETECTOR_IMPLS: dict = {}


def _note_impl(requested, impl, fallback=False):
    if DETECTOR_IMPLS.get(requested) != impl:
        DETECTOR_IMPLS[requested] = impl
        if fallback:
            warnings.warn(f"[driftguard.compat] detector '{requested}' is not available in the "
                          f"installed River version; using '{impl}' instead. Results may differ slightly.",
                          RuntimeWarning, stacklevel=3)


def _require_river():
    try:
        import river  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("This component needs the `river` package: pip install river") from e


def _lookup(names, modules):
    """Return the first attribute in `names` found in any of `modules` (imported explicitly)."""
    for m in modules:
        try:
            mod = importlib.import_module(m)
        except Exception:
            continue
        for n in names:
            if hasattr(mod, n):
                return getattr(mod, n)
    return None


# ------------------------------------------------------------------ fallback detectors
class _FallbackHDDM_A:
    """Hoeffding-bound drift detector on the mean of a 0/1 stream (HDDM_A, one-sided: increase)."""

    def __init__(self, drift_confidence=0.001, min_n=30):
        self.conf, self.min_n = drift_confidence, min_n
        self._reset()
        self.drift_detected = False

    def _reset(self):
        self.n = self.s = 0.0
        self.n_min = self.s_min = 0.0

    def _eps1(self, n):
        return math.sqrt(math.log(1.0 / self.conf) / (2.0 * n))

    def update(self, x):
        self.drift_detected = False
        self.n += 1
        self.s += float(x)
        if self.n_min == 0 or (self.s / self.n + self._eps1(self.n)) <= (self.s_min / self.n_min + self._eps1(self.n_min)):
            self.n_min, self.s_min = self.n, self.s
        n2 = self.n - self.n_min
        if self.n_min >= self.min_n and n2 >= self.min_n:
            m1, m2 = self.s_min / self.n_min, (self.s - self.s_min) / n2
            eps = math.sqrt((1.0 / (2 * self.n_min) + 1.0 / (2 * n2)) * math.log(1.0 / self.conf))
            if m2 - m1 >= eps:
                self.drift_detected = True
                self._reset()


class _FallbackEDDM:
    """Early Drift Detection Method (Baena-Garcia et al., 2006) on a 0/1 error stream."""

    def __init__(self, beta=0.9, min_errors=30):
        self.beta, self.min_errors = beta, min_errors
        self._reset()
        self.drift_detected = False

    def _reset(self):
        self.t = self.last = self.k = 0
        self.mean = self.m2 = 0.0
        self.p_max = 0.0

    def update(self, x):
        self.drift_detected = False
        self.t += 1
        if not x:
            return
        d = self.t - self.last
        self.last = self.t
        self.k += 1
        delta = d - self.mean
        self.mean += delta / self.k
        self.m2 += delta * (d - self.mean)
        if self.k >= self.min_errors:
            std = math.sqrt(self.m2 / self.k)
            p = self.mean + 2.0 * std
            if p > self.p_max:
                self.p_max = p
            elif self.p_max > 0 and p / self.p_max < self.beta:
                self.drift_detected = True
                self._reset()


# ------------------------------------------------------------------ factories
def make_hat(grace_period=100, delta=1e-5, max_size_mb=50.0, seed=0):
    _require_river()
    from river import tree
    try:
        return tree.HoeffdingAdaptiveTreeClassifier(
            grace_period=grace_period, delta=delta, max_size=max_size_mb, seed=seed)
    except TypeError:
        return tree.HoeffdingAdaptiveTreeClassifier(grace_period=grace_period, delta=delta, seed=seed)


def make_arf(n_models=10, seed=0):
    _require_river()
    cls = _lookup(["ARFClassifier"], ["river.forest"]) or \
        _lookup(["AdaptiveRandomForestClassifier"], ["river.ensemble"])
    if cls is None:
        raise ImportError("Adaptive Random Forest not found in the installed River version")
    try:
        return cls(n_models=n_models, seed=seed)
    except TypeError:
        return cls(n_models=n_models)


def make_detector(name: str, cfg, seed: int = 0):
    """Instantiate one of: adwin, eddm, hddm, kswin, fbprec."""
    name = name.lower()
    _require_river()
    if name == "adwin":
        cls = _lookup(["ADWIN"], ["river.drift", "river.drift.adwin"])
        _note_impl("adwin", "river.ADWIN")
        return cls(delta=cfg.adwin_delta)
    if name == "kswin":
        cls = _lookup(["KSWIN"], ["river.drift", "river.drift.kswin"])
        _note_impl("kswin", "river.KSWIN")
        kw = dict(alpha=cfg.kswin_alpha, window_size=cfg.kswin_window, stat_size=cfg.kswin_stat)
        for extra in ({"seed": seed}, {"random_state": seed}, {}):
            try:
                return cls(**kw, **extra)
            except TypeError:
                continue
        raise RuntimeError("could not construct KSWIN")
    if name == "eddm":
        cls = _lookup(["EDDM"], ["river.drift.binary", "river.drift"])
        if cls is not None:
            _note_impl("eddm", "river.EDDM")
            return cls()
        _note_impl("eddm", "builtin.EDDM", fallback=True)
        return _FallbackEDDM()
    if name == "hddm":
        cls = _lookup(["HDDM_A"], ["river.drift.binary", "river.drift", "river.drift.hddm_a"])
        if cls is not None:
            _note_impl("hddm", "river.HDDM_A")
            return cls()
        cls = _lookup(["HDDM_W"], ["river.drift.binary", "river.drift"])
        if cls is not None:
            _note_impl("hddm", "river.HDDM_W", fallback=True)
            return cls()
        _note_impl("hddm", "builtin.HDDM_A", fallback=True)
        return _FallbackHDDM_A()
    if name == "fbprec":
        # analyst-feedback monitor: ADWIN on the false-alert indicator of investigated alerts
        cls = _lookup(["ADWIN"], ["river.drift", "river.drift.adwin"])
        return cls(delta=cfg.fbprec_delta)
    raise ValueError(f"unknown detector {name}")


def detector_update(det, x: float) -> bool:
    """Feed one value to a detector and return True if it signalled drift."""
    out = det.update(float(x))
    if isinstance(out, tuple):            # old River: (in_drift, in_warning)
        return bool(out[0])
    for attr in ("drift_detected", "change_detected"):
        if hasattr(det, attr):
            return bool(getattr(det, attr))
    return False
