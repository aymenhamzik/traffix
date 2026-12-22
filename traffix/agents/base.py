"""
Base class for every agent.

An agent reads the sensor layer and the message bus, and writes only messages
(requests, proposals, directives, publications). It never touches SUMO and
never changes a light. If a trained model exists in models/ (and the
controller allows models), the agent uses it; otherwise it falls back to a
transparent rule, so every agent always works.
"""
import json
import os
import warnings
from dataclasses import dataclass
from functools import lru_cache
from datetime import datetime, timedelta

import joblib
import numpy as np

from ..core import config
from ..core.messages import Message


@lru_cache(maxsize=1)
def models_usable():
    """Trained models only load in the scikit-learn version that saved them.
    Returns (ok, message). On a mismatch every agent uses its rule-based fallback."""
    meta = config.path(config.agents()["models_dir"], "metrics.json")
    if not os.path.exists(meta):
        return False, "no trained models yet: run  python scripts/train.py --skip-tune"
    import sklearn
    with open(meta) as f:
        versions = json.load(f).get("_versions", {})
    retrain = "run  python scripts/train.py --skip-tune  (agents use rule-based fallbacks until then)"
    saved = versions.get("scikit-learn")
    if saved != sklearn.__version__:
        return False, f"models were trained with scikit-learn {saved}, you have {sklearn.__version__}: {retrain}"
    try:
        import xgboost
    except ImportError:
        return False, "xgboost is not installed: run  python -m pip install -r requirements.txt"
    saved = versions.get("xgboost", "")
    if saved.split(".")[0] != xgboost.__version__.split(".")[0]:      # saved files are only safe within a major version
        return False, f"models were trained with xgboost {saved or '?'}, you have {xgboost.__version__}: {retrain}"
    return True, ""


class FastXGB:
    """Read-only XGBoost predictor for the agents. Same answers as the scikit-learn wrapper, but
    single-threaded and without its per-call overhead: agents predict a few rows, many times."""

    def __init__(self, model):
        self.n_features_in_ = model.n_features_in_
        self._classifier = hasattr(model, "predict_proba")
        self._booster = model.get_booster()
        self._booster.set_param({"nthread": 1, "device": "cpu"})

    def _raw(self, X):
        return self._booster.inplace_predict(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        p = self._raw(X)
        return (p > 0.5).astype(int) if self._classifier else p

    def predict_proba(self, X):
        p = self._raw(X)
        return np.column_stack([1 - p, p])


def _fast(model):
    if isinstance(model, dict):                        # the forecast file holds two models
        return {k: _fast(m) for k, m in model.items()}
    return FastXGB(model) if type(model).__name__ in ("XGBClassifier", "XGBRegressor") else model


@lru_cache(maxsize=32)
def _load_file(path, mtime_ns):
    """One copy of each model for all seven junctions; reloaded when the file changes (retraining)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fast(joblib.load(path))


_warned = set()


def _warn_once(msg):
    if msg not in _warned:
        _warned.add(msg)
        print(f"[TraffiX] {msg}", flush=True)


@dataclass
class Context:
    models: dict            # junction id -> static junction model
    sensors: object
    bus: object
    log: object
    use_models: bool
    start: datetime         # wall-clock time at simulation second 0

    def clock(self, now):
        return self.start + timedelta(seconds=now)


class Agent:
    name = "agent"
    model_file = None       # file in models/ this agent can learn into

    def __init__(self, ctx, tls=None):
        self.ctx, self.tls = ctx, tls
        self.sensors, self.bus, self.log = ctx.sensors, ctx.bus, ctx.log
        self.cfg = config.agents()
        self.model = self._load(self.model_file)

    @property
    def label(self):
        return f"{self.name}@{self.tls}" if self.tls else self.name

    def _load(self, filename):
        if not (filename and self.ctx.use_models):
            return None
        p = config.path(self.cfg["models_dir"], filename)
        if not os.path.exists(p):
            return None
        ok, msg = models_usable()
        if not ok:
            _warn_once(msg)
            return None
        try:
            return _load_file(p, os.stat(p).st_mtime_ns)
        except Exception as e:      # never let one bad file stop the simulation
            _warn_once(f"could not load {filename} ({e.__class__.__name__}); {self.name} uses its rule. "
                       f"Run  python scripts/train.py --skip-tune")
            return None

    def send(self, kind, target, now, ttl=1.5, subject="", link_index=-1, **details):
        return self.bus.post(Message(self.label, kind, target, now, now + ttl, subject,
                                     link_index, details))

    def step(self, now):
        raise NotImplementedError
