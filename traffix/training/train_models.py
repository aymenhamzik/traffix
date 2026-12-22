"""
Trains every learnable model and reports how it does on held-out data.

  demand_forecast   trained on 2025, tested on 2026 (Ramadan moves ~11 days:
                    the test checks the model learned "Ramadan", not "March")
  incident, pedestrian            classifiers
  ambulance_eta, bus_eta, bus_lateness, edge_travel_time, rain_speed   regressors
  sensor_health     classifier: frozen detector or not (labels from injected faults)
  notification      classifier on rule-made relevance labels
Each model is compared with the simple rule it replaces, on scenarios it was not trained on
(cross-validation over whole scenarios); the saved model is then trained on all the data.
Algorithms: config/agents.yaml > model_algorithms (XGBoost unless something simpler is as good).
"""
import json
import os
import platform
import random
from datetime import datetime, timedelta

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from ..agents.network.notification import EVENT_TYPES, PERSONAS, RULES, relevance_features
from ..core import config
from ..demand import hijri
from ..demand.calendar_model import CalendarModel
from . import dataset
from .algorithms import fit_model, make_model
from .dataset import folds
from .features import calendar_features

MODELS = config.path(config.agents()["models_dir"])


def _save(name, model):
    os.makedirs(MODELS, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS, f"{name}.joblib"))


def forecast_dataset(year, rng):
    cal, X, level, share, ram = CalendarModel(), [], [], [], []
    t = datetime(year, 1, 1)
    while t.year == year:
        lv, sh, _ = cal.level(t)
        X.append(calendar_features(t))
        level.append(lv * rng.gauss(1, 0.06))           # observed counts are noisy
        share.append(min(1, max(0, sh + rng.gauss(0, 0.03))))
        ram.append(hijri.info(t.date())["ramadan"])
        t += timedelta(minutes=30)
    return np.array(X), np.array(level), np.array(share), np.array(ram)


def train_forecast():
    rng = random.Random(0)
    Xtr, ytr, str_, _ = forecast_dataset(2025, rng)
    Xte, yte, ste, ram = forecast_dataset(2026, rng)
    lvl, algo = make_model("demand_forecast", "reg", max_iter=300)
    lvl = fit_model(lvl, algo, Xtr, ytr, "reg")
    shr, _ = make_model("demand_forecast", "reg", max_iter=200)
    shr = fit_model(shr, algo, Xtr, str_, "reg")
    pred = lvl.predict(Xte)
    # naive baseline: average 2025 level for the same month, weekday and hour (memorises the dates)
    key = lambda x: (int(x[2]), int(x[1]), int(x[0] * 2))
    sums = {}
    for x, y in zip(Xtr, ytr):
        k = key(x)
        sums.setdefault(k, []).append(y)
    avg = {k: float(np.mean(v)) for k, v in sums.items()}
    naive = np.array([avg.get(key(x), ytr.mean()) for x in Xte])
    _save("demand_forecast", {"level": lvl, "inbound_share": shr})
    return {"algorithm": algo, "test_year": 2026,
            "mae_level": round(mean_absolute_error(yte, pred), 3),
            "mae_level_naive_same_date": round(mean_absolute_error(yte, naive), 3),
            "mae_level_ramadan": round(mean_absolute_error(yte[ram], pred[ram]), 3),
            "mae_level_ramadan_naive": round(mean_absolute_error(yte[ram], naive[ram]), 3),
            "mae_inbound_share": round(mean_absolute_error(ste, shr.predict(Xte)), 3)}


def evaluate(name, X, y, groups, kind, rule):
    """Scores on scenarios the model has never seen (see dataset.py), next to the rule it replaces.
    Each row is predicted once, by a model trained without its scenario."""
    splits = folds(X, y, groups, kind)
    if not splits:
        return {"validation": "none: too few scenarios"}
    pred, tested = np.zeros(len(y)), np.zeros(len(y), dtype=bool)
    for tr, te in splits:
        model, algo = make_model(name, kind)
        pred[te] = fit_model(model, algo, X[tr], y[tr], kind, name).predict(X[te])
        tested[te] = True
    yt, p, r = y[tested], pred[tested], rule(X[tested])
    out = {"validation": f"{len(splits)}-fold, whole scenarios held out"}
    if kind == "clf":
        return {**out, "precision": round(precision_score(yt, p, zero_division=0), 3),
                "recall": round(recall_score(yt, p), 3), "f1": round(f1_score(yt, p), 3),
                "rule_f1": round(f1_score(yt, r), 3)}
    return {**out, "mae": round(mean_absolute_error(yt, p), 2), "rule_mae": round(mean_absolute_error(yt, r), 2)}


def train_table(name, kind, rule, max_rows=None):
    """Evaluate on unseen scenarios, then train the saved model on ALL the data."""
    table = dataset.load(name)
    if table is None or len(table[1]) < 30 or (kind == "clf" and len(set(table[1])) < 2):
        return {"skipped": "not enough data"}
    X, y, groups = table[0].values, table[1], table[2]
    if max_rows:
        X, y, groups = dataset.subsample(X, y, groups, kind, max_rows)
    scores = evaluate(name, X, y, groups, kind, rule)
    model, algo = make_model(name, kind)
    _save(name, fit_model(model, algo, X, y, kind, name))
    out = {"algorithm": algo, "rows": len(y), "scenarios": len(set(groups))}
    if kind == "clf":
        out["positives"] = int(y.sum())
    return {**out, **scores}


def train_notification():
    X = [relevance_features(e, p) for e in EVENT_TYPES for p in PERSONAS]
    y = [int(p in RULES[e][0]) for e in EVENT_TYPES for p in PERSONAS]
    clf = DecisionTreeClassifier(random_state=0).fit(X, y)
    _save("notification", clf)
    return {"rows": len(X), "training_accuracy": round(clf.score(X, y), 3),
            "note": "labels are our own rules; the model reproduces them"}


# task -> (kind, the hand-written rule the model replaces). Also used by the benchmarks.
TASKS = {
    "incident": ("clf", lambda X: (X[:, 0] >= 1).astype(int)),
    "sensor_health": ("clf", lambda X: (X[:, 0] > 10).astype(int)),
    "pedestrian": ("clf", lambda X: (X[:, 1] > 45).astype(int)),
    "ambulance_eta": ("reg", lambda X: X[:, 0] / np.maximum(X[:, 1], 1.0)),
    "bus_eta": ("reg", lambda X: X[:, 0] / np.maximum(X[:, 1], 2.0)),
    "bus_lateness": ("reg", lambda X: X[:, 0]),
    "edge_travel_time": ("reg", lambda X: X[:, 3] / np.maximum(X[:, 2], 1.0)),
    "arrivals": ("reg", lambda X: X[:, 4]),                     # same as the last 30 s
    "rain_speed": ("reg", lambda X: 1 - 0.2 * X[:, 0]),
}


def train_all():
    path = os.path.join(MODELS, "metrics.json")
    m = {"demand_forecast": train_forecast()}
    for name, (kind, rule) in TASKS.items():
        m[name] = train_table(name, kind, rule, max_rows=60000 if name == "sensor_health" else None)
        print(f"  {name}: {m[name]}", flush=True)
    m["notification"] = train_notification()
    if os.path.exists(path):                                    # keep what training/rl.py reported
        with open(path) as f:
            old = json.load(f)
        if "rl_traffic_light" in old:
            m["rl_traffic_light"] = old["rl_traffic_light"]
    m["_versions"] = {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                      "numpy": np.__version__, "python": platform.python_version()}
    with open(path, "w") as f:
        json.dump(m, f, indent=1)
    return m
