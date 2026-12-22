"""
Which algorithm each learned agent uses (config/agents.yaml > model_algorithms).

  xgboost         the default for every model
  linear          one or two inputs with a straight-line effect (rain -> speed)
  decision_tree   a handful of thresholds, small enough to read (sensor health)
  lightgbm, hist_gb   optional alternatives, for comparison

GPU (config/agents.yaml > model_device: cuda): XGBoost trains on an NVIDIA GPU when one is
available, otherwise on the CPU automatically. Models are always switched back to the CPU
before saving: agents predict a few rows at a time, which is faster on the CPU, and the files
then load on any computer.
"""
import json
import os

import numpy as np

from ..core import config


def algorithm_for(task):
    choice = config.agents().get("model_algorithms", {})
    return choice.get(task, choice.get("default", "xgboost"))


def tuned_params(task, algo):
    """Settings found by the tuning benchmark (models/model_params.json), if any, for this algorithm."""
    p = config.path(config.agents()["models_dir"], "model_params.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        entry = json.load(f).get(task, {})
    return entry.get("params", {}) if entry.get("algorithm") == algo else {}


def device():
    return config.agents().get("model_device", "cpu")


def make_model(task, kind, max_iter=200):
    """kind: 'clf' or 'reg'. Returns (model, algorithm), with tuned settings if saved."""
    algo = algorithm_for(task)
    model = base_model(algo, kind, max_iter)
    params = tuned_params(task, algo)
    if params:
        model.set_params(**params)
    return model, algo


def base_model(algo, kind, max_iter=200):
    """An untrained model with this project's default settings. The benchmarks use it too, so they
    always compare what the agents really run."""
    clf = kind == "clf"
    if algo == "xgboost":
        import xgboost as xgb
        return (xgb.XGBClassifier if clf else xgb.XGBRegressor)(
            n_estimators=max_iter, max_depth=6, learning_rate=0.1, tree_method="hist",
            device=device(), n_jobs=-1, random_state=0, verbosity=0)
    if algo == "linear":
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
                             if clf else LinearRegression())
    if algo == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        small = {"max_depth": 4, "min_samples_leaf": 20, "random_state": 0}
        return DecisionTreeClassifier(class_weight="balanced", **small) if clf else DecisionTreeRegressor(**small)
    if algo == "lightgbm":
        import lightgbm as lgb
        return (lgb.LGBMClassifier(n_estimators=max_iter, class_weight="balanced", random_state=0, verbose=-1)
                if clf else lgb.LGBMRegressor(n_estimators=max_iter, random_state=0, verbose=-1))
    if algo == "hist_gb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        return (HistGradientBoostingClassifier(max_iter=max_iter, class_weight="balanced", random_state=0)
                if clf else HistGradientBoostingRegressor(max_iter=max_iter, random_state=0))
    raise ValueError(f"unknown algorithm {algo!r} in config/agents.yaml > model_algorithms")


def positive_weight(y, task=None):
    """How much more a rare positive example counts in XGBoost (config/agents.yaml > rare_class_balance).
    Full balancing (1) equals scikit-learn's class_weight='balanced', but costs many false alarms."""
    choice = config.agents().get("rare_class_balance", {})
    pos = int(np.sum(np.asarray(y) == 1))
    return ((len(y) - pos) / pos) ** choice.get(task, choice.get("default", 0.5)) if pos else 1.0


_gpu_warned = []


def fit_model(model, algo, X, y, kind, task=None):
    """Fit a model made by make_model. For XGBoost: balance rare classes, fall back to the CPU if
    the GPU is unavailable, and return a CPU model for saving."""
    if algo != "xgboost":
        return model.fit(X, y)
    if kind == "clf":
        model.set_params(scale_pos_weight=positive_weight(y, task))
    try:
        model.fit(X, y)
    except Exception as e:
        if model.get_params().get("device", "cpu") == "cpu":
            raise
        if not _gpu_warned:
            print(f"  GPU training unavailable ({e.__class__.__name__}); training on the CPU instead")
            _gpu_warned.append(True)
        model.set_params(device="cpu")
        model.fit(X, y)
    return model.set_params(device="cpu")
