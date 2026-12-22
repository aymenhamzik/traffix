"""
Hyperparameter tuning benchmark: would the algorithms rank differently if each were tuned?

For every learned task and every tree algorithm (HistGradientBoosting, XGBoost, LightGBM,
random forest):
  1. hold out about 20 % of the data: whole scenarios, never used for tuning
  2. randomized search over the algorithm's settings on the rest, each candidate scored by
     cross-validation over whole scenarios (F1 for classifiers, MAE for regressors)
  3. test the best settings AND the default settings on the held-out scenarios
Settings are kept only if they beat the defaults in step 2: the held-out scenarios only report.
The demand forecast is tuned on 2025 and tested on 2026.

--apply saves the best settings of the algorithm each agent uses (config/agents.yaml >
model_algorithms) to models/model_params.json; the next training run uses them.

  python scripts/benchmark.py tuning [--quick] [--apply]
"""
import json
import os
import random
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score

from ..core import config
from ..training import dataset
from ..training.algorithms import algorithm_for, base_model, positive_weight
from ..training.train_models import TASKS
from .benchmark_models import load_task

OUT = config.path("results", "benchmark")
PARAMS_FILE = config.path(config.agents()["models_dir"], "model_params.json")


def spaces(kind, y, task=None):
    """algorithm -> (factory with the project's defaults, search space). Missing libraries are skipped.
    Models use one CPU thread each: the search itself runs in parallel."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    clf = kind == "clf"
    lr = loguniform(0.02, 0.3)
    forest = {"n_estimators": 150, "max_depth": 16, "n_jobs": 1, "random_state": 0}
    weight = {"scale_pos_weight": positive_weight(y, task)} if clf else {}      # same balancing as in training
    out = {
        "hist_gb": (lambda: base_model("hist_gb", kind),
                    {"learning_rate": lr, "max_iter": [100, 200, 400], "max_leaf_nodes": [15, 31, 63, 127],
                     "min_samples_leaf": [10, 20, 50, 100], "l2_regularization": [0.0, 0.1, 1.0, 10.0]}),
        "random_forest": (lambda: (RandomForestClassifier(class_weight="balanced", **forest) if clf
                                   else RandomForestRegressor(**forest)),
                          {"n_estimators": [100, 200], "max_depth": [8, 12, 16, None],
                           "min_samples_leaf": [1, 2, 5, 10], "max_features": ["sqrt", 0.5, 1.0]}),
        "xgboost": (lambda: base_model("xgboost", kind).set_params(device="cpu", n_jobs=1, **weight),
                    {"n_estimators": [100, 200, 400], "max_depth": [2, 3, 4, 6, 8], "learning_rate": lr,
                     "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
                     "min_child_weight": [1, 5, 20, 50], "reg_lambda": [1, 5, 20]}),
    }
    try:
        import lightgbm  # noqa: F401
        out["lightgbm"] = (lambda: base_model("lightgbm", kind).set_params(n_jobs=1, subsample_freq=1),
                           {"n_estimators": [100, 200, 400], "num_leaves": [15, 31, 63, 127], "learning_rate": lr,
                            "min_child_samples": [10, 20, 50], "subsample": [0.6, 0.8, 1.0],
                            "colsample_bytree": [0.6, 0.8, 1.0]})
    except ImportError:
        pass
    return out


def _score(kind, y, p):
    return f1_score(y, p) if kind == "clf" else mean_absolute_error(y, p)


def _clean(params):
    return {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, np.integer) else v)
            for k, v in params.items()}


def tune_one(task, kind, X, y, Xte, yte, algo, factory, space, n_iter, split):
    scoring = "f1" if kind == "clf" else "neg_mean_absolute_error"
    t = time.perf_counter()
    default = factory().fit(X, y)
    default_score = _score(kind, yte, default.predict(Xte))
    search = RandomizedSearchCV(factory(), space, n_iter=n_iter, cv=split, random_state=0, n_jobs=2,
                                scoring=scoring, refit=True)
    search.fit(X, y)
    default_cv = cross_val_score(factory(), X, y, cv=split, scoring=scoring, n_jobs=2).mean()
    tuned_score = _score(kind, yte, search.best_estimator_.predict(Xte))
    better = search.best_score_ > default_cv           # decided without looking at the held-out scenarios
    gain = (tuned_score - default_score) / max(abs(default_score), 1e-9) * 100 * (1 if kind == "clf" else -1)
    row = {"task": task, "algorithm": algo, "metric": "F1" if kind == "clf" else "MAE",
           "default": round(default_score, 4), "tuned": round(tuned_score, 4), "gain %": round(gain, 1),
           "cv default": round(abs(default_cv), 4), "cv tuned": round(abs(search.best_score_), 4),
           "tuning helped": bool(better), "search_s": round(time.perf_counter() - t, 1),
           "best_params": json.dumps(_clean(search.best_params_)), "rows": len(X) + len(Xte)}
    print(f"  {task:17s} {algo:14s} {row['metric']} default {row['default']:.4f} -> tuned {row['tuned']:.4f} "
          f"({row['gain %']:+.1f}%)  {row['search_s']:.0f}s", flush=True)
    return row


def run(quick=False, apply=False, tasks=None):
    os.makedirs(OUT, exist_ok=True)
    n_iter, folds, max_rows = (6, 3, 12000) if quick else (15, 3, 30000)
    print(f"Tuning benchmark: {n_iter} settings per algorithm, {folds}-fold CV, up to {max_rows} rows per task")
    rows = []
    for task, (kind, _) in TASKS.items():
        if tasks and task not in tasks:
            continue
        data = load_task(task, max_rows)
        outer = dataset.folds(*data, kind, 5) if data is not None and len(data[0]) >= 50 else []
        if not outer:
            print(f"  {task}: not enough training data (python scripts/train.py)")
            continue
        X, y, groups = data
        tr, te = outer[0]
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        inner = dataset.folds(Xtr, ytr, groups[tr], kind, folds)
        for algo, (factory, space) in spaces(kind, ytr, task).items():
            try:
                rows.append(tune_one(task, kind, Xtr, ytr, Xte, yte, algo, factory, space, n_iter, inner))
            except Exception as e:
                print(f"  {task} {algo}: failed ({e.__class__.__name__}: {e})")
    if not tasks or "demand_forecast" in tasks:
        rows += tune_forecast(n_iter)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "tuning.csv"), index=False)
    summary = summarise(df)
    chart(df, os.path.join(OUT, "tuning.png"))
    if apply:
        apply_params(df)
    print("\nAfter tuning, best algorithm per task (and where the agent's algorithm ranks):")
    print(summary.to_string(index=False))
    print(f"\nSaved {OUT}/tuning.csv, tuning_summary.csv, tuning.png")
    return df


def tune_forecast(n_iter):
    from ..training.train_models import forecast_dataset
    Xtr, ytr, _, _ = forecast_dataset(2025, random.Random(0))
    Xte, yte, _, ram = forecast_dataset(2026, random.Random(0))
    rows = []
    for algo, (factory, space) in spaces("reg", ytr).items():
        if algo == "random_forest":
            continue                                  # 100 MB models: excluded for the forecast
        try:
            row = tune_one("demand_forecast", "reg", Xtr, ytr, Xte, yte, algo, factory, space, n_iter,
                           KFold(3, shuffle=True, random_state=0))
            row["metric"] = "MAE 2026"
            rows.append(row)
        except Exception as e:
            print(f"  demand_forecast {algo}: failed ({e})")
    return rows


def used_algorithm(task):
    return algorithm_for(task)


def summarise(df):
    out = []
    for task, g in df.groupby("task", sort=False):
        higher = g.metric.iloc[0] == "F1"
        ranked = g.sort_values("tuned", ascending=not higher).reset_index(drop=True)
        used = used_algorithm(task)
        pos = ranked.index[ranked.algorithm == used]
        out.append({"task": task, "metric": g.metric.iloc[0], "best after tuning": ranked.algorithm.iloc[0],
                    "best tuned score": ranked.tuned.iloc[0], "used by agent": used,
                    "used rank": int(pos[0]) + 1 if len(pos) else None, "of": len(ranked),
                    "used: default": float(ranked.default[pos[0]]) if len(pos) else None,
                    "used: tuned": float(ranked.tuned[pos[0]]) if len(pos) else None,
                    "used: gain %": float(ranked["gain %"][pos[0]]) if len(pos) else None})
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(OUT, "tuning_summary.csv"), index=False)
    return s


def chart(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tasks = list(df.task.unique())
    cols = 3
    rows = (len(tasks) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.2 * rows))
    for ax, task in zip(np.ravel(axes), tasks):
        g = df[df.task == task].reset_index(drop=True)
        y = np.arange(len(g))
        used = used_algorithm(task)
        ax.barh(y - 0.2, g["default"], height=0.4, color="#b9c4cc", label="default settings")
        ax.barh(y + 0.2, g["tuned"], height=0.4, color=["#1f6f6b" if a == used else "#5c8ac9" for a in g.algorithm],
                label="tuned")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{a} (used)" if a == used else a for a in g.algorithm], fontsize=8)
        ax.invert_yaxis()
        better = "higher" if g.metric.iloc[0] == "F1" else "lower"
        ax.set_title(f"{task} ({g.metric.iloc[0]}, {better} is better)", fontsize=10)
    for ax in np.ravel(axes)[len(tasks):]:
        ax.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#b9c4cc", label="default settings"), Patch(color="#5c8ac9", label="tuned"),
                        Patch(color="#1f6f6b", label="tuned, the agent's algorithm")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.955), fontsize=9, frameon=False)
    fig.suptitle("Tuning benchmark: default vs tuned settings, tested on held-out data")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=120)


def apply_params(df):
    """Save the tuned settings of each agent's own algorithm, when tuning actually helped."""
    saved = {}
    for task, g in df.groupby("task"):
        if task == "demand_forecast":
            continue                                   # trained separately (train_forecast)
        r = g[g.algorithm == used_algorithm(task)]
        if len(r) and bool(r["tuning helped"].iloc[0]):
            saved[task] = {"algorithm": r.algorithm.iloc[0], "params": json.loads(r.best_params.iloc[0]),
                           "gain %": float(r["gain %"].iloc[0])}
    json.dump(saved, open(PARAMS_FILE, "w"), indent=1)
    print(f"\nApplied tuned settings for {len(saved)} task(s) -> {PARAMS_FILE}")
    print("Retrain to use them:  python scripts/train.py --skip-data --skip-tune --skip-rl")


def redraw():
    p = os.path.join(OUT, "tuning.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        summarise(df)
        chart(df, os.path.join(OUT, "tuning.png"))
