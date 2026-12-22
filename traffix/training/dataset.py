"""
Loads the training tables (data/training/*.csv) and splits them HONESTLY.

Rows are snapshots taken every few seconds, so neighbouring rows of one simulation are nearly
identical. A random split puts such twins on both sides and the scores look better than they are.
Every table therefore has a `run` column (scenario + seed), and every split keeps the SAME SCENARIO
on one side, all seeds together: a model is always tested on situations it has never seen.
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from ..core import config

DATA = config.path("data", "training")

# Longest arrival time / bus gap to learn, in s. In a gridlocked run a bus can take 40 minutes to reach a junction;
# agents only look about a minute ahead, and a handful of such rows made every normal prediction worse.
LABEL_CAP = {"ambulance_eta": 300, "bus_eta": 300, "bus_lateness": 600}


def load(name):
    """(features DataFrame, target array, scenario of each row), or None if there is no table yet.
    Rows with missing values (e.g. a bus with no earlier bus to compare) are dropped."""
    p = os.path.join(DATA, f"{name}.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p).dropna()
    if "run" not in df:
        raise SystemExit(f"{p} was made by an older version (no `run` column): run  python scripts/train.py")
    scenario = df.pop("run").str.rsplit("_seed", n=1).str[0].values
    y = df.iloc[:, -1].values
    return df.iloc[:, :-1], np.minimum(y, LABEL_CAP[name]) if name in LABEL_CAP else y, scenario


def subsample(X, y, groups, kind, max_rows, seed=0):
    """At most max_rows rows; every positive example of a yes/no task is kept if possible."""
    if len(y) <= max_rows:
        return X, y, groups
    rng = np.random.default_rng(seed)
    if kind == "clf":
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        pos = rng.permutation(pos)[:max_rows // 2]
        keep = np.concatenate([pos, rng.permutation(neg)[:max_rows - len(pos)]])
    else:
        keep = rng.permutation(len(y))[:max_rows]
    keep.sort()
    return X[keep], y[keep], groups[keep]


def folds(X, y, groups, kind, n=5):
    """Cross-validation splits (train rows, test rows) that never share a scenario.
    Yes/no tasks: positives are spread over the folds, and no fold count exceeds the scenarios that have any."""
    if kind == "clf":
        n = min(n, len(set(groups[y == 1])))
        split = StratifiedGroupKFold(n, shuffle=True, random_state=0) if n > 1 else None
    else:
        n = min(n, len(set(groups)))
        split = GroupKFold(n) if n > 1 else None
    return list(split.split(X, y, groups)) if split else []
