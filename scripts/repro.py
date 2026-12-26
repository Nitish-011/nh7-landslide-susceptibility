"""Try to reproduce Table 3 baselines (C0, C1, C2) under several readings of the protocol."""
import os
import sys, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

d = load(); y = d.label.values
blocks = d.block_id.values


def run(model_fn, feats, mode, seed=0):
    X = d[feats].values
    oof = np.zeros(len(d))
    for tr, te in folds(d, blocks, 2.0, mode):
        m = model_fn(seed); m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    return evaluate(y, oof, blocks)

models = {
  "LR": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
  "LR_bal": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
  "RF": lambda s: RandomForestClassifier(400, random_state=s, n_jobs=-1),
  "RF_bal": lambda s: RandomForestClassifier(400, random_state=s, n_jobs=-1, class_weight="balanced"),
  "RF_leaf5": lambda s: RandomForestClassifier(400, random_state=s, n_jobs=-1, min_samples_leaf=5),
  "RF_bal_leaf5": lambda s: RandomForestClassifier(400, random_state=s, n_jobs=-1, min_samples_leaf=5, class_weight="balanced"),
}
for mode in ["euclid", "along"]:
    for name, fn in models.items():
        for fs_name, fs in [("8", TERRAIN8), ("13", TAB13)]:
            if name.startswith("LR") and fs_name == "13":
                continue
            r = run(fn, fs, mode)
            print(f"{mode:6s} {name:13s} {fs_name:2s} block={r['block_mean']:.3f} sd={r['block_sd']:.3f} pooled={r['pooled']:.3f} brier={r['brier']:.3f}")
