"""Model factories for the tabular baselines (logistic regression, Random Forest, LightGBM, SVM)."""
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb



def rf(seed, **kw):
    p = dict(n_estimators=400, class_weight="balanced", min_samples_leaf=5, n_jobs=-1, random_state=seed)
    p.update(kw)
    return RandomForestClassifier(**p)


def lr(seed=0, **kw):
    p = dict(max_iter=5000, class_weight="balanced"); p.update(kw)
    return make_pipeline(StandardScaler(), LogisticRegression(**p))


def gbm(seed, **kw):
    p = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=3.0,
             random_state=seed, verbose=-1, n_jobs=2)
    p.update(kw)
    return lgb.LGBMClassifier(**p)


def svm(seed, **kw):
    p = dict(C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed)
    p.update(kw)
    return make_pipeline(StandardScaler(), SVC(**p))
