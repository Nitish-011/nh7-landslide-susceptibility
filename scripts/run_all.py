"""All new experiments. Usage: python3 run_all.py <section> ; results go to results/<section>.json"""
import os
import sys, json, itertools, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from models import *
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr

d = load(); y = d.label.values
BLOCKS6 = d.block_id.values
SEEDS = list(range(10))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "intermediate")


def sub_folds(idx, k, buffer_km=2.0):
    """Contiguous inner blocks of the given (training) indices, with buffer."""
    order = idx[np.argsort(d.along_km.values[idx], kind="stable")]
    lat, lon = d.latitude.values, d.longitude.values
    for te in np.array_split(order, k):
        tr = np.setdiff1d(idx, te)
        if buffer_km > 0:
            dist = haversine_matrix(lat[tr], lon[tr], lat[te], lon[te]).min(1)
            tr = tr[dist > buffer_km]
        yield tr, te


def val_split(tr, te, frac=0.15, buffer_km=2.0):
    """Early-stopping validation set: the contiguous 15% of training points farthest
    (along the corridor) from the test block; training points within 2 km of it are dropped."""
    al = d.along_km.values
    order = tr[np.argsort(al[tr], kind="stable")]
    n = int(round(frac * len(tr)))
    centre = al[te].mean()
    va = order[:n] if abs(al[order[:n]].mean() - centre) > abs(al[order[-n:]].mean() - centre) else order[-n:]
    rest = np.setdiff1d(tr, va)
    dist = haversine_matrix(d.latitude.values[rest], d.longitude.values[rest],
                            d.latitude.values[va], d.longitude.values[va]).min(1)
    return rest[dist > buffer_km], va


def fit_predict(kind, seed, feats, tr, te, params=None):
    X = d[feats].values; params = params or {}
    m = {"rf": rf, "lr": lr, "gbm": gbm, "svm": svm}[kind](seed, **params)
    m.fit(X[tr], y[tr])
    return m.predict_proba(X[te])[:, 1], m


def cv(kind, feats, seed=0, blocks=BLOCKS6, buffer_km=2.0, fold_iter=None, params=None):
    oof = np.zeros(len(d))
    it = fold_iter if fold_iter is not None else folds(d, blocks, buffer_km)
    for tr, te in it:
        oof[te], _ = fit_predict(kind, seed, feats, tr, te, params)
    return oof


def platt(scores, labels):
    s = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / (1 - np.clip(scores, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(s, labels)
    return lambda p: m.predict_proba(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1))[:, 1]


CONFIGS = {"C0_LR8": ("lr", TERRAIN8), "C1_RF8": ("rf", TERRAIN8), "C2_RF13": ("rf", TAB13),
           "GBM13": ("gbm", TAB13), "SVM13": ("svm", TAB13),
           "LR13": ("lr", TAB13), "GBM8": ("gbm", TERRAIN8)}


def sec_seeds():
    """C4: ten seeds per configuration; per-block AUCs kept for Table 3 SDs."""
    res = {}
    for name, (kind, feats) in CONFIGS.items():
        seeds = [0] if kind == "lr" else SEEDS
        runs = []
        for s in seeds:
            oof = cv(kind, feats, s)
            r = evaluate(y, oof, BLOCKS6); r["seed"] = s; runs.append(r)
            np.save(f"{OUT}/oof_{name}_s{s}.npy", oof)
        res[name] = runs
        bm = [r["block_mean"] for r in runs]; po = [r["pooled"] for r in runs]
        print(f"{name:9s} block {np.mean(bm):.3f}±{np.std(bm, ddof=1) if len(bm)>1 else 0:.3f}  pooled {np.mean(po):.3f}±{np.std(po, ddof=1) if len(po)>1 else 0:.3f}", flush=True)
    return res


def sec_m1():
    """M1: random CV vs spatial CV; buffer and block-count sensitivity."""
    res = {}
    for name in ["C0_LR8", "C2_RF13", "GBM13"]:
        kind, feats = CONFIGS[name]
        rcv = []
        for s in range(5):
            oof = cv(kind, feats, s, fold_iter=random_folds(len(d), 6, 100 + s))
            rcv.append(float(roc_auc_score(y, oof)))
        res[f"{name}_randomCV_pooled"] = rcv
        for buf in [0, 0.5, 1, 2, 5]:
            bm = [evaluate(y, cv(kind, feats, s, buffer_km=buf), BLOCKS6) for s in range(3 if kind != "lr" else 1)]
            res[f"{name}_buf{buf}"] = [(r["block_mean"], r["pooled"]) for r in bm]
        for k in [4, 6, 8, 10]:
            b = make_blocks(d, k)
            bm = [evaluate(y, cv(kind, feats, s, blocks=b), b) for s in range(3 if kind != "lr" else 1)]
            res[f"{name}_K{k}"] = [(r["block_mean"], r["pooled"]) for r in bm]
        print(name, json.dumps({k: v for k, v in res.items() if k.startswith(name)}), flush=True)
    return res


GRIDS = {
    "rf": [dict(max_features=mf, min_samples_leaf=l) for mf in ["sqrt", 0.5] for l in [1, 5, 10]],
    "gbm": [dict(num_leaves=nl, learning_rate=lr_, n_estimators=ne) for nl in [4, 7, 15] for lr_ in [0.03, 0.1] for ne in [100, 300]],
    "lr": [dict(C=c) for c in [0.01, 0.1, 1, 10]],
    "svm": [dict(C=c, gamma=g) for c in [0.3, 1, 3] for g in ["scale", 0.03]],
}


def sec_tuning():
    """C5: identical nested spatial tuning for every tabular model (inner 5 contiguous blocks, 2-km buffer)."""
    res = {}
    for kind in ["lr", "rf", "gbm", "svm"]:
        oof = np.zeros(len(d)); chosen = []
        for tr, te in folds(d, BLOCKS6, 2.0):
            best, bp = -1, None
            for p in GRIDS[kind]:
                aucs = []
                for itr, ite in sub_folds(tr, 5):
                    pr, _ = fit_predict(kind, 0, TAB13, itr, ite, p)
                    if len(np.unique(y[ite])) > 1:
                        aucs.append(roc_auc_score(y[ite], pr))
                if np.mean(aucs) > best:
                    best, bp = np.mean(aucs), p
            chosen.append(bp)
            oof[te], _ = fit_predict(kind, 0, TAB13, tr, te, bp)
        r = evaluate(y, oof, BLOCKS6); r["chosen"] = chosen
        res[kind] = r
        print(kind, round(r["block_mean"], 3), round(r["pooled"], 3), chosen, flush=True)
    return res


def sec_calib():
    """M4: Platt fitted on pooled OOF (paper) vs fitted inside each training fold."""
    res = {}
    for name in ["C0_LR8", "C1_RF8", "C2_RF13", "GBM13"]:
        kind, feats = CONFIGS[name]
        rows = []
        for s in ([0] if kind == "lr" else range(3)):
            raw = np.zeros(len(d)); infold = np.zeros(len(d))
            for tr, te in folds(d, BLOCKS6, 2.0):
                p_te, _ = fit_predict(kind, s, feats, tr, te)
                inner = np.zeros(len(d)); mask = np.zeros(len(d), bool)
                for itr, ite in sub_folds(tr, 5):
                    inner[ite], _ = fit_predict(kind, s, feats, itr, ite); mask[ite] = True
                f = platt(inner[mask], y[mask])
                raw[te] = p_te; infold[te] = f(p_te)
            pooled_platt = platt(raw, y)(raw)
            rows.append(dict(seed=s, brier_raw=float(brier_score_loss(y, raw)),
                             brier_oof_platt=float(brier_score_loss(y, pooled_platt)),
                             brier_infold_platt=float(brier_score_loss(y, infold)),
                             mean_pred_raw=float(raw.mean()), mean_pred_infold=float(infold.mean())))
            np.save(f"{OUT}/infold_{name}_s{s}.npy", infold)
        res[name] = rows
        print(name, rows, flush=True)
    res["reference_constant_prevalence"] = float(brier_score_loss(y, np.full(len(y), y.mean())))
    return res


def sec_sampling():
    """C6: is the road-widening signal a sampling artefact? Checks + stratified and matched analyses."""
    res = {}
    # single-variable AUCs, including sampling-geometry variables that should carry no signal
    for v in ["near_widened_100m", "dist_ref_km", "dist_coarse_km", "dem_slope_deg", "dem_elev_m"]:
        res[f"auc_single_{v}"] = float(roc_auc_score(y, d[v].values))
    res["widened_rate"] = {str(k): float(v) for k, v in d.groupby("label").near_widened_100m.mean().items()}
    res["widened_rate_by_block"] = d.groupby(["block_id", "label"]).near_widened_100m.mean().unstack().round(3).to_dict()
    # RF-13 OOF (seed 0) AUC within widened / non-widened strata
    oof = np.load(f"{OUT}/oof_C2_RF13_s0.npy")
    no_rw = [f for f in TAB13 if f != "near_widened_100m"]
    oof12 = cv("rf", no_rw, 0)
    for s in [0, 1]:
        m = d.near_widened_100m.values == s
        res[f"stratum_widened{s}"] = dict(n=int(m.sum()), n_pos=int(y[m].sum()),
                                          auc_rf13=float(roc_auc_score(y[m], oof[m])),
                                          auc_rf12=float(roc_auc_score(y[m], oof12[m])))
    # matched-background: reweight background so its widening rate equals the landslide rate
    rng = np.random.default_rng(0); target = y[d.near_widened_100m.values == 1].size
    pos = np.where(y == 1)[0]; bg1 = np.where((y == 0) & (d.near_widened_100m.values == 1))[0]
    bg0 = np.where((y == 0) & (d.near_widened_100m.values == 0))[0]
    rate = d.loc[y == 1, "near_widened_100m"].mean()
    n0 = int(round(len(bg1) * (1 - rate) / rate))
    aucs = []
    for s in range(10):
        keep = np.r_[pos, bg1, rng.choice(bg0, n0, replace=False)]
        mask = np.zeros(len(d), bool); mask[keep] = True
        b = BLOCKS6
        for feats, key in [(TAB13, "rf13"), (no_rw, "rf12"), (TERRAIN8, "rf8")]:
            o = np.zeros(len(d))
            for tr, te in folds(d, b, 2.0):
                tr = tr[mask[tr]]; te = te[mask[te]]
                o[te], _ = fit_predict("rf", s, feats, tr, te)
            pb = [roc_auc_score(y[(b == k) & mask], o[(b == k) & mask]) for k in range(6)]
            aucs.append((key, s, float(np.mean(pb)), float(roc_auc_score(y[mask], o[mask]))))
    res["matched_bg"] = dict(n_bg0_kept=n0, n_bg1=len(bg1), runs=aucs)
    print(json.dumps(res, indent=1, default=float), flush=True)
    return res


def sec_importance():
    """M9: held-out-block permutation importance and SHAP for RF-13; learning curves for RF/FC."""
    res = {"perm": {f: [] for f in TAB13}, "perm_groups": {}}
    X = d[TAB13].values
    groups = {"terrain8": TERRAIN8, "lithology": LITH, "road_widening": ROAD}
    gimp = {g: [] for g in groups}
    shap_vals = np.zeros((len(d), len(TAB13)))
    import shap
    for tr, te in folds(d, BLOCKS6, 2.0):
        m = rf(0).fit(X[tr], y[tr])
        if len(np.unique(y[te])) < 2:
            continue
        pi = permutation_importance(m, X[te], y[te], scoring="roc_auc", n_repeats=30, random_state=0)
        for j, f in enumerate(TAB13):
            res["perm"][f].append(float(pi.importances_mean[j]))
        base = roc_auc_score(y[te], m.predict_proba(X[te])[:, 1])
        rng = np.random.default_rng(0)
        for g, fs in groups.items():
            idx = [TAB13.index(f) for f in fs]; drops = []
            for r in range(30):
                Xp = X[te].copy(); perm = rng.permutation(len(te)); Xp[:, idx] = Xp[perm][:, idx]
                drops.append(base - roc_auc_score(y[te], m.predict_proba(Xp)[:, 1]))
            gimp[g].append(float(np.mean(drops)))
        sv = shap.TreeExplainer(m).shap_values(X[te])
        sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
        shap_vals[te] = sv
    res["perm_groups"] = gimp
    res["mean_abs_shap"] = {f: float(np.abs(shap_vals[:, j]).mean()) for j, f in enumerate(TAB13)}
    np.save(f"{OUT}/shap_rf13.npy", shap_vals)
    # learning curve: fraction of each training fold
    lc = {}
    for kind in ["rf"]:
        for frac in [0.25, 0.5, 0.75, 1.0]:
            bms = []
            for s in range(3):
                rng = np.random.default_rng(s); oof = np.zeros(len(d))
                for tr, te in folds(d, BLOCKS6, 2.0):
                    tr = np.sort(rng.choice(tr, int(frac * len(tr)), replace=False))
                    oof[te], _ = fit_predict(kind, s, TAB13, tr, te)
                bms.append(evaluate(y, oof, BLOCKS6)["block_mean"])
            lc[f"{kind}_{frac}"] = bms
            print(kind, frac, np.round(bms, 3), flush=True)
    res["learning_curve"] = lc
    print(json.dumps({k: v for k, v in res.items() if k != "perm"}, indent=1), flush=True)
    return res


if __name__ == "__main__":
    import os; os.makedirs(OUT, exist_ok=True)
    sec = sys.argv[1]; t = time.time()
    r = globals()[f"sec_{sec}"]()
    json.dump(r, open(f"{OUT}/{sec}.json", "w"), indent=1, default=float)
    print(f"done {sec} in {time.time() - t:.0f}s")
