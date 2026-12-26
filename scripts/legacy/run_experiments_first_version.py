#!/usr/bin/env python3
"""
DLSEWA / Raah results runner.  Produces every number and figure the professor's
result.docx asks for (Table 3, Table 4, Figure 8, Figure 9, sens/spec, Spearman).

    python run_experiments.py --train-csv Backend/model/nh7_static_training_data_v2.csv \
        --dem Backend/model/dem_cache/dem_wgs84.tif --eval-points eval_points.csv --out results

Run the classical models first (no torch needed):   add  --only classical
Quick plumbing check (2-3 minutes):                 add  --quick

Protocol (identical for every configuration):
  * 6 contiguous blocks, equal-quantile split on along_km
  * 2.0 km buffer: training points within 2 km of the test block are dropped
  * blocks with < 3 test positives are skipped
  * nothing is tuned on test blocks; hyper-parameters are fixed in this file
  * CNN configs = ensemble (mean score) of --seeds independent trainings
"""
import argparse, json, os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

TERRAIN8 = ["dem_elev_m", "dem_slope_deg", "dem_slope_max_210m", "dem_aspect_sin",
            "dem_aspect_cos", "dem_curvature", "dem_relief_300m", "dem_tpi_300m"]
WIDEN = "near_widened_100m"
ALIASES = {"lon": ["longitude", "lon", "lng"], "lat": ["latitude", "lat"],
           "label": ["label", "y"], "along": ["along_km", "chainage_km", "km"],
           "seg": ["segment_id", "seg_id", "segment"]}
N_BLOCKS, BUFFER_KM, MIN_POS = 6, 2.0, 3
PATCH_HALF = 16            # 33 x 33 pixels, about 1 km wide at 30 m  (< 2 km buffer)
PLATT_FRACTION = 0.20      # share of training chunks held back to fit Platt scaling
CHUNK_KM = 5.0             # chunk length for calibration split and bootstrap


# ----------------------------------------------------------------- data ------
def pick(df, key, required=True):
    for c in ALIASES[key]:
        if c in df.columns:
            return c
    if required:
        sys.exit(f"ERROR: no '{key}' column in the CSV. Looked for {ALIASES[key]}. "
                 f"Columns found: {list(df.columns)}")
    return None


def resolve_features(df):
    miss = [c for c in TERRAIN8 if c not in df.columns]
    if miss:
        sys.exit(f"ERROR: terrain columns missing from training CSV: {miss}")
    litho = [c for c in df.columns if c.startswith("lithology_")]
    if len(litho) > 5:
        keep = df[litho].sum().sort_values(ascending=False).index[:5].tolist()
        print(f"[warn] {len(litho)} lithology columns found; keeping the 5 most frequent: {keep}")
        litho = keep
    elif len(litho) < 5:
        print(f"[warn] only {len(litho)} lithology columns found ({litho}); C2 will have "
              f"{8 + len(litho) + 1} features, not 14. Say so in the paper.")
    widen = [WIDEN] if WIDEN in df.columns else []
    if not widen:
        print(f"[warn] '{WIDEN}' not in CSV; widening feature skipped.")
    return litho, widen


def extract_patches(dem_path, lon, lat, cache):
    if cache and os.path.exists(cache):
        z = np.load(cache)
        if z["p"].shape[0] == len(lon):
            return z["p"]
    import rasterio
    from rasterio.windows import Window
    n = 2 * PATCH_HALF + 1
    out = np.zeros((len(lon), 1, n, n), dtype=np.float32)
    with rasterio.open(dem_path) as ds:
        rows, cols = rasterio.transform.rowcol(ds.transform, lon, lat)
        for i, (r, c) in enumerate(zip(rows, cols)):
            w = ds.read(1, window=Window(c - PATCH_HALF, r - PATCH_HALF, n, n),
                        boundless=True, fill_value=np.nan).astype(np.float32)
            ctr = w[PATCH_HALF, PATCH_HALF]
            if np.isnan(ctr):
                ctr = np.nanmean(w) if np.isfinite(w).any() else 0.0
            w = np.where(np.isnan(w), ctr, w) - ctr          # relative elevation, metres
            out[i, 0] = np.clip(w / 200.0, -3, 3)            # fixed scaling, no train stats
    if cache:
        np.savez_compressed(cache, p=out)
    return out


def make_blocks(along, edges):
    return np.clip(np.digitize(along, edges[1:-1]), 0, N_BLOCKS - 1)


# --------------------------------------------------------------- models ------
def make_sklearn(kind):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(
            penalty="l2", C=1.0, max_iter=3000, class_weight="balanced"))
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                  class_weight="balanced", random_state=42, n_jobs=-1)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def platt(z_cal, y_cal):
    m = LogisticRegression(C=1e6, max_iter=1000)
    m.fit(z_cal.reshape(-1, 1), y_cal)
    return lambda z: m.predict_proba(np.asarray(z).reshape(-1, 1))[:, 1]


def build_net(n_tab, use_patch, use_tab):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if use_patch:
                def blk(i, o):
                    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                         nn.ReLU(), nn.MaxPool2d(2))
                self.a = nn.Sequential(blk(1, 16), blk(16, 32),
                                       nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
                                       nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                       nn.Dropout(0.3))
            if use_tab:
                self.b = nn.Sequential(nn.Linear(n_tab, 32), nn.ReLU(), nn.Dropout(0.3),
                                       nn.Linear(32, 16), nn.ReLU())
            d = (64 if use_patch else 0) + (16 if use_tab else 0)
            self.h = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))

        def forward(self, p, t):
            parts = []
            if use_patch:
                parts.append(self.a(p))
            if use_tab:
                parts.append(self.b(t))
            import torch
            return self.h(torch.cat(parts, 1)).squeeze(1)
    return Net()


def train_net(cfg, tab, patch, y, seed, epochs):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    net = build_net(tab.shape[1], cfg["patch"], cfg["tab"])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    pw = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    T, P, Y = (torch.tensor(tab, dtype=torch.float32), torch.tensor(patch),
               torch.tensor(y, dtype=torch.float32))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Y), generator=g)
        for i in range(0, len(Y), 64):
            ix = perm[i:i + 64]
            if len(ix) < 2:
                continue
            opt.zero_grad()
            lossf(net(P[ix], T[ix]), Y[ix]).backward()
            opt.step()
    net.eval()
    return net


def net_logits(net, tab, patch):
    import torch
    with torch.no_grad():
        return net(torch.tensor(patch), torch.tensor(tab, dtype=torch.float32)).numpy()


def fit_predict(cfg, tr, cal, targets, seeds, epochs):
    """Return per-target dict(raw=probability, cal=Platt-calibrated probability)."""
    cols = cfg["cols"]
    if cfg["model"] in ("lr", "rf"):
        full_X = np.vstack([tr["tab"][cols].values, cal["tab"][cols].values])
        full_y = np.r_[tr["y"], cal["y"]]
        m_full = make_sklearn(cfg["model"]).fit(full_X, full_y)
        m_part = make_sklearn(cfg["model"]).fit(tr["tab"][cols].values, tr["y"])
        pl = platt(logit(m_part.predict_proba(cal["tab"][cols].values)[:, 1]), cal["y"])
        out = []
        for t in targets:
            Xt = t["tab"][cols].values
            out.append({"raw": m_full.predict_proba(Xt)[:, 1],
                        "cal": pl(logit(m_part.predict_proba(Xt)[:, 1]))})
        return out
    sc = StandardScaler().fit(tr["tab"][cols].values) if cfg["tab"] else None
    prep = (lambda d: sc.transform(d["tab"][cols].values)) if cfg["tab"] else \
           (lambda d: np.zeros((len(d["patch"]), 1)))
    raws, cals = [None] * len(targets), [None] * len(targets)
    acc_raw = [[] for _ in targets]
    acc_cal = [[] for _ in targets]
    for s in range(seeds):
        net = train_net(cfg, prep(tr), tr["patch"], tr["y"], 1000 + s, epochs)
        pl = platt(net_logits(net, prep(cal), cal["patch"]), cal["y"])
        for k, t in enumerate(targets):
            z = net_logits(net, prep(t), t["patch"])
            acc_raw[k].append(sigmoid(z))
            acc_cal[k].append(pl(z))
    return [{"raw": np.mean(a, 0), "cal": np.mean(b, 0)} for a, b in zip(acc_raw, acc_cal)]


# ------------------------------------------------------------ evaluation -----
def subset(d, idx):
    return {"tab": d["tab"].iloc[idx], "patch": d["patch"][idx],
            "y": d["y"][idx] if "y" in d else None}


def run_config(cfg, D, E, edges, seeds, epochs):
    n = len(D["y"])
    oof_raw, oof_cal = np.full(n, np.nan), np.full(n, np.nan)
    eval_raw = np.full(len(E["tab"]), np.nan) if E else None
    rng = np.random.default_rng(7)
    for k in range(N_BLOCKS):
        lo, hi = edges[k], edges[k + 1]
        te = D["block"] == k
        if D["y"][te].sum() < MIN_POS:
            print(f"   block {k + 1}: skipped (<{MIN_POS} test positives)")
            continue
        tr_all = np.where((D["block"] != k) & ~((D["along"] > lo - BUFFER_KM) &
                                                (D["along"] < hi + BUFFER_KM)))[0]
        chunks = np.unique((D["along"][tr_all] // CHUNK_KM).astype(int))
        held = set(rng.choice(chunks, max(2, int(len(chunks) * PLATT_FRACTION)), replace=False))
        is_cal = np.array([int(a // CHUNK_KM) in held for a in D["along"][tr_all]])
        tr, cal = tr_all[~is_cal], tr_all[is_cal]
        if D["y"][cal].sum() < 2 or (D["y"][cal] == 0).sum() < 2:       # degenerate split
            cal = tr_all[::5]
            tr = np.setdiff1d(tr_all, cal)
        targets = [subset(D, np.where(te)[0])]
        if E is not None:
            em = np.where(E["block"] == k)[0]
            targets.append(subset(E, em))
        res = fit_predict(cfg, subset(D, tr), subset(D, cal), targets, seeds, epochs)
        oof_raw[te], oof_cal[te] = res[0]["raw"], res[0]["cal"]
        if E is not None and len(em):
            eval_raw[em] = res[1]["raw"]
    return oof_raw, oof_cal, eval_raw


def per_block_auc(y, s, block):
    out = []
    for k in range(N_BLOCKS):
        m = (block == k) & np.isfinite(s)
        out.append(roc_auc_score(y[m], s[m]) if m.sum() and 0 < y[m].sum() < m.sum()
                   and y[m].sum() >= MIN_POS else np.nan)
    return np.array(out)


def segment_spearman(E, eval_scores, seg_len, dens):
    if E is None or eval_scores is None or not np.isfinite(eval_scores).any():
        return np.nan, np.nan
    df = pd.DataFrame({"seg": E["seg"], "s": eval_scores}).dropna()
    p90 = df.groupby("seg")["s"].quantile(0.90)
    d = dens.reindex(p90.index)
    ok = d.notna()
    if ok.sum() < 5:
        return np.nan, np.nan
    r = spearmanr(p90[ok], d[ok])
    return float(r.correlation), float(r.pvalue)


def sens_spec(y, p):
    rows = {}
    for t in (0.25, 0.50, 0.75):
        pred = p >= t
        tp, fn = (pred & (y == 1)).sum(), (~pred & (y == 1)).sum()
        tn, fp = (~pred & (y == 0)).sum(), (pred & (y == 0)).sum()
        rows[f"sens@{t}"] = tp / max(1, tp + fn)
        rows[f"spec@{t}"] = tn / max(1, tn + fp)
    return rows


def boot_indices(along, B, seed=11):
    chunk = (along // CHUNK_KM).astype(int)
    ids = np.unique(chunk)
    where = {c: np.where(chunk == c)[0] for c in ids}
    rng = np.random.default_rng(seed)
    return [np.concatenate([where[c] for c in rng.choice(ids, len(ids))]) for _ in range(B)]


def boot_auc(y, s, boots):
    v = []
    for ix in boots:
        if 0 < y[ix].sum() < len(ix):
            v.append(roc_auc_score(y[ix], s[ix]))
        else:
            v.append(np.nan)
    return np.array(v)


# ------------------------------------------------------------------ main -----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--dem")
    ap.add_argument("--eval-points", help="CSV of road points every 250 m (lon, lat, along_km, "
                                          "segment_id + the same feature columns)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--only", choices=["classical", "all"], default="all")
    ap.add_argument("--ablation-model", choices=["cnn", "rf", "both"], default="both")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.epochs, a.boot = 1, 6, 100
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    raw = pd.read_csv(a.train_csv)
    lon, lat, lab, alo = (pick(raw, k) for k in ("lon", "lat", "label", "along"))
    raw = raw.sort_values(alo).reset_index(drop=True)
    litho, widen = resolve_features(raw)
    all14 = TERRAIN8 + litho + widen
    y = raw[lab].astype(int).values
    along = raw[alo].values.astype(float)
    edges = np.quantile(along, np.linspace(0, 1, N_BLOCKS + 1))
    print(f"{len(raw)} points, {y.sum()} positives, blocks at km {np.round(edges, 1).tolist()}")

    need_cnn = a.only == "all"
    if need_cnn and not a.dem:
        sys.exit("ERROR: --dem is required for the CNN configurations (or use --only classical)")
    patch = (extract_patches(a.dem, raw[lon].values, raw[lat].values,
                             os.path.join(a.out, "patches_train.npz")) if need_cnn
             else np.zeros((len(raw), 1, 1, 1), np.float32))
    D = {"tab": raw[all14].reset_index(drop=True), "patch": patch, "y": y, "along": along,
         "block": make_blocks(along, edges)}

    # ---- evaluation points (needed only for Spearman)
    E, dens = None, None
    if a.eval_points:
        ev = pd.read_csv(a.eval_points)
        e_alo, e_seg = pick(ev, "along"), pick(ev, "seg")
        e_lon, e_lat = pick(ev, "lon", False), pick(ev, "lat", False)
        for c in all14:
            if c not in ev.columns:
                ev[c] = np.nan
        ep = (extract_patches(a.dem, ev[e_lon].values, ev[e_lat].values,
                              os.path.join(a.out, "patches_eval.npz"))
              if need_cnn and e_lon else np.zeros((len(ev), 1, 1, 1), np.float32))
        E = {"tab": ev[all14].reset_index(drop=True), "patch": ep, "seg": ev[e_seg].values,
             "along": ev[e_alo].values.astype(float),
             "block": make_blocks(ev[e_alo].values.astype(float), edges)}
        g = ev.groupby(e_seg)[e_alo]
        seg_len = (g.max() - g.min() + 0.25)
        pos_km = along[y == 1]
        cnt = pd.Series({s: ((pos_km >= g.min()[s] - 0.125) & (pos_km <= g.max()[s] + 0.125)).sum()
                         for s in seg_len.index})
        dens = cnt / seg_len
        print(f"eval points: {len(ev)}, segments: {len(seg_len)}, landslides matched to segments: {cnt.sum()}")
    else:
        print("[info] no --eval-points: Spearman column will be empty (see playbook step 6)")

    def cfg(name, model, cols, patch_=False, tab=True):
        return dict(name=name, model=model, cols=cols, patch=patch_, tab=tab)

    main_cfgs = [cfg("C0", "lr", TERRAIN8), cfg("C1", "rf", TERRAIN8), cfg("C2", "rf", all14)]
    if need_cnn:
        main_cfgs += [cfg("C3", "cnn", all14, True, True), cfg("C4", "cnn", all14, True, False),
                      cfg("C5", "cnn", all14, False, True)]

    def drop(cols, names):
        return [c for c in cols if c not in names]
    abl = {"A1": ("curvature", ["dem_curvature"]), "A2": ("TPI_300m", ["dem_tpi_300m"]),
           "A3": ("lithozone", litho), "A4": ("road-widening", widen),
           "A6": ("aspect sin+cos", ["dem_aspect_sin", "dem_aspect_cos"])}

    results, oofs, evals = {}, {}, {}

    def go(c):
        print(f"[{time.time() - t0:5.0f}s] {c['name']}  ({c['model']}, {len(c['cols'])} tab features"
              f"{', patch' if c['patch'] else ''}{'' if c['tab'] else ', no tab'})")
        r, cl, ev_ = run_config(c, D, E, edges, a.seeds, a.epochs)
        results[c["name"]], oofs[c["name"]] = c, {"raw": r, "cal": cl}
        evals[c["name"]] = ev_

    for c in main_cfgs:
        go(c)
    if need_cnn and a.ablation_model in ("cnn", "both"):
        for k, (_, rm) in abl.items():
            if rm:
                go(cfg(k, "cnn", drop(all14, rm), True, True))
    if a.ablation_model in ("rf", "both"):
        for k, (_, rm) in abl.items():
            if rm:
                go(cfg(k + "_rf", "rf", drop(all14, rm)))

    # ---- metrics
    boots = boot_indices(along, a.boot)
    ok = np.isfinite(oofs["C1"]["raw"])
    base_boot = boot_auc(y, np.nan_to_num(oofs["C1"]["raw"]), boots)
    rows, blk_rows, ss_rows = [], [], []
    for name, c in results.items():
        s, p_cal = oofs[name]["raw"], oofs[name]["cal"]
        m = np.isfinite(s)
        pb = per_block_auc(y, s, D["block"])
        bb = boot_auc(y, np.nan_to_num(s), boots)
        rho, pv = segment_spearman(E, evals[name], None, dens)
        rows.append(dict(config=name, model=c["model"], n_tab=len(c["cols"]) if c["tab"] else 0,
                         patch=c["patch"],
                         block_mean_auc=np.nanmean(pb), block_sd=np.nanstd(pb, ddof=1),
                         pooled_auc=roc_auc_score(y[m], s[m]),
                         pooled_ci_lo=np.nanpercentile(bb, 2.5), pooled_ci_hi=np.nanpercentile(bb, 97.5),
                         pr_auc=average_precision_score(y[m], s[m]),
                         brier=brier_score_loss(y[m], p_cal[m]),
                         brier_uncalibrated=brier_score_loss(y[m], np.clip(s[m], 0, 1)),
                         spearman_rho=rho, spearman_p=pv,
                         d_pooled_vs_C1=roc_auc_score(y[m], s[m]) - roc_auc_score(y[ok], oofs["C1"]["raw"][ok]),
                         d_ci_lo=np.nanpercentile(bb - base_boot, 2.5),
                         d_ci_hi=np.nanpercentile(bb - base_boot, 97.5)))
        for k in range(N_BLOCKS):
            blk_rows.append(dict(config=name, block=k + 1, auc=pb[k]))
        ss_rows.append(dict(config=name, **sens_spec(y[m], p_cal[m])))
    T = pd.DataFrame(rows)
    # C6 = same trained networks as C3, probabilities not Platt-scaled
    if "C3" in results:
        c3 = T[T.config == "C3"].iloc[0].to_dict()
        c3.update(config="C6", brier=c3["brier_uncalibrated"])
        T = pd.concat([T, pd.DataFrame([c3])], ignore_index=True)
        a7 = c3.copy()
        a7.update(config="A7")
        T = pd.concat([T, pd.DataFrame([a7])], ignore_index=True)
        a5 = T[T.config == "C5"].iloc[0].to_dict()      # removing the patch branch IS config C5
        a5.update(config="A5")
        T = pd.concat([T, pd.DataFrame([a5])], ignore_index=True)
    T.to_csv(os.path.join(a.out, "all_results.csv"), index=False, float_format="%.4f")
    pd.DataFrame(blk_rows).to_csv(os.path.join(a.out, "per_block_auc.csv"), index=False, float_format="%.4f")
    pd.DataFrame(ss_rows).to_csv(os.path.join(a.out, "sens_spec.csv"), index=False, float_format="%.4f")
    pd.DataFrame({"along_km": along, "label": y, "block": D["block"],
                  **{f"{n}": v["raw"] for n, v in oofs.items()}}
                 ).to_csv(os.path.join(a.out, "oof_scores.csv"), index=False, float_format="%.5f")

    # ---- tables as the docx wants them
    t3 = T[T.config.isin(["C0", "C1", "C2", "C3", "C4", "C5", "C6"])].copy()
    t3.to_csv(os.path.join(a.out, "table3.csv"), index=False, float_format="%.4f")
    t4 = T[T.config.isin(list(abl) + ["A5", "A7"])].copy() if need_cnn else pd.DataFrame()
    if need_cnn:
        c5 = T[T.config == "C5"].iloc[0].to_dict()
        c5.update(config="A5")             # removing the patch branch IS config C5
        t4 = pd.concat([t4[t4.config != "A5"], pd.DataFrame([c5])], ignore_index=True)
        t4 = t4.sort_values("config")
        t4.to_csv(os.path.join(a.out, "table4.csv"), index=False, float_format="%.4f")

    make_figures(a.out, y, oofs, results, T, boots, need_cnn, abl, a.boot)
    json.dump({"args": vars(a), "n": int(len(y)), "positives": int(y.sum()),
               "block_edges_km": edges.tolist(), "litho_cols": litho, "widen": widen,
               "features_14": all14, "runtime_s": round(time.time() - t0)},
              open(os.path.join(a.out, "run_log.json"), "w"), indent=1)
    print(T[["config", "block_mean_auc", "pooled_auc", "pr_auc", "brier", "spearman_rho"]]
          .round(3).to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f}s. Files are in {a.out}/")


def make_figures(out, y, oofs, results, T, boots, need_cnn, abl, B):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    NAVY, ORG, GREY = "#0f3560", "#b8650a", "#888888"
    labels = {"C0": "C0 LR-8", "C1": "C1 RF-8", "C2": "C2 RF-14", "C3": "C3 MI-CNN",
              "C4": "C4 CNN only", "C5": "C5 FC only"}
    names = [n for n in labels if n in oofs]
    fpr_grid = np.linspace(0, 1, 101)
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.2))
    axs = axs.ravel()
    for ax, n in zip(axs, names):
        s = np.nan_to_num(oofs[n]["raw"])
        fpr, tpr, _ = roc_curve(y, s)
        curves = []
        for ix in boots[:min(B, 500)]:
            if 0 < y[ix].sum() < len(ix):
                f, t, _ = roc_curve(y[ix], s[ix])
                curves.append(np.interp(fpr_grid, f, t))
        lo, hi = np.percentile(curves, [2.5, 97.5], axis=0)
        ax.fill_between(fpr_grid, lo, hi, color=NAVY, alpha=0.18, lw=0)
        ax.plot(fpr, tpr, color=NAVY, lw=2)
        ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
        r = T[T.config == n].iloc[0]
        ax.set_title(f"{labels[n]}   AUC {r.pooled_auc:.3f} [{r.pooled_ci_lo:.2f}, {r.pooled_ci_hi:.2f}]",
                     fontsize=9.5)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_aspect("equal"); ax.grid(alpha=0.25)
    ax = axs[len(names)]
    for i, n in enumerate(names):
        f, t, _ = roc_curve(y, np.nan_to_num(oofs[n]["raw"]))
        ax.plot(f, t, lw=1.6, label=labels[n], color=plt.cm.tab10(i))
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    ax.set_title("All configurations (pooled OOF)", fontsize=9.5); ax.legend(fontsize=7.5)
    ax.set_aspect("equal"); ax.grid(alpha=0.25)
    for ax in axs[len(names) + 1:]:
        ax.axis("off")
    fig.suptitle("Figure 8. Pooled out-of-fold ROC, 6-block spatial CV, 2 km buffer. "
                 "Band = 95% block-bootstrap interval.", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(out, "fig8_roc.png"), dpi=200)
    plt.close(fig)

    if not need_cnn:
        return
    ids = ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]
    short = {"A1": "No curvature", "A2": "No TPI", "A3": "No lithozone", "A4": "No widening",
             "A5": "No DEM patch", "A6": "No aspect", "A7": "No calibration"}
    full = T[T.config == "C3"].iloc[0]
    pb = pd.read_csv(os.path.join(out, "per_block_auc.csv"))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    vals, sds = [], []
    for k in ids:
        r = T[T.config == k]
        vals.append(r.block_mean_auc.iloc[0] if len(r) else np.nan)
        sds.append(r.block_sd.iloc[0] if len(r) else np.nan)
    cols = [ORG if k == "A7" else NAVY for k in ids]
    ax.bar(range(7), vals, yerr=sds, color=cols, capsize=4, width=0.62)
    ax.axhline(full.block_mean_auc, color="#000", ls="--", lw=1.2,
               label=f"Full MI-CNN (C3) = {full.block_mean_auc:.3f}")
    ax.axhline(0.5, color=GREY, ls=":", lw=1, label="Chance")
    ax.set_xticks(range(7)); ax.set_xticklabels([f"{k}\n{short[k]}" for k in ids], fontsize=8.5)
    ax.set_ylabel("Block-mean AUC (error bar = SD over 6 blocks)")
    lo = np.nanmin(np.array(vals) - np.nan_to_num(sds)) - 0.03
    ax.set_ylim(max(0.4, lo), 0.9); ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25)
    ax.set_title("Figure 9. Ablation study (A7 equals C3 by construction: Platt scaling is monotone)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig9_ablation.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
