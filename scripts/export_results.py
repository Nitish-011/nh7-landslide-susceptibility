"""Collect intermediate outputs into the tables of the paper (results/tables/*.csv) and the
out-of-fold predictions (results/predictions/*.csv). Run after all experiment scripts."""
import os, sys, glob, json, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
I = os.path.join(ROOT, "results", "intermediate")
TAB = os.path.join(ROOT, "results", "tables"); PRED = os.path.join(ROOT, "results", "predictions")
os.makedirs(TAB, exist_ok=True); os.makedirs(PRED, exist_ok=True)
J = lambda f: json.load(open(os.path.join(I, f)))
have = lambda f: os.path.exists(os.path.join(I, f))
d = load(); y = d.label.values; B = d.block_id.values
runs = lambda k: [np.load(f) for f in sorted(glob.glob(os.path.join(I, f"oof_{k}_s*.npy")))]
bmean = lambda p: float(np.mean([roc_auc_score(y[B == b], p[B == b]) for b in range(6)]))
save = lambda df, name: (df.to_csv(os.path.join(TAB, name), index=False), print("wrote", name))
r3 = lambda x: round(float(x), 3)

st = J("stats.json"); S = st["summary"]; C = st["comparisons"]
cal = J("calib.json"); calc = J("calib_cnn.json") if have("calib_cnn.json") else None
CFG = [("C0", "Logistic regression", "8 terrain", "C0_LR8"), ("C10", "Logistic regression", "13 tabular", "LR13"),
       ("C1", "Random Forest", "8 terrain", "C1_RF8"), ("C2", "Random Forest", "13 tabular", "C2_RF13"),
       ("C7", "Gradient boosting (LightGBM)", "8 terrain", "GBM8"), ("C8", "Gradient boosting (LightGBM)", "13 tabular", "GBM13"),
       ("C9", "SVM (RBF)", "13 tabular", "SVM13"), ("C3", "MI-CNN", "33x33 patch + 13 tabular", "C3_MICNN"),
       ("C4", "CNN, patch only", "33x33 patch", "C4_CNNpatch"), ("C5", "Tabular network", "13 tabular", "C5_FCcode"),
       ("C11", "Logistic regression (post hoc)", "slope + local relief", "LR2"), ("C12", "Logistic regression (post hoc)", "slope", "LR1slope")]
CFG = [c for c in CFG if c[3] in S]
brier = {k: np.mean([r["brier_infold_platt"] for r in v]) for k, v in cal.items() if not k.startswith("ref")}
if calc:
    brier["C3_MICNN"] = np.mean([r["brier_infold_platt"] for r in calc])

# Table 3
save(pd.DataFrame([dict(config=c, model=m, features=f, seeds=S[k]["n_seeds"], block_mean_auc=r3(S[k]["block_mean"]),
                        seed_sd=r3(S[k]["seed_sd"]), sd_across_blocks=r3(S[k]["across_block_sd"]), pooled_oof_auc=r3(S[k]["pooled"]),
                        pr_auc=r3(S[k]["prauc"]), brier_infold_platt=r3(brier[k]) if k in brier else None) for c, m, f, k in CFG]),
     "table03_performance.csv")
# Table 4
rows = []
for k, n in [("C0_LR8", "C0 LR-8"), ("C1_RF8", "C1 RF-8"), ("C2_RF13", "C2 RF-13"), ("GBM13", "C8 GBM-13"), ("C3_MICNN", "C6 MI-CNN (uncalibrated)")]:
    f = os.path.join(I, "oof_C3_MICNN_s0.npy" if k == "C3_MICNN" else f"infold_{k}_s0.npy")
    if not os.path.exists(f):
        continue
    p = np.load(f); r = {"config": n}
    for t in [0.25, 0.5, 0.75]:
        r[f"sens_{t}"] = r3(((p >= t) & (y == 1)).sum() / (y == 1).sum()); r[f"spec_{t}"] = r3(((p < t) & (y == 0)).sum() / (y == 0).sum())
    rows.append(r)
save(pd.DataFrame(rows), "table04_sensitivity_specificity.csv")
# Table 5
save(pd.DataFrame([dict(comparison=k.replace(" - ", " minus "), delta_block_mean_auc=r3(v["block_mean_diff"]), ci95_low=r3(v["block_ci"][0]),
                        ci95_high=r3(v["block_ci"][1]), delta_pooled_auc=r3(v["pooled_diff"]), pooled_ci95_low=r3(v["pooled_ci"][0]),
                        pooled_ci95_high=r3(v["pooled_ci"][1]), distinguishable=bool(v["block_ci"][0] > 0 or v["block_ci"][1] < 0)) for k, v in C.items()]),
     "table05_paired_differences.csv")
# Table 6
rows = []
for k, v in list(cal.items()) + ([("C3_MICNN", calc)] if calc else []):
    if k.startswith("ref"):
        continue
    m = lambda f: r3(np.mean([r[f] for r in v]))
    rows.append(dict(config=k, seeds=len(v), brier_uncalibrated=m("brier_raw"), brier_pooled_oof_platt=m("brier_oof_platt"),
                     brier_infold_platt=m("brier_infold_platt"), mean_pred_uncalibrated=m("mean_pred_raw"), mean_pred_infold=m("mean_pred_infold")))
save(pd.DataFrame(rows), "table06_calibration.csv")
# Table 7, S5
sm = J("sampling.json")
save(pd.DataFrame([dict(block=f"B{int(b) + 1}", background_points=int((B == int(b)).sum() - y[B == int(b)].sum()),
                        widened_background=r3(sm["widened_rate_by_block"]["0"][b]), landslides=int(y[B == int(b)].sum()),
                        widened_landslides=r3(sm["widened_rate_by_block"]["1"][b])) for b in sorted(sm["widened_rate_by_block"]["0"])]),
     "table07_road_widening_by_block.csv")
save(pd.DataFrame([dict(stratum=k, n=sm[k]["n"], n_landslides=sm[k]["n_pos"], auc_rf13=r3(sm[k]["auc_rf13"]), auc_rf12=r3(sm[k]["auc_rf12"]))
                   for k in ["stratum_widened0", "stratum_widened1"]]), "tableS5a_widening_strata.csv")
mb = {}
for k, s_, a, b in sm["matched_bg"]["runs"]:
    mb.setdefault(k, []).append((a, b))
save(pd.DataFrame([dict(model=k, block_mean_auc=r3(np.mean([a for a, _ in v])), sd=r3(np.std([a for a, _ in v], ddof=1)),
                        pooled_auc=r3(np.mean([b for _, b in v]))) for k, v in mb.items()]), "tableS5b_widening_matched_background.csv")
# Table 8, S3
imp = J("importance.json")
save(pd.DataFrame([dict(group=g, mean_auc_loss=r3(np.mean(v)), min=r3(min(v)), max=r3(max(v)), blocks_positive=sum(1 for x in v if x > 0))
                   for g, v in imp["perm_groups"].items()]), "table08a_importance_groups.csv")
save(pd.DataFrame([dict(feature=f, permutation_auc_loss=r3(np.mean(imp["perm"][f])), mean_abs_shap=r3(imp["mean_abs_shap"][f]))
                   for f in sorted(imp["perm"], key=lambda f: -np.mean(imp["perm"][f]))]), "table08b_importance_features.csv")
lc = imp["learning_curve"]
save(pd.DataFrame([dict(model="Random Forest (13)", **{f"frac_{q}": r3(np.mean(lc[f"rf_{q}"])) for q in ["0.25", "0.5", "0.75", "1.0"]})]),
     "tableS3_learning_curve.csv")
# Table 9
if have("segments.json"):
    seg = J("segments.json")
    save(pd.DataFrame(seg["table"]).round(3), "table09_segments.csv")
# Table 10 (CNN ablation)
if S.get("C3_MICNN"):
    c3 = [bmean(p) for p in runs("C3_MICNN")]; m3 = np.mean(c3); sd3 = np.std(c3, ddof=1)
    rows = []
    for k, lab in [("A1", "curvature"), ("A2", "TPI (300 m)"), ("A3", "lithology"), ("A4", "road widening"), ("A5", "DEM patch (= C5)"), ("A6", "aspect")]:
        v = [bmean(p) for p in runs("C5_FCcode" if k == "A5" else k)]
        if v:
            rows.append(dict(id=k, removed=lab, seeds=len(v), block_mean_auc=r3(np.mean(v)), delta_vs_C3=r3(np.mean(v) - m3), c3_seed_sd=r3(sd3)))
    save(pd.DataFrame(rows), "table10_cnn_ablation.csv")
    crop = []
    for k in (9, 17):
        v = [bmean(p) for p in runs(f"C3crop{k}")]
        if v:
            crop.append(dict(window=f"{k}x{k}", seeds=len(v), block_mean_auc=r3(np.mean(v))))
    crop.append(dict(window="33x33", seeds=len(c3), block_mean_auc=r3(m3)))
    save(pd.DataFrame(crop), "section8_2_patch_size.csv")
# S1, S2, S4, S6
m1 = J("m1.json"); mt = lambda k: np.mean(np.array(m1[k]), 0)
NM = {"C0_LR8": "C0 LR-8", "C2_RF13": "C2 RF-13", "GBM13": "C8 GBM-13"}
save(pd.DataFrame([dict(model=n, random_cv_pooled=r3(np.mean(m1[f"{k}_randomCV_pooled"])), spatial_cv_pooled=r3(mt(f"{k}_buf2")[1]),
                        inflation=r3(np.mean(m1[f"{k}_randomCV_pooled"]) - mt(f"{k}_buf2")[1])) for k, n in NM.items()]), "tableS1a_random_vs_spatial_cv.csv")
save(pd.DataFrame([dict(model=n, **{f"buffer_{b}km": r3(mt(f"{k}_buf{b}")[0]) for b in ["0", "0.5", "1", "2", "5"]}) for k, n in NM.items()]), "tableS1b_buffer.csv")
save(pd.DataFrame([dict(model=n, **{f"K{q}": r3(mt(f"{k}_K{q}")[0]) for q in [4, 6, 8, 10]}) for k, n in NM.items()]), "tableS1c_block_count.csv")
tun = J("tuning.json"); dflt = {"lr": "LR13", "rf": "C2_RF13", "gbm": "GBM13", "svm": "SVM13"}
save(pd.DataFrame([dict(model=k, block_mean_default=r3(S[dflt[k]]["block_mean"]), block_mean_tuned=r3(tun[k]["block_mean"]),
                        pooled_default=r3(S[dflt[k]]["pooled"]), pooled_tuned=r3(tun[k]["pooled"]), chosen=json.dumps(tun[k]["chosen"])) for k in dflt]),
     "tableS2_tuning.csv")
dr = J("drop.json")
save(pd.DataFrame([dict(model=n, all13=r3(S[full]["block_mean"]), **{x: r3(dr[f"{x}_{k}"]["block_mean"]) for x in ["no_elev", "no_lith", "no_road"]})
                   for k, n, full in [("rf", "Random Forest", "C2_RF13"), ("gbm", "Gradient boosting", "GBM13"), ("lr", "Logistic regression", "LR13")]]),
     "tableS4_tabular_ablation.csv")
save(pd.DataFrame([dict(config=c, **{f"B{i + 1}": v for i, v in enumerate(S[k]["per_block"])}) for c, m, f, k in CFG]), "tableS6_per_block_auc.csv")

# predictions
base = d[["latitude", "longitude", "label", "block_id", "along_km"]].copy(); base.insert(0, "point_index", np.arange(len(d)))
allp = base.copy(); meanp = base.copy()
for f in sorted(glob.glob(os.path.join(I, "oof_*_s*.npy"))):
    allp[re.sub(r"^oof_|\.npy$", "", os.path.basename(f))] = np.round(np.load(f), 5)
for f in sorted(glob.glob(os.path.join(I, "infold_*_s*.npy"))):
    allp["calibrated_" + re.sub(r"^infold_|\.npy$", "", os.path.basename(f))] = np.round(np.load(f), 5)
for c, m, f_, k in CFG:
    meanp[f"{c}_{k}"] = np.round(np.mean(runs(k), 0), 5)
allp.to_csv(os.path.join(PRED, "oof_predictions_all_runs.csv"), index=False)
meanp.to_csv(os.path.join(PRED, "oof_predictions_mean_over_seeds.csv"), index=False)
print("wrote predictions:", allp.shape, meanp.shape)
