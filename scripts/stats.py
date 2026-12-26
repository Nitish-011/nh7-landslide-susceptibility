"""Summary table over seeds and one noise measure for all comparisons:
paired bootstrap of 5-km road chunks resampled within each block, with a random seed drawn
per model per replicate, so the interval covers both spatial-sampling and seed variability."""
import os
import sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "intermediate") + "/"
d = load(); y = d.label.values; blocks = d.block_id.values
chunk = np.floor((d.along_km.values - d.along_km.min()) / 5.0).astype(int)
names = ["C3_MICNN", "C4_CNNpatch", "C5_FCcode", "LR1slope", "LR2", "C0_LR8", "LR13", "C1_RF8", "C2_RF13", "GBM8", "GBM13", "SVM13"]
runs = {n: [np.load(f) for f in sorted(glob.glob(f"{R}oof_{n}_s*.npy"))] for n in names}


def block_mean(p, idx=None):
    vals = []
    for b in range(6):
        m = np.where(blocks == b)[0] if idx is None else idx[blocks[idx] == b]
        vals.append(roc_auc_score(y[m], p[m]))
    return float(np.mean(vals))

summary = {}
for n, rs in runs.items():
    bm = [block_mean(p) for p in rs]
    pb = [[roc_auc_score(y[blocks == b], p[blocks == b]) for b in range(6)] for p in rs]
    summary[n] = dict(n_seeds=len(rs), block_mean=float(np.mean(bm)), seed_sd=float(np.std(bm, ddof=1)) if len(rs) > 1 else 0.0,
                      across_block_sd=float(np.mean([np.std(x, ddof=1) for x in pb])),
                      per_block=list(np.round(np.mean(pb, axis=0), 3)),
                      pooled=float(np.mean([roc_auc_score(y, p) for p in rs])),
                      prauc=float(np.mean([average_precision_score(y, p) for p in rs])))

rng = np.random.default_rng(42)
B = 1000
# pre-build per-block chunk lists
blk_chunks = {b: np.unique(chunk[blocks == b]) for b in range(6)}
chunk_idx = {c: np.where(chunk == c)[0] for c in np.unique(chunk)}
reps = []
for _ in range(B):
    idx = []
    for b in range(6):
        cs = rng.choice(blk_chunks[b], len(blk_chunks[b]), replace=True)
        idx.append(np.concatenate([chunk_idx[c][blocks[chunk_idx[c]] == b] for c in cs]))
    reps.append(np.concatenate(idx))

pairs = [("C3_MICNN", "C1_RF8"), ("C3_MICNN", "C2_RF13"), ("C3_MICNN", "GBM13"), ("C3_MICNN", "C5_FCcode"), ("C4_CNNpatch", "C1_RF8"), ("LR2", "C2_RF13"), ("LR2", "GBM13"), ("C2_RF13", "C1_RF8"), ("GBM13", "C2_RF13"), ("LR13", "C2_RF13"),
         ("SVM13", "C2_RF13"), ("C0_LR8", "C1_RF8"), ("GBM13", "C1_RF8")]
comp = {}
for a, b in pairs:
    dbm, dpo = [], []
    for idx in reps:
        pa = runs[a][rng.integers(len(runs[a]))]; pb_ = runs[b][rng.integers(len(runs[b]))]
        try:
            dbm.append(block_mean(pa, idx) - block_mean(pb_, idx))
        except ValueError:
            continue
        dpo.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb_[idx]))
    comp[f"{a} - {b}"] = dict(block_mean_diff=summary[a]["block_mean"] - summary[b]["block_mean"],
                              block_ci=[float(np.percentile(dbm, 2.5)), float(np.percentile(dbm, 97.5))],
                              pooled_diff=summary[a]["pooled"] - summary[b]["pooled"],
                              pooled_ci=[float(np.percentile(dpo, 2.5)), float(np.percentile(dpo, 97.5))],
                              n_valid=len(dbm))
# width of the noise interval for a null comparison: RF13 seed vs RF13 seed
dnull = []
for idx in reps[:300]:
    i, j = rng.choice(len(runs["C2_RF13"]), 2, replace=False)
    dnull.append(block_mean(runs["C2_RF13"][i], idx) - block_mean(runs["C2_RF13"][j], idx))
out = dict(summary=summary, comparisons=comp, n_boot=B, chunk_km=5,
           n_chunks=int(len(np.unique(chunk))))
json.dump(out, open(R + "stats.json", "w"), indent=1)
for n, s in summary.items():
    print(f"{n:8s} bm {s['block_mean']:.3f} seedSD {s['seed_sd']:.3f} blockSD {s['across_block_sd']:.3f} pooled {s['pooled']:.3f} pr {s['prauc']:.3f} {s['per_block']}")
for k, v in comp.items():
    print(f"{k:22s} dBM {v['block_mean_diff']:+.3f} [{v['block_ci'][0]:+.3f},{v['block_ci'][1]:+.3f}]  dPooled {v['pooled_diff']:+.3f} [{v['pooled_ci'][0]:+.3f},{v['pooled_ci'][1]:+.3f}] n={v['n_valid']}")
