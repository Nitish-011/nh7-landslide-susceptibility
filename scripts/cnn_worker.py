"""Run CNN tasks split across workers (one torch thread each). Usage: python cnn_worker.py <worker> <n_workers>"""
import os, sys, json, time
import numpy as np, torch
import cnn
from cnn import *
torch.set_num_threads(1)
full = cnn.P.copy()
T = [("C3_MICNN", s) for s in range(10)] + [("C5_FCcode", s) for s in range(10)] + [("C4_CNNpatch", s) for s in range(3)] \
    + [("calib", 0)] + [(f"C3crop{k}", s) for k in (9, 17) for s in range(3)] + [(a, s) for a in ABL for s in range(2)]
w, n = int(sys.argv[1]), int(sys.argv[2])
for i, (name, s) in enumerate(T):
    if i % n != w:
        continue
    f = f"{R}/oof_{name}_s{s}.npy" if name != "calib" else f"{R}/calib_cnn.json"
    if os.path.exists(f):
        continue
    t0 = time.time()
    if name.startswith("C3crop"):
        k = int(name[6:]); h = k // 2
        cnn.P = full[:, :, 16 - h:16 + h + 1, 16 - h:16 + h + 1].copy()
        np.save(f, oof(CFG["C3_MICNN"], s)); cnn.P = full
    elif name in ABL:
        np.save(f, oof((ABL[name], True), s))
    elif name == "calib":
        raw = np.zeros(len(d)); inf = np.zeros(len(d))
        for tr, te in folds(d, B, 2.0):
            inner = np.zeros(len(d)); m = np.zeros(len(d), bool)
            for itr, ite in sub_folds(tr, 5):
                inner[ite] = fit_score(CFG["C3_MICNN"], itr, [ite], s)[0]; m[ite] = True
            raw[te] = fit_score(CFG["C3_MICNN"], tr, [te], s)[0]
            inf[te] = platt(inner[m], y[m])(raw[te])
        pp = platt(raw, y)(raw)
        row = dict(seed=s, brier_raw=float(brier_score_loss(y, raw)), brier_oof_platt=float(brier_score_loss(y, pp)),
                   brier_infold_platt=float(brier_score_loss(y, inf)), mean_pred_raw=float(raw.mean()), mean_pred_infold=float(inf.mean()))
        np.save(f"{R}/infold_C3_MICNN_s{s}.npy", inf); json.dump([row], open(f, "w"), indent=1)
    else:
        np.save(f, oof(CFG[name], s))
    print(w, name, s, round(time.time() - t0), flush=True)
print("worker done", w)
