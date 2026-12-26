"""CNN re-runs with the network actually used for the manuscript (run_experiments.py):
33x33 relative-elevation patch, 16-32-64 conv branch, 32-16 tabular branch, 40 fixed epochs,
Adam lr 1e-3 wd 1e-3, pos_weight = Nneg/Npos.  Same spatial folds as the rest of the re-analysis.
Usage: python cnn.py <section>  (time | main | calib | abl)"""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from run_all import sub_folds, platt  # noqa: E402
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

torch.set_num_threads(2)
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "intermediate")
PATCHES = os.environ.get("NH7_PATCHES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "derived", "nh7_patches_33x33.npz"))
d = load(); y = d.label.values; B = d.block_id.values
# patches are stored in the row order of the labelled table (built by make_patches.py)
P = np.load(PATCHES)["p"].astype(np.float32)
EPOCHS = 40


def build_net(n_tab, use_patch, use_tab):
    import torch.nn as nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if use_patch:
                blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
                self.a = nn.Sequential(blk(1, 16), blk(16, 32), nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
                                       nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3))
            if use_tab:
                self.b = nn.Sequential(nn.Linear(n_tab, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 16), nn.ReLU())
            dd = (64 if use_patch else 0) + (16 if use_tab else 0)
            self.h = nn.Sequential(nn.Linear(dd, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
        def forward(self, p, t):
            parts = ([self.a(p)] if use_patch else []) + ([self.b(t)] if use_tab else [])
            return self.h(torch.cat(parts, 1)).squeeze(1)
    return Net()


def fit_score(cfg, tr, targets, seed):
    feats, use_patch = cfg
    use_tab = len(feats) > 0
    sc = StandardScaler().fit(d[feats].values[tr]) if use_tab else None
    tab = lambda idx: sc.transform(d[feats].values[idx]) if use_tab else np.zeros((len(idx), 1))
    torch.manual_seed(seed); np.random.seed(seed)
    net = build_net(len(feats) if use_tab else 1, use_patch, use_tab)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    yt = y[tr]
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((yt == 0).sum() / max(1, (yt == 1).sum()), dtype=torch.float32))
    T = torch.tensor(tab(tr), dtype=torch.float32); PP = torch.tensor(P[tr]); Y = torch.tensor(yt, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        net.train(); perm = torch.randperm(len(Y), generator=g)
        for i in range(0, len(Y), 64):
            ix = perm[i:i + 64]
            if len(ix) < 2:
                continue
            opt.zero_grad(); lossf(net(PP[ix], T[ix]), Y[ix]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return [torch.sigmoid(net(torch.tensor(P[t]), torch.tensor(tab(t), dtype=torch.float32))).numpy() for t in targets]


CFG = {"C3_MICNN": (TAB13, True), "C4_CNNpatch": ([], True), "C5_FCcode": (TAB13, False)}
ABL = {"A1": [f for f in TAB13 if f != "dem_curvature"], "A2": [f for f in TAB13 if f != "dem_tpi_300m"],
       "A3": [f for f in TAB13 if f not in LITH], "A4": [f for f in TAB13 if f not in ROAD],
       "A6": [f for f in TAB13 if f not in ("dem_aspect_sin", "dem_aspect_cos")]}


def oof(cfg, seed):
    o = np.zeros(len(d))
    for tr, te in folds(d, B, 2.0):
        o[te] = fit_score(cfg, tr, [te], seed)[0]
    return o


if __name__ == "__main__":
    sec = sys.argv[1]; t0 = time.time()
    if sec == "time":
        tr, te = next(folds(d, B, 2.0)); fit_score(CFG["C3_MICNN"], tr, [te], 0); print(f"one fit {time.time() - t0:.1f}s")
    if sec == "main":
        for name, cfg in CFG.items():
            for s in range({"C3_MICNN": 10, "C4_CNNpatch": 5, "C5_FCcode": 10}[name]):
                np.save(f"{R}/oof_{name}_s{s}.npy", oof(cfg, s))
            print(name, "done", round(time.time() - t0), flush=True)
    if sec == "abl":
        for name, feats in ABL.items():
            for s in range(3):
                np.save(f"{R}/oof_{name}_s{s}.npy", oof((feats, True), s))
            print(name, "done", round(time.time() - t0), flush=True)
    if sec == "crop":
        full = P.copy()
        for k in [9, 17]:
            h = k // 2
            P = full[:, :, 16 - h:16 + h + 1, 16 - h:16 + h + 1].copy()
            for s in range(3):
                np.save(f"{R}/oof_C3crop{k}_s{s}.npy", oof(CFG["C3_MICNN"], s))
            print("crop", k, "done", round(time.time() - t0), flush=True)
    if sec == "calib":
        rows = []
        for s in range(2):
            raw = np.zeros(len(d)); inf = np.zeros(len(d))
            for tr, te in folds(d, B, 2.0):
                inner = np.zeros(len(d)); m = np.zeros(len(d), bool)
                for itr, ite in sub_folds(tr, 5):
                    inner[ite] = fit_score(CFG["C3_MICNN"], itr, [ite], s)[0]; m[ite] = True
                raw[te] = fit_score(CFG["C3_MICNN"], tr, [te], s)[0]
                inf[te] = platt(inner[m], y[m])(raw[te])
            pp = platt(raw, y)(raw)
            rows.append(dict(seed=s, brier_raw=float(brier_score_loss(y, raw)), brier_oof_platt=float(brier_score_loss(y, pp)),
                             brier_infold_platt=float(brier_score_loss(y, inf)), mean_pred_raw=float(raw.mean()),
                             mean_pred_infold=float(inf.mean())))
            np.save(f"{R}/infold_C3_MICNN_s{s}.npy", inf); print(rows[-1], flush=True)
        json.dump(rows, open(f"{R}/calib_cnn.json", "w"), indent=1)
    print("done", sec, round(time.time() - t0))
