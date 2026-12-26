"""Reliability diagram (raw vs in-fold Platt) and susceptibility map / along-corridor profile."""
import os
import sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "intermediate") + "/"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5, "axes.edgecolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e"})
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
d = load(); y = d.label.values
out = {}

# ---- reliability: 4 small multiples, raw OOF vs in-fold Platt (seed 0)
models = [("C0_LR8", "Logistic regression (8)"), ("C2_RF13", "Random Forest (13)"),
          ("GBM13", "Gradient boosting (13)"), ("C3_MICNN", "MI-CNN (C3)")]
fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.1), dpi=300, sharey=True)
bins = np.linspace(0, 1, 11)
for ax, (key, name) in zip(axs, models):
    raw = np.load(f"{R}oof_{key}_s0.npy"); cal = np.load(f"{R}infold_{key}_s0.npy")
    for p, col, lab, mk in [(raw, MUTED, "Uncalibrated", "s"), (cal, BLUE, "In-fold Platt", "o")]:
        idx = np.digitize(p, bins[1:-1])
        xs, ys = [], []
        for b in range(10):
            m = idx == b
            if m.sum() >= 10:
                xs.append(p[m].mean()); ys.append(y[m].mean())
        ax.plot(xs, ys, marker=mk, ms=3.5, lw=1.4, color=col, label=lab)
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#9a9994")
    ax.set_title(name, fontsize=7.8, color=INK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1])
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("Predicted probability", fontsize=7.5)
axs[0].set_ylabel("Observed landslide fraction", fontsize=7.5)
axs[0].legend(frameon=False, fontsize=6.8, loc="upper left")
fig.tight_layout(w_pad=0.6)
fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures") + "/" + "figure09_reliability.png", dpi=300)

# ---- susceptibility map + along-corridor profile (RF-13, in-fold Platt, mean of 3 seeds)
p = np.mean([np.load(f"{R}infold_C2_RF13_s{s}.npy") for s in range(3)], axis=0)
d["p"] = p
fig = plt.figure(figsize=(6.5, 5.0), dpi=300)
ax = fig.add_axes([0.10, 0.50, 0.78, 0.46]); cax = fig.add_axes([0.90, 0.54, 0.015, 0.36])
bx = fig.add_axes([0.10, 0.08, 0.86, 0.27])
order = np.argsort(d.p.values)
sc = ax.scatter(d.longitude.values[order], d.latitude.values[order], c=d.p.values[order], cmap="Blues",
                vmin=0, vmax=0.7, s=7, edgecolors="none", zorder=2)
ls = d[d.label == 1]
ax.scatter(ls.longitude, ls.latitude, s=16, facecolors="none", edgecolors=ORANGE, linewidths=0.6, zorder=3,
           label="Recorded landslide")
ax.set_aspect(1 / np.cos(np.radians(30.3)))
ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=7.5)
ax.set_title("(A) Out-of-fold susceptibility, Random Forest (13 features), in-fold Platt scaling", loc="left", fontsize=8.5)
cb = fig.colorbar(sc, cax=cax); cb.set_label("Predicted probability", fontsize=7.5); cb.outline.set_visible(False)

# 5-km windows along the corridor
w = 5.0
edges = np.arange(d.along_km.min(), d.along_km.max() + w, w)
win = pd.cut(d.along_km, edges, include_lowest=True)
g = d.groupby(win, observed=True).agg(pred=("p", "mean"), obs=("label", "mean"), n=("label", "size"),
                                      mid=("along_km", "mean"))
g = g[g.n >= 10]
rho, pv = spearmanr(g.pred, g.obs)
out["window_spearman"] = dict(n_windows=int(len(g)), rho=float(rho), p=float(pv))
bx.plot(g.mid, g.obs, color=ORANGE, lw=1.6, marker="o", ms=2.5, label="Observed landslide fraction")
bx.plot(g.mid, g.pred, color=BLUE, lw=1.6, marker="s", ms=2.5, label="Mean predicted probability (out-of-fold)")
bx.set_xlabel("Distance along corridor reference line (km)"); bx.set_ylabel("Fraction / probability")
bx.set_ylim(0, 1.0)
bx.grid(color=GRID, lw=0.5); bx.set_axisbelow(True)
for sp in ["top", "right"]:
    bx.spines[sp].set_visible(False)
bx.legend(frameon=False, fontsize=7.2, loc="upper right", ncol=2)
bx.set_title(f"(B) 5-km windows (n = {len(g)}): Spearman ρ = {rho:.2f}", loc="left", fontsize=8.5)
fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures") + "/" + "figure10_susceptibility_map.png", dpi=300)
json.dump(out, open(R + "figs.json", "w"), indent=1)
print(out)
