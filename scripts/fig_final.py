"""Figure 8 (pooled OOF ROC, all main configurations) and Figure 11 (CNN ablation deltas)."""
import os, sys, glob, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "intermediate")
OUT = os.environ.get("FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"))
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5, "axes.edgecolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e"})
GRID, INK = "#e4e3df", "#0b0b0b"
d = load(); y = d.label.values; B = d.block_id.values
runs = lambda k: [np.load(f) for f in sorted(glob.glob(f"{R}/oof_{k}_s*.npy"))]
bm = lambda p: np.mean([roc_auc_score(y[B == b], p[B == b]) for b in range(6)])

# ---- Figure 8
cfg = [("C0_LR8", "C0 LR-8", "#2a78d6", "-"), ("C1_RF8", "C1 RF-8", "#eb6834", "-"), ("C2_RF13", "C2 RF-13", "#1baf7a", "-"),
       ("GBM13", "C8 GBM-13", "#6250d6", "-"), ("C3_MICNN", "C3 MI-CNN", "#0b0b0b", "-"), ("C4_CNNpatch", "C4 CNN patch only", "#0b0b0b", ":"),
       ("C5_FCcode", "C5 tabular network", "#0b0b0b", "--")]
fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=300)
for k, name, col, ls in cfg:
    r = runs(k); fpr, tpr, _ = roc_curve(y, r[0])
    ax.plot(fpr, tpr, color=col, ls=ls, lw=1.6, label=f"{name} ({np.mean([roc_auc_score(y, p) for p in r]):.3f})")
ax.plot([0, 1], [0, 1], color="#9a9994", lw=0.8, ls="--")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=7.2, loc="lower right", title="Pooled OOF AUC", title_fontsize=7.2)
fig.tight_layout(); fig.savefig(f"{OUT}/figure08_roc_curves.png", dpi=300); plt.close(fig)

# ---- Figure 11
c3 = [bm(p) for p in runs("C3_MICNN")]; m3 = np.mean(c3); sd3 = np.std(c3, ddof=1)
items = [("A1", "No curvature"), ("A2", "No TPI"), ("A3", "No lithology"), ("A4", "No road\nwidening"),
         ("A5", "No DEM patch\n(= C5)"), ("A6", "No aspect")]
fig, ax = plt.subplots(figsize=(6.2, 2.9), dpi=300)
ax.axhspan(-2 * sd3, 2 * sd3, color="#dbe8f8", zorder=0, label="C3 ± 2 SD (10 seeds)")
ax.axhline(0, color="#52514e", lw=0.8)
out = {}
for i, (k, lab) in enumerate(items):
    key = "C5_FCcode" if k == "A5" else k
    v = np.array([bm(p) for p in runs(key)]) - m3
    out[k] = v.tolist()
    ax.bar(i, v.mean(), width=0.55, color="#2a78d6", zorder=2)
    ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=9, color="#0b0b0b", zorder=3)
ax.set_xticks(range(len(items))); ax.set_xticklabels([f"{k}\n{l}" for k, l in items], fontsize=7.4)
ax.set_ylabel("Δ block-mean AUC vs C3")
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=7.2, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/figure11_cnn_ablation.png", dpi=300); plt.close(fig)
json.dump({"c3_bm_seeds": c3, "abl_deltas": out}, open(f"{R}/fig_final.json", "w"), indent=1)
print("ok", round(m3, 3), round(sd3, 3))
