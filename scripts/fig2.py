"""Figure 2: labelled points by spatial CV block (A) and landslides per block (B)."""
import os
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5, "axes.edgecolor": "#52514e",
                     "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"

d = load()
fig = plt.figure(figsize=(6.5, 4.02), dpi=300)
ax = fig.add_axes([0.10, 0.12, 0.60, 0.78])
bx = fig.add_axes([0.80, 0.12, 0.19, 0.78])

for b in range(6):
    col = BLUE if b % 2 == 0 else ORANGE
    s = d[d.block_id == b]
    bg, ls = s[s.label == 0], s[s.label == 1]
    ax.scatter(bg.longitude, bg.latitude, s=4, facecolors="none", edgecolors=col, linewidths=0.4, alpha=0.6, zorder=2)
    ax.scatter(ls.longitude, ls.latitude, s=14, c=col, edgecolors="white", linewidths=0.4, zorder=3)
    lx, ly = [(78.48, 30.19), (78.60, 30.29), (78.83, 30.16), (79.05, 30.36), (79.27, 30.21), (79.40, 30.50)][b]
    ax.text(lx, ly, f"B{b + 1}", color=INK, fontsize=8, fontweight="bold", ha="center", va="center", zorder=4)

f0 = d.loc[d.along_km.idxmin()]; f1 = d.loc[d.along_km.idxmax()]
ax.annotate("towards\nRishikesh", (f0.longitude, f0.latitude), xytext=(78.33, 30.01), fontsize=7, color=MUTED, ha="left")
ax.annotate("towards\nJoshimath", (f1.longitude, f1.latitude), xytext=(79.40, 30.555), fontsize=7, color=MUTED, ha="right")
ax.set_ylim(29.99, 30.61)
ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
ax.grid(color=GRID, linewidth=0.5, zorder=0); ax.set_axisbelow(True)
ax.set_aspect(1 / np.cos(np.radians(30.3)))
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.set_title("(A) Labelled points by CV block", loc="left", fontsize=9, color=INK)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=MUTED, markeredgecolor="white", markersize=5, label="Landslide (n = 309)"),
     Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=MUTED, markersize=3, label="Background (n = 927)")]
ax.legend(handles=h, loc="upper left", frameon=False, fontsize=7.5)

cnt = d.groupby("block_id").label.sum().values
bars = bx.bar([f"B{i + 1}" for i in range(6)], cnt, color=[BLUE if i % 2 == 0 else ORANGE for i in range(6)], width=0.7)
for i, v in enumerate(cnt):
    bx.text(i, v + 2, str(v), ha="center", va="bottom", fontsize=7.5, color=INK)
bx.set_ylabel("Landslides (of 206 points)")
bx.set_ylim(0, 130)
bx.grid(axis="y", color=GRID, linewidth=0.5); bx.set_axisbelow(True)
for sp in ["top", "right"]:
    bx.spines[sp].set_visible(False)
bx.set_title("(B) Per block", loc="left", fontsize=9, color=INK)
fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures") + "/" + "figure02_labelled_dataset.png", dpi=300)
print(cnt)
