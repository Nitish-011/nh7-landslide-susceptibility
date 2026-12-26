"""Figure 4 (MI-CNN architecture as implemented) and Figure 6 (prototype workflow as implemented)."""
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

OUT = os.environ.get("FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
INK, LINE = "#1f1f1f", "#52514e"
FILL = {"in": "#e8f0fb", "a": "#dbe8f8", "b": "#fde7dc", "h": "#eeeeec", "o": "#e3f3ec"}


def box(ax, x, y, w, h, text, kind, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=FILL[kind], ec=LINE, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, fontsize=7.2, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=LINE, lw=0.9, shrinkA=0, shrinkB=0))


# ---------------- Figure 4
fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=300); ax.set_xlim(-0.02, 1.01); ax.set_ylim(0, 1); ax.axis("off")
w, h = 0.175, 0.17
A = ["33×33×1 patch:\nrelative elevation\n(÷200 m, ±3)", "Conv 3×3, 16\nBN, ReLU\nmax-pool 2", "Conv 3×3, 32\nBN, ReLU\nmax-pool 2",
     "Conv 3×3, 64\nBN, ReLU", "Global avg. pool\ndropout 0.3\n→ 64"]
Bt = ["13 features:\n8 terrain, 4 lith.,\n1 road widening", "FC 32, ReLU\ndropout 0.3", "FC 16, ReLU\n→ 16"]
xa = [0.0, 0.205, 0.41, 0.615, 0.82]
for i, t in enumerate(A):
    box(ax, xa[i], 0.74, w, h, t, "in" if i == 0 else "a")
    if i:
        arrow(ax, xa[i - 1] + w, 0.825, xa[i], 0.825)
for i, t in enumerate(Bt):
    box(ax, xa[i], 0.40, w, h, t, "in" if i == 0 else "b")
    if i:
        arrow(ax, xa[i - 1] + w, 0.485, xa[i], 0.485)
ax.text(0.0, 0.95, "Branch A (patch)", fontsize=8.5, fontweight="bold", color=INK)
ax.text(0.0, 0.61, "Branch B (tabular)", fontsize=8.5, fontweight="bold", color=INK)
box(ax, 0.615, 0.40, w, h, "Concatenate\n64 + 16 = 80", "h")
arrow(ax, 0.41 + w, 0.485, 0.615, 0.485); arrow(ax, 0.82 + w / 2, 0.74, 0.615 + w / 2 + 0.03, 0.40 + h)
box(ax, 0.82, 0.40, w, h, "FC 32, ReLU\ndropout 0.3", "h"); arrow(ax, 0.615 + w, 0.485, 0.82, 0.485)
box(ax, 0.82, 0.08, w, h, "FC 1, sigmoid\n→ p̂(u)", "o"); arrow(ax, 0.82 + w / 2, 0.40, 0.82 + w / 2, 0.08 + h)
box(ax, 0.575, 0.08, 0.2, h, "Platt scaling\nfitted inside each\ntraining fold", "o"); arrow(ax, 0.82, 0.165, 0.775, 0.165)
ax.text(0.0, 0.17, "Training: weighted BCE (positive weight = N₋/N₊),\nAdam (lr 10⁻³, weight decay 10⁻³), batch 64,\n40 epochs, no early stopping.", fontsize=7.4, color=INK, va="center")
fig.savefig(f"{OUT}/figure04_mi_cnn_architecture.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 6
fig, ax = plt.subplots(figsize=(6.5, 5.4), dpi=300); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
steps = [
    ("in", "Step 1. Point susceptibility\nCalibrated p̂(u) from the susceptibility model at road points every 250 m"),
    ("a", "Step 2. Segment terrain term\n90th percentile of p̂(u) within each of the 18 segments, converted to a\npercentile rank among segments (terrain percentile, Table 1)"),
    ("b", "Step 3. Rainfall input (serving time only)\n3-day forecast R₃d from Open-Meteo; fallbacks: 5 corridor stations → saved snapshot\n→ terrain-only score if no rainfall is available"),
    ("h", "Step 4. Composite score\nscore = 0.60 × [0.35 + 0.65 × terrain percentile] + 0.40 × min(R₃d / 150 mm, 1)\nDry cap: valid R₃d ≤ 15 mm limits the level to Moderate"),
    ("h", "Step 5. Risk level\nLow < 0.25 ≤ Moderate < 0.50 ≤ High < 0.75 ≤ Very High"),
    ("o", "Step 6. Alert rule\nAlert only if the level rises above the last level sent and ≥ 3 h have passed;\nCLEAR when the level returns to Low. Delivery channels are design targets."),
]
y = 0.86
for i, (k, t) in enumerate(steps):
    box(ax, 0.06, y, 0.88, 0.12, t, k)
    if i:
        arrow(ax, 0.5, y + 0.12 + 0.045, 0.5, y + 0.12)
    y -= 0.165
ax.text(0.5, 0.0, "Prototype decision-support design; rainfall weights and thresholds are uncalibrated.", ha="center", fontsize=7.4, style="italic", color=LINE)
fig.savefig(f"{OUT}/figure06_alert_workflow.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 5: correct the patch label
print("ok")
