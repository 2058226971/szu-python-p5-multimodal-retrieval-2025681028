"""Generate the architecture illustration used in the Overleaf report."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "figs" / "architecture.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(10.5, 5.8))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis("off")

BLUE = "#dbeafe"
ORANGE = "#ffedd5"
RED = "#fee2e2"
GREEN = "#dcfce7"
EDGE = "#4b5563"


def box(x, y, w, h, text, fc=BLUE, fontsize=10.5, weight="normal"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.12,rounding_size=0.12",
        linewidth=1.4, edgecolor=EDGE, facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, color="#111827")
    return patch


def arrow(x1, y1, x2, y2, color="#374151", style="-|>", conn="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
        linewidth=1.4, color=color, shrinkA=4, shrinkB=4,
        connectionstyle=conn,
    ))


box(0.4, 5.35, 3.0, 1.2,
    "Web UI  (P3)\nFastAPI + Uvicorn\ntext box / image upload", BLUE, 10.5, "bold")
box(4.2, 5.65, 2.6, 0.95,
    "Text Encoder (P4)\n77 tokens → 512-d", ORANGE, 10.5)
box(4.2, 4.15, 2.6, 0.95,
    "Image Encoder (P1)\n224×224 → 512-d", ORANGE, 10.5)
box(0.4, 3.25, 3.0, 1.5,
    "Local Gallery (P5)\n10 images + records.json\nimg / text features (NumPy)", GREEN, 10.5)
box(7.6, 4.65, 3.9, 1.25,
    "Dot-product similarity + rank (P5)\nquery vector · gallery vectors → Top-3", RED, 11, "bold")
box(7.6, 2.55, 3.9, 1.0,
    "Score chart (P2)\nMatplotlib bar chart, Top-3 in red", BLUE, 10.5)
box(7.6, 1.05, 3.9, 1.0,
    "Top-3 photos / captions\nwith scores and headlines", GREEN, 10.5)

arrow(3.4, 5.95, 4.2, 6.12)
arrow(3.4, 5.35, 4.2, 4.62)
arrow(3.4, 3.45, 7.6, 5.25, conn="angle3,angleA=0,angleB=90")
arrow(6.8, 6.12, 7.6, 5.65)
arrow(6.8, 4.62, 7.6, 4.95)
arrow(9.55, 4.65, 9.55, 3.55)
arrow(9.55, 2.55, 9.55, 2.05)

ax.text(6, 6.85, "Project 5 system architecture",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#1f2937")
ax.text(6, 0.35, "Two retrieval directions: text → image, image → text",
        ha="center", va="center", fontsize=11, color="#6b7280")

fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", OUT)
