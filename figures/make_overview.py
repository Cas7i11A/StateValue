"""Overview figure of StateValue for the Approach section (overview.pdf)."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
INK, BODY, TEAL, ORANGE, GREY, PAPER = "#14213D", "#3F4A5C", "#00897B", "#B5581A", "#6B7280", "#FFFFFF"
BAND = "#E8F3F1"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                     "mathtext.fontset": "dejavusans", "svg.fonttype": "path"})

fig = plt.figure(figsize=(7.3, 4.5))
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, 100)
ax.set_ylim(0, 61.6)  # same scale on both axes: 100 units = 7.3 in
ax.axis("off")


def box(x0, y0, x1, y1, text, edge, face=PAPER, size=13.5, style="-", weight="normal"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.8, edgecolor=edge, facecolor=face, linestyle=style, zorder=2))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=size,
            fontweight=weight, color=INK, linespacing=1.35, zorder=3)


def arrow(p, q, colour=BODY, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=18, linewidth=1.8, color=colour,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=1,
                                 shrinkA=0, shrinkB=0))


def x_on(p, q, y):
    """x of the segment p-q at height y."""
    return p[0] + (q[0] - p[0]) * (p[1] - y) / (p[1] - q[1])


# Offline inputs.
TOP = 47  # bottom of the offline boxes; the gap down to the band holds the arrow labels
ax.text(1, TOP + 12.6, "Offline, once", fontsize=12, color=GREY, va="center")
box(1, TOP, 40, TOP + 10.5, "Return model,\nfitted on one calibration day", GREY)
box(60, TOP, 99, TOP + 10.5, "Recovery-cost profile:\nreuse / restore / recompute", GREY)

# Online, inside the vLLM engine.
ax.add_patch(FancyBboxPatch((0.3, 15.5), 99.4, 24, boxstyle="round,pad=0,rounding_size=1.5",
                            linewidth=0, facecolor=BAND, zorder=0))
ax.text(1.5, 37.4, "Online, inside vLLM", fontsize=12, color=TEAL, va="center")
box(1.5, 17.5, 32, 34.5, "Response completes:\nrecord tool type,\nprevious gap,\nidle since, CPU copy", TEAL)
box(35, 17.5, 65, 34.5, "Allocation must evict:\nscore idle prefixes\n" + r"$S=\mathrm{E}[e^{-R/\tau}]\,\Delta C\,/\,M$",
    TEAL, weight="normal")
box(68, 17.5, 98.5, 34.5, "Re-sort free queue,\nlowest $S$ first;\nvLLM evicts\nfrom the head", TEAL)
arrow((32, 26), (35, 26))
arrow((65, 26), (68, 26))
left, right = ((20.5, TOP), (44, 34.5)), ((79.5, TOP), (56, 34.5))
arrow(*left)
arrow(*right)
# Labels sit midway between the offline boxes and the band, on the outer side of
# each arrow, clear of it at the label's top edge (half a label height above y).
y = (TOP + 39.5) / 2
ax.text(x_on(*left, y + 1.1) - 2.5, y, "return estimate", fontsize=11.5, color=GREY,
        ha="right", va="center", style="italic")
ax.text(x_on(*right, y + 1.1) + 2.5, y, r"cost gap $\Delta C$", fontsize=11.5, color=GREY,
        ha="left", va="center", style="italic")

# Offline replay.
box(8, 1.5, 92, 11.5, "Offline block-level replay: same allocator rules and scores;\n"
    "screens policies, predicts misses, matches every live allocation", ORANGE, size=13, style="--")
arrow((50, 11.5), (50, 17.5), colour=ORANGE, style="<|-|>", ls="--")

fig.savefig(OUT / "overview.pdf", facecolor=PAPER)
if len(sys.argv) > 1:  # optional PNG preview, e.g. for checking the layout
    fig.savefig(sys.argv[1], facecolor=PAPER, dpi=150)
