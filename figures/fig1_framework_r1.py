"""Figure 1 of the revised manuscript: study design (same style as the submitted figure).

Changes for the revision: three weather settings in (a), the TOWT expert and the added fixed rules in (b), and the
stages temporal validation and prospective validation in (c).  Output: Fig1_framework_r1.{pdf,png,svg,tif} in this folder.
"""
from pathlib import Path
import figstyle
from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

figstyle.OUT = Path(__file__).resolve().parent          # write next to the script, not into the submitted figure folder
W, H = 190, 122
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
FS = 8.5   # body text in points at print size


def box(x, y, w, h, text, fc, ec, fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=1.1, color="#444444"))


def label(y, text):
    ax.text(3, y, text, fontsize=9.5, fontweight="bold", va="center")


# (a) forecast task and weather information
label(118, "(a) Forecast task and weather information")
box(6, 101, 46, 11, "Past 4 weeks\nof meter data", "#D6E6F4", C["blue"])
box(54, 101, 130, 11, "Next 62 days (1,488 h): forecast without any new meter reading", "#FBE0CC", C["red"])
ax.plot([53, 53], [98.5, 114.5], color="k", lw=1.3)
ax.text(53, 97.6, "forecast origin", ha="center", va="top", fontsize=8)
ax.text(70, 94.2, "Weather of the forecast window:", ha="left", va="center", fontsize=8)
x = 113
for name, w, col in [("observed", 20, "#E6E6E6"), ("ex-ante", 20, "#D5EDE2"), ("proxy", 20, "#E6E6E6")]:
    box(x, 91.2, w, 6, name, col, "#888888", fs=8)
    x += w + 3

# (b) experts and fusion
label(84, "(b) Experts and how they are combined")
experts = [("Tree\n(LightGBM)", "#FCE8C8"), ("Weekly\nprofile", "#E6E6E6"), ("Chronos-2", "#F8D5C2"),
           ("TimesFM\n3.0", "#F8D5C2"), ("Hurdle", "#EBD9E6"), ("TOWT\n(M&V)", "#D6E6F4")]
x = 6
for name, col in experts:
    box(x, 63, 19, 14, name, col, "#888888", fs=8)
    x += 20.6
arrow(129.5, 73, 137, 76.5); arrow(129.5, 67, 137, 62.5)
box(138, 69.2, 46, 14.6, "Fixed weights\n(E3, E4, H4, L4, HA14,\nE4n, E5n, E3w, E4g, E5g)", "#D5EDE2", C["green"], fs=8, bold=True)
box(138, 55.2, 46, 12, "Learned weights\n(34 rules)", "#E8E8E8", C["grey"], fs=8)

# (c) study stages
label(47, "(c) Study design")
stages = [("Develop", "ASHRAE 2016\nCU-BEMS 2019\nCOFACTOR 2020", "#D6E6F4", C["blue"]),
          ("Temporal validation", "same portfolios, next year:\nBDG2 2017\nCOFACTOR 2021", "#FBE0CC", C["red"]),
          ("Prospective validation", "sealed protocol, new data:\nCOFACTOR 2022, Oslo schools,\nBDG2 outside GEPIII", "#D5EDE2", C["green"]),
          ("Evaluate", "RMSLE, energy totals,\nNMBE, CV(RMSE)", "#FFF4CC", C["orange"])]
widths = [34, 44, 50, 38]
x = 6
for (title, body, fc, ec), w in zip(stages, widths):
    ax.add_patch(FancyBboxPatch((x, 8), w, 32, boxstyle="round,pad=0,rounding_size=2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, 35, title, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(x + w / 2, 21, body, ha="center", va="center", fontsize=8, linespacing=1.3)
    if x + w < 180:
        arrow(x + w + 0.3, 24, x + w + 3.7, 24)
    x += w + 4
save(fig, "Fig1_framework_r1")
