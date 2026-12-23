"""Figure 1: study design, redrawn as three simple bands with large text."""
from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 190, 110
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
FS = 8.5   # body text in points at print size


def box(x, y, w, h, text, fc, ec, fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10,
                                 lw=1.1, color="#444444"))


def label(y, text):
    ax.text(3, y, text, fontsize=9.5, fontweight="bold", va="center")


# (a) forecast task
label(106, "(a) Forecast task")
box(6, 89, 46, 11, "Past 4 weeks\nof meter data", "#D6E6F4", C["blue"])
box(54, 89, 130, 11, "Next 62 days (1,488 h): forecast without any new meter reading",
    "#FBE0CC", C["red"])
ax.plot([53, 53], [86.5, 102.5], color="k", lw=1.3)
ax.text(53, 85.5, "forecast origin", ha="center", va="top", fontsize=7.5)

# (b) experts and fusion
label(77, "(b) Experts and how they are combined")
experts = [("Tree\n(LightGBM)", "#FCE8C8"), ("Weekly\nprofile", "#E6E6E6"), ("Chronos-2", "#F8D5C2"),
           ("TimesFM 3.0", "#F8D5C2"), ("Hurdle\n(zero demand)", "#EBD9E6")]
x = 6
for name, col in experts:
    box(x, 56, 22, 14, name, col, "#888888", fs=8)
    x += 24
arrow(126, 66, 136, 69); arrow(126, 60, 136, 55.5)
box(137, 63, 47, 11, "Equal weights\n(E3, E4, H4)", "#D5EDE2", C["green"], bold=True)
box(137, 50, 47, 11, "Learned weights\n(34 rules)", "#E8E8E8", C["grey"])

# (c) study stages
label(39, "(c) Study design")
stages = [("Develop", "ASHRAE 2016\nCU-BEMS 2019\nCOFACTOR 2020", "#D6E6F4", C["blue"]),
          ("Freeze", "6 methods,\nfixed weights", "#F2F2F2", C["grey"]),
          ("Independent test", "BDG2 2017\nCOFACTOR 2021", "#FBE0CC", C["red"]),
          ("Evaluate", "RMSLE, daily energy,\npeak, ASHRAE G14", "#FFF4CC", C["orange"])]
widths = [42, 32, 42, 46]
x = 6
for (title, body, fc, ec), w in zip(stages, widths):
    ax.add_patch(FancyBboxPatch((x, 8), w, 24, boxstyle="round,pad=0,rounding_size=2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, 27.5, title, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(x + w / 2, 17, body, ha="center", va="center", fontsize=8.3, linespacing=1.3)
    if x + w < 180:
        arrow(x + w + 0.5, 20, x + w + 4.5, 20)
    x += w + 5
save(fig, "Fig1_framework")
