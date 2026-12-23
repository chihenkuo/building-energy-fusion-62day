"""Shared Elsevier-style figure settings for the v27 manuscript figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "review_v26_extract"
NEW = HERE.parent / "analysis" / "outputs"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

MM = 1 / 25.4
SINGLE, ONEHALF, DOUBLE = 90 * MM, 140 * MM, 190 * MM

# Okabe-Ito colour-blind safe palette
C = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
         yellow="#F0E442", blue="#0072B2", red="#D55E00", purple="#CC79A7", grey="#7F7F7F")
METHOD_COLOR = {"H4": C["red"], "E4": C["blue"], "E3": C["green"], "LightGBM": C["orange"],
                "Hurdle": C["purple"], "Tree + weekly": C["grey"]}
METHOD_MARK = {"H4": "D", "E4": "o", "E3": "^", "LightGBM": "s", "Hurdle": "P", "Tree + weekly": "v"}
MODEL_NAME = {"half_hurdle_equal4": "H4", "equal4": "E4", "equal3_chronos": "E3",
              "direct_lgb127": "LightGBM", "ordinary_hurdle": "Hurdle", "half_lgb_weekly": "Tree + weekly"}
ORDER = ["H4", "E4", "E3", "LightGBM", "Hurdle", "Tree + weekly"]

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 600,
    "pdf.fonttype": 42, "svg.fonttype": "none", "axes.grid": False,
})


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.tif", bbox_inches="tight", pad_inches=0.02, dpi=600,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def panel(ax, letter, title=""):
    ax.set_title(f"({letter}) {title}".strip(), loc="left", fontsize=8, fontweight="bold")


def hgrid(ax, axis="x"):
    ax.grid(axis=axis, color="#DDDDDD", linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)
