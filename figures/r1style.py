"""Print-scale settings of the figures that are new or redrawn in the revision (text width 160 mm, text at least 8 pt)."""
from pathlib import Path
import figstyle
from figstyle import *

figstyle.OUT = Path(__file__).resolve().parent
WIDTH = 160 * MM
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8})
COLOR = {"L": C["orange"], "½L+½S": C["grey"], "E3": C["green"], "E4": C["blue"], "H4": C["red"], "L4": C["black"], "HA14": C["purple"]}
MARK = {"L": "s", "½L+½S": "v", "E3": "^", "E4": "o", "H4": "D", "L4": "X", "HA14": "P"}


def title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=8.5, fontweight="bold")
