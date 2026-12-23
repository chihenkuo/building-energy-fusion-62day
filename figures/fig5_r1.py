"""Figure 5 of the revised manuscript: the submitted figure with the label of panel (b) changed to "validation"."""
import figstyle
from figstyle import *
import json
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DS = {"bdg2017": "BDG2 2017", "cofactor2021": "COFACTOR 2021"}
MON = {"01": "Jan", "04": "Apr", "07": "Jul", "10": "Oct"}


BASE = Path(__file__).resolve().parents[3] / 'energy_initial_draft_20261010'
SRC = BASE / 'review_v26_extract'; NEW = BASE / 'submission_eb_v1/analysis/outputs'
figstyle.OUT = Path(__file__).resolve().parent

# ---------------- Figure 5: demand regimes ----------------
dev = pd.read_csv(SRC / "data/Figure_3/main_stratum_decomposition.csv")
dev = dev[(dev.comparison == "hurdle_half") & dev.stratum.isin(["zero", "positive", "all"])]
reg = pd.read_csv(NEW / "regime_sse_change.csv")
o = pd.read_csv(NEW / "origin_strata_observed_and_proxy.csv"); o["m"] = o.model.map(MODEL_NAME)
ob = o[o.scenario == "observed"]

fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 64 * MM), gridspec_kw=dict(width_ratios=[1, 1.25, 1.1]))
ax = axes[0]
devp = dev.pivot_table(index="origin", columns="stratum", values="net_mse_change")
base_all = dev[dev.stratum == "all"].set_index("origin").base_mse if (dev.stratum == "all").any() else None
# contributions to the all-row MSE change: weight strata by their row share
rows = dev.pivot_table(index="origin", columns="stratum", values="rows")
tot = rows["zero"] + rows["positive"]
base = (dev[dev.stratum == "zero"].set_index("origin").base_mse * rows["zero"] +
        dev[dev.stratum == "positive"].set_index("origin").base_mse * rows["positive"]) / tot
zc = 100 * devp["zero"] * rows["zero"] / tot / base
pc = 100 * devp["positive"] * rows["positive"] / tot / base
x = np.arange(len(zc)); wd = 0.36
ax.bar(x - wd / 2, pc, wd, color=C["blue"], label="Positive-demand hours", zorder=3)
ax.bar(x + wd / 2, zc, wd, color=C["orange"], label="Zero-demand hours", zorder=3)
ax.scatter(x, pc + zc, marker="D", color="k", s=12, zorder=4, label="Net")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [pd.Timestamp(i).strftime("%b") for i in zc.index])
ax.set_ylabel("Change in squared log error\n(% of E4 total)")
hgrid(ax, "y"); panel(ax, "a", "H4 vs E4, ASHRAE 2016 (dev.)")
pd.DataFrame(dict(positive=pc, zero=zc)).to_csv(figstyle.OUT / "Fig5_r1_data.csv")

ax = axes[1]
r = reg[(reg.dataset == "bdg2017") & (reg.cand == "H4") & (reg.ref == "E4")].reset_index(drop=True)
x = np.arange(len(r))
ax.bar(x - wd / 2, r.positive, wd, color=C["blue"], zorder=3)
ax.bar(x + wd / 2, r.zero, wd, color=C["orange"], zorder=3)
ax.scatter(x, r.net, marker="D", color="k", s=12, zorder=4)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [MON[s[5:7]] for s in r.origin])
ax.set_ylabel("Change in squared log error\n(% of E4 total)")
hgrid(ax, "y"); panel(ax, "b", "H4 vs E4, BDG2 2017 (validation)")
fig.legend(handles=[Patch(color=C["blue"]), Patch(color=C["orange"]),
          Line2D([], [], marker="D", ls="", color="k", ms=3)],
          labels=["Positive-demand hours", "Zero-demand hours", "Net change"], fontsize=6.5, ncol=3,
          loc="lower center", bbox_to_anchor=(0.35, -0.06))

ax = axes[2]
b = ob[ob.dataset == "bdg2017"].copy()
b["zero_sse_share"] = 100 * b.sse_zero / b.sse_all
share = b.groupby("m").zero_sse_share.mean().reindex(ORDER)
rowshare = (100 * b.n_zero / b.n_all).mean()
y = np.arange(len(share))
ax.barh(y, share, color=[METHOD_COLOR[m] for m in share.index], height=0.6, zorder=3)
ax.axvline(rowshare, color="k", ls="--", lw=0.8)
ax.text(rowshare + 1, -0.75, f"zero-demand share of rows = {rowshare:.1f}%", fontsize=6.2, va="center")
for yi, v in zip(y, share):
    ax.text(v + 0.8, yi, f"{v:.0f}%", va="center", fontsize=6.2)
ax.set_yticks(y, share.index); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
ax.set_ylim(len(share) - 0.5, -1.2); ax.set_xlim(0, 60); ax.set_xlabel("Share of squared log error from\nzero-demand hours (%)")
hgrid(ax); panel(ax, "c", "BDG2 2017, 4-origin mean")
fig.tight_layout(w_pad=1.2)
save(fig, "Fig5_demand_regimes_r1")

