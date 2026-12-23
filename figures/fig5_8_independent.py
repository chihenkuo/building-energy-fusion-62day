"""Figures 5-8: demand regimes, independent assessment, horizon/weather, energy endpoints."""
from figstyle import *
import json
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DS = {"bdg2017": "BDG2 2017", "cofactor2021": "COFACTOR 2021"}
MON = {"01": "Jan", "04": "Apr", "07": "Jul", "10": "Oct"}

# ---------------- Figure 5: demand regimes ----------------
dev = pd.read_csv(SRC / "data/Figure_3/main_stratum_decomposition.csv")
dev = dev[(dev.comparison == "hurdle_half") & dev.stratum.isin(["zero", "positive", "all"])]
reg = pd.read_csv(NEW / "regime_sse_change.csv")
o = pd.read_csv(NEW / "origin_strata_observed_and_proxy.csv"); o["m"] = o.model.map(MODEL_NAME)
ob = o[o.scenario == "observed"]

fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 62 * MM), gridspec_kw=dict(width_ratios=[1, 1.25, 1.1]))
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
pd.DataFrame(dict(positive=pc, zero=zc)).to_csv(OUT / "Fig5a_data.csv")

ax = axes[1]
r = reg[(reg.dataset == "bdg2017") & (reg.cand == "H4") & (reg.ref == "E4")].reset_index(drop=True)
x = np.arange(len(r))
ax.bar(x - wd / 2, r.positive, wd, color=C["blue"], zorder=3)
ax.bar(x + wd / 2, r.zero, wd, color=C["orange"], zorder=3)
ax.scatter(x, r.net, marker="D", color="k", s=12, zorder=4)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [MON[s[5:7]] for s in r.origin])
ax.set_ylabel("Change in squared log error\n(% of E4 total)")
hgrid(ax, "y"); panel(ax, "b", "H4 vs E4, BDG2 2017 (indep.)")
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
save(fig, "Fig5_demand_regimes")

# ---------------- Figure 6: independent assessment ----------------
summ = json.load(open(Path(r"F:\chatgpt\基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測\research_20261009\independent_validation_design_20261010\final_independent_scores_v1\summary.json"), encoding="utf-8"))
ph = pd.read_csv(NEW / "posthoc_simple_average_intervals.csv")
fig = plt.figure(figsize=(DOUBLE, 120 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.55, wspace=0.42)
for k, ds in enumerate(DS):
    ax = fig.add_subplot(gs[0, k])
    d = ob[ob.dataset == ds]
    for m in ORDER:
        dd = d[d.m == m].sort_values("origin")
        ax.plot(range(4), dd.rmsle_all, marker=METHOD_MARK[m], color=METHOD_COLOR[m], ms=3.5,
                lw=1.4 if m == "H4" else 0.9, label=m)
    ax.set_xticks(range(4), ["Jan\n(primary)", "Apr", "Jul", "Oct"])
    ax.set_ylabel("RMSLE (observed weather)")
    hgrid(ax, "y"); panel(ax, "ab"[k], DS[ds])
    if k == 1:
        ax.legend(ncol=3, fontsize=6.2, loc="upper center", bbox_to_anchor=(-0.2, -0.22))
# contrast forest
con = []
for c in summ["statistical_analysis"]["contrasts"]:
    con.append(dict(dataset=c["dataset"], scope=c["scope"], label=f"H4 vs {MODEL_NAME[c['control']]}",
                    gain=c["point"]["gain_pct"], lo=c["intervals"]["gain_pct"][0], hi=c["intervals"]["gain_pct"][1], kind="frozen"))
for _, c in ph.iterrows():
    con.append(dict(dataset=c.dataset, scope=c.scope, label=f"{MODEL_NAME[c.candidate]} vs {MODEL_NAME[c.control]}",
                    gain=c.gain_pct, lo=c.lo, hi=c.hi, kind="post hoc"))
con = pd.DataFrame(con); con.to_csv(OUT / "Fig6cd_data.csv", index=False)
labels = ["H4 vs LightGBM", "H4 vs Hurdle", "H4 vs Tree + weekly", "H4 vs E4", "H4 vs E3",
          "E4 vs LightGBM", "E3 vs LightGBM", "E3 vs E4"]
for k, ds in enumerate(DS):
    ax = fig.add_subplot(gs[1, k])
    for j, (scope, off, mk) in enumerate([("year_entry_primary", -0.17, "o"), ("four_origin_prequential_secondary", 0.17, "s")]):
        d = con[(con.dataset == ds) & (con.scope == scope)].set_index("label").loc[labels]
        yy = np.arange(len(labels)) + off
        col = [C["blue"] if kd == "frozen" else C["purple"] for kd in d.kind]
        ax.hlines(yy, d.lo, d.hi, color=col, lw=1.0)
        ax.scatter(d.gain, yy, marker=mk, color=col, s=12, zorder=3,
                   facecolor=col if j == 0 else "white")
    ax.axvline(0, color="k", lw=0.6)
    ax.axhline(4.5, color="#BBBBBB", lw=0.5, ls=":")
    ax.set_yticks(range(len(labels)), labels if k == 0 else [])
    ax.tick_params(axis="y", length=0); ax.invert_yaxis()
    ax.set_xlabel("RMSLE gain of first method (%)")
    ax.set_xlim(-30, 37)
    hgrid(ax); panel(ax, "cd"[k], DS[ds] + " contrasts")
fig.legend(handles=[Line2D([], [], marker="o", ls="-", color="k", ms=3), Line2D([], [], marker="s", ls="-", color="k", mfc="white", ms=3),
                    Line2D([], [], color=C["blue"], lw=1.2), Line2D([], [], color=C["purple"], lw=1.2)],
           labels=["January (primary)", "Four-origin mean", "Frozen family", "Post hoc"],
           ncol=4, loc="lower center", bbox_to_anchor=(0.55, -0.01), fontsize=6.5)
save(fig, "Fig6_independent")

# ---------------- Figure 7: horizon and weather information ----------------
hz = pd.read_csv(NEW / "horizon_bands.csv"); hz["m"] = hz["m"]
sp = pd.read_csv(NEW / "summary_observed_proxy.csv")
fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 58 * MM), gridspec_kw=dict(width_ratios=[1, 1, 1.15, 1.15]))
bands = ["rmsle_h1_7", "rmsle_h8_28", "rmsle_h29_62"]
for k, ds in enumerate(DS):
    ax = axes[k]
    for m in ORDER:
        r = hz[(hz.dataset == ds) & (hz.m == m)][bands].iloc[0]
        ax.plot(range(3), r.values, marker=METHOD_MARK[m], color=METHOD_COLOR[m], ms=3.2,
                lw=1.4 if m == "H4" else 0.9, label=m)
    ax.set_xticks(range(3), ["1-7", "8-28", "29-62"]); ax.set_xlabel("Forecast day")
    ax.set_ylabel("RMSLE (4-origin mean)") if k == 0 else None
    hgrid(ax, "y"); panel(ax, "ab"[k], DS[ds])

for k, ds in enumerate(DS):
    ax = axes[2 + k]
    d = sp[sp.dataset == ds].pivot_table(index="method", columns="scenario", values="mean4").reindex(ORDER)
    y = np.arange(len(d))
    ax.hlines(y, d.observed, d.proxy, color="#999999", lw=1.0)
    ax.scatter(d.observed, y, color=[METHOD_COLOR[m] for m in d.index], s=14, zorder=3)
    ax.scatter(d.proxy, y, facecolor="white", edgecolor=[METHOD_COLOR[m] for m in d.index], s=14, zorder=3, lw=0.9)
    ax.set_yticks(y, d.index if k == 0 else []); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("RMSLE (4-origin mean)")
    hgrid(ax); panel(ax, "cd"[k], DS[ds])
fig.tight_layout(w_pad=0.9)
hd = [Line2D([], [], marker=METHOD_MARK[m], color=METHOD_COLOR[m], ms=3.2) for m in ORDER]
hd += [Line2D([], [], marker="o", ls="", color="k", ms=3.5), Line2D([], [], marker="o", ls="", mfc="white", mec="k", ms=3.5)]
fig.legend(hd, ORDER + ["Observed weather", "Climatology proxy"], ncol=8, fontsize=6.2,
           loc="upper center", bbox_to_anchor=(0.5, 0.0))
save(fig, "Fig7_horizon_weather")

# ---------------- Figure 8: energy endpoints ----------------
g = pd.read_csv(NEW / "g14_equal_origin_mean.csv")
gm = pd.read_csv(NEW / "g14_bdg_meter_january.csv")
tr = pd.read_csv(SRC / "data/Figure_7/plotted_data.csv")
fig = plt.figure(figsize=(DOUBLE, 64 * MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.1, 0.95], wspace=0.75)
ax = fig.add_subplot(gs[0])
y = np.arange(len(ORDER)); h = 0.38
for j, (ds, off) in enumerate([("bdg2017", -h / 2), ("cofactor2021", h / 2)]):
    d = g[g.dataset == ds].set_index("m").reindex(ORDER)
    ax.barh(y + off, d.pass_rate, h, color=[METHOD_COLOR[m] for m in ORDER], alpha=1 if j == 0 else 0.45,
            edgecolor="k" if j == 1 else "none", lw=0.4, zorder=3)
    for yi, v in zip(y + off, d.pass_rate):
        ax.text(v + 0.6, yi, f"{v:.0f}", va="center", fontsize=5.8)
ax.set_yticks(y, ORDER); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Streams meeting CV(RMSE) \u2264 30% and\n|NMBE| \u2264 10% (%, 4-origin mean)")
ax.set_xlim(0, 45)
ax.legend(handles=[Patch(color="#555555"), Patch(facecolor="#CCCCCC", edgecolor="k", lw=0.4)],
          labels=["BDG2 2017", "COFACTOR 2021"], fontsize=6.2, loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=2)
hgrid(ax); panel(ax, "a", "Guideline 14 yardstick")
ax = fig.add_subplot(gs[1])
meters = {0: "Electricity", 1: "Chilled\nwater", 2: "Steam", 3: "Hot\nwater"}
sel = ["H4", "E4", "E3", "LightGBM", "Hurdle"]
x = np.arange(4); wd = 0.16
for j, m in enumerate(sel):
    d = gm[gm.m == m].set_index("meter").reindex(range(4))
    ax.bar(x + (j - 2) * wd, d.cv_median, wd, color=METHOD_COLOR[m], label=m, zorder=3)
ax.axhline(30, color="k", ls="--", lw=0.7); ax.text(-0.45, 31.5, "30%", fontsize=6, ha="left")
ax.set_xticks(x, [meters[i] for i in range(4)], fontsize=6.5)
ax.set_ylabel("Median hourly CV(RMSE) (%)")
ax.legend(fontsize=5.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
hgrid(ax, "y"); panel(ax, "b", "BDG2 Jan. 2017 by meter type")
ax = fig.add_subplot(gs[2])
rule = {"generic3": "gen.-3", "conditional3": "cond.-3", "conditional4": "cond.-4"}
t = tr[tr.scenario == "observed_weather"].copy()
t["rule_lab"] = t.source.map({"main": "ASHRAE", "external": "CU-BEMS"}) + " " + t.rule.map(rule)
mets = [("rmsle", "RMSLE", C["blue"]), ("daily_energy_absolute_error_kwh", "Daily energy MAE", C["green"]),
        ("daily_max_hourly_average_power_absolute_error_kw", "Daily peak MAE", C["red"])]
labs = t.rule_lab.unique()
yy = np.arange(len(labs)); hh = 0.26
for j, (mt, ml, col) in enumerate(mets):
    d = t[t.metric == mt].set_index("rule_lab").reindex(labs)
    ax.barh(yy + (j - 1) * hh, d.gain_percent, hh, color=col, label=ml, zorder=3)
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(yy, labs, fontsize=6.3); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Gain vs. local LightGBM (%)")
ax.legend(fontsize=5.9, loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=1)
hgrid(ax); panel(ax, "c", "COFACTOR 2020 rule transfer")
save(fig, "Fig8_energy_endpoints")
print("ok")
