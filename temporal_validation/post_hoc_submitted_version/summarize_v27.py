"""Summaries for the v27 manuscript from the post-scoring supplementary metrics."""
import numpy as np, pandas as pd
from pathlib import Path
O = Path(__file__).resolve().parent / "outputs"
name = {"half_hurdle_equal4": "H4", "equal4": "E4", "equal3_chronos": "E3", "direct_lgb127": "LightGBM",
        "ordinary_hurdle": "Hurdle", "half_lgb_weekly": "Tree + weekly"}
o = pd.read_csv(O / "origin_strata_observed_and_proxy.csv"); o["m"] = o.model.map(name)
# 1. equal-origin means observed/proxy
mean = o.groupby(["scenario", "dataset", "m"]).rmsle_all.mean().unstack("m")
jan = o[o.origin.str.endswith("01-01")].set_index(["scenario", "dataset", "m"]).rmsle_all.unstack("m")
print("4-origin mean\n", mean.round(4)); print("January\n", jan.round(4))
rows = []
for sc in ["observed", "proxy"]:
    for ds in ["bdg2017", "cofactor2021"]:
        for m in name.values():
            rows.append(dict(scenario=sc, dataset=ds, method=m, jan=jan.loc[(sc, ds), m], mean4=mean.loc[(sc, ds), m]))
w = pd.DataFrame(rows)
w["jan_gain_vs_lgb"] = 100 * (1 - w.jan / w.groupby(["scenario", "dataset"]).jan.transform(lambda s: s[w.loc[s.index, "method"] == "LightGBM"].iloc[0]))
w["mean4_gain_vs_lgb"] = 100 * (1 - w.mean4 / w.groupby(["scenario", "dataset"]).mean4.transform(lambda s: s[w.loc[s.index, "method"] == "LightGBM"].iloc[0]))
w.to_csv(O / "summary_observed_proxy.csv", index=False); print(w.round(3).to_string())
# proxy degradation
deg = w.pivot_table(index=["dataset", "method"], columns="scenario", values=["jan", "mean4"])
for e in ["jan", "mean4"]:
    deg[(e, "pct_increase")] = 100 * (deg[(e, "proxy")] / deg[(e, "observed")] - 1)
print(deg.round(3).to_string()); deg.to_csv(O / "proxy_degradation.csv")
# 2. zero-row share of SSE (observed)
ob = o[o.scenario == "observed"].copy()
ob["zero_row_share"] = 100 * ob.n_zero / ob.n_all; ob["zero_sse_share"] = 100 * ob.sse_zero / ob.sse_all
print(ob[ob.dataset == "bdg2017"].pivot_table(index="origin", columns="m", values="zero_sse_share").round(1))
print(ob[ob.dataset == "bdg2017"].groupby("origin").zero_row_share.first().round(2))
# H4 - E4 SSE difference by stratum, % of E4 total SSE
reg = []
for (ds, org), g in ob.groupby(["dataset", "origin"]):
    g = g.set_index("m")
    for cand, ref in [("H4", "E4"), ("H4", "LightGBM"), ("E4", "LightGBM")]:
        tot = g.loc[ref, "sse_all"]
        reg.append(dict(dataset=ds, origin=org, cand=cand, ref=ref,
                        zero=100 * (g.loc[cand, "sse_zero"] - g.loc[ref, "sse_zero"]) / tot,
                        positive=100 * (g.loc[cand, "sse_positive"] - g.loc[ref, "sse_positive"]) / tot))
reg = pd.DataFrame(reg); reg["net"] = reg.zero + reg.positive
reg.to_csv(O / "regime_sse_change.csv", index=False); print(reg.round(2).to_string())
# 3. horizon (equal-origin mean RMSLE per band)
hz = ob.groupby(["dataset", "m"])[["rmsle_h1_7", "rmsle_h8_28", "rmsle_h29_62"]].mean()
hz.to_csv(O / "horizon_bands.csv"); print(hz.round(4))
# 4. Guideline 14 statistics per stream (observed weather)
s = pd.read_csv(O / "stream_hourly_native_observed.csv"); s["m"] = s.model.map(name)
s["ybar"] = s.y / s.n
s = s[(s.n >= 24 * 7) & (s.ybar > 0)].copy()
s["cv"] = 100 * np.sqrt(s.res2 / s.n) / s.ybar
s["nmbe"] = 100 * s.res / (s.n * s.ybar)       # positive = underprediction (ASHRAE sign convention)
s["pass"] = (s.cv <= 30) & (s.nmbe.abs() <= 10)
s["cv_ok"] = s.cv <= 30; s["nmbe_ok"] = s.nmbe.abs() <= 10
g14 = s.groupby(["dataset", "origin", "m"]).agg(streams=("cv", "size"), cv_median=("cv", "median"),
        nmbe_median=("nmbe", "median"), cv_ok=("cv_ok", "mean"), nmbe_ok=("nmbe_ok", "mean"), pass_rate=("pass", "mean")).reset_index()
for c in ["cv_ok", "nmbe_ok", "pass_rate"]: g14[c] *= 100
g14.to_csv(O / "g14_by_origin.csv", index=False)
print(g14[g14.origin.str.endswith("01-01")].round(1).to_string())
g14m = g14.groupby(["dataset", "m"])[["cv_median", "nmbe_median", "cv_ok", "nmbe_ok", "pass_rate"]].mean()
g14m.to_csv(O / "g14_equal_origin_mean.csv"); print(g14m.round(1))
# by BDG meter type, January
bm = s[(s.dataset == "bdg2017") & s.origin.str.endswith("01-01")].groupby(["meter", "m"]).agg(
    streams=("cv", "size"), cv_median=("cv", "median"), nmbe_median=("nmbe", "median"), pass_rate=("pass", "mean"))
bm["pass_rate"] *= 100; bm.to_csv(O / "g14_bdg_meter_january.csv"); print(bm.round(1))
# stream win rates (log RMSLE per stream), January
s["rmsle"] = np.sqrt(s.sse_log / s.n)
piv = s[s.origin.str.endswith("01-01")].pivot_table(index=["dataset", "building_id", "meter"], columns="m", values="rmsle")
for ds in ["bdg2017", "cofactor2021"]:
    p = piv.loc[ds]
    print(ds, "share streams E4<LGB %.1f, H4<E4 %.1f, E3<E4 %.1f" % (100 * (p.E4 < p.LightGBM).mean(), 100 * (p.H4 < p.E4).mean(), 100 * (p.E3 < p.E4).mean()))
