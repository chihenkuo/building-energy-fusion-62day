"""Summaries for experiments A (intervals under both weather settings), B (L4 ablation) and D (bias correction)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"F:\chatgpt\基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測\research_20261009\independent_validation_design_20261010")
sys.path.insert(0, str(ROOT))
import paired_cluster_intervals_v1 as pci

O = Path(__file__).resolve().parent / "outputs"
NAME = {"half_hurdle_equal4": "H4", "equal4": "E4", "equal3_chronos": "E3", "direct_lgb127": "L",
        "ordinary_hurdle": "H", "half_lgb_weekly": "L+S", "half_lgb_equal4": "L4"}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

# ---------------- A + B: paired intervals ----------------
g = pd.read_csv(O / "grouped_errors_r1.csv")
CONTRASTS = [("equal4", "direct_lgb127"), ("equal3_chronos", "direct_lgb127"), ("half_hurdle_equal4", "direct_lgb127"),
             ("half_lgb_equal4", "direct_lgb127"), ("half_hurdle_equal4", "half_lgb_equal4")]
rows = []
for scen in ["observed", "proxy"]:
    for ds, yr in [("bdg2017", "2017"), ("cofactor2021", "2021")]:
        gg = g[(g.scenario == scen) & (g.dataset == ds)].drop(columns="scenario")
        roster = gg[pci.KEYS].drop_duplicates().sort_values(pci.KEYS).reset_index(drop=True).astype("int64")
        for scope in ([f"{yr}-01-01"], [f"{yr}-{m}-01" for m in ("01", "04", "07", "10")]):
            for cand, ctrl in CONTRASTS:
                r = pci.paired_intervals(gg, roster, dataset=ds, candidate=cand, control=ctrl, origins=scope,
                                         replicates=10000, seed=20261010, family_size=len(CONTRASTS), family_alpha=0.05)
                rows.append(dict(weather=scen, dataset=ds, endpoint="January" if len(scope) == 1 else "four-origin",
                                 contrast=f"{NAME[cand]} vs {NAME[ctrl]}", control_rmsle=r["point"]["control_rmsle"],
                                 candidate_rmsle=r["point"]["candidate_rmsle"], gain_pct=r["point"]["gain_pct"],
                                 lo=r["intervals"]["gain_pct"][0], hi=r["intervals"]["gain_pct"][1]))
iv = pd.DataFrame(rows); iv.to_csv(O / "A_B_paired_intervals.csv", index=False)
print("=== A/B paired intervals (Bonferroni over 5 per endpoint and weather) ===")
print(iv.round(4).to_string())

# ---------------- origin table incl. L4 ----------------
o = pd.read_csv(O / "origin_strata_r1.csv"); o["m"] = o.model.map(NAME)
base = o[o.correction == "none"]
print("\n=== RMSLE per origin (no correction) ===")
print(base.pivot_table(index=["scenario", "dataset", "origin"], columns="m", values="rmsle_all").round(4).to_string())
print("\n=== four-origin mean ===")
print(base.groupby(["scenario", "dataset", "m"]).rmsle_all.mean().unstack().round(4).to_string())
print("\n=== horizon bands, four-origin mean (observed) ===")
print(base[base.scenario == "observed"].groupby(["dataset", "m"])[["rmsle_h1_7", "rmsle_h8_28", "rmsle_h29_62"]].mean().round(4).to_string())

# ---------------- D: bias correction ----------------
s = pd.read_csv(O / "stream_native_r1.csv"); s["m"] = s.model.map(NAME)
later = ~s.origin.str.endswith("01-01")
s = s[later].copy()
s["ybar"] = s.y / s.n
ok = (s.n >= 168) & (s.ybar > 0)
s["cv"] = np.where(ok, 100 * np.sqrt(s.res2 / s.n) / s.ybar, np.nan)
s["nmbe"] = np.where(ok, 100 * s.res / (s.n * s.ybar), np.nan)
s["g14"] = (s.cv <= 30) & (s.nmbe.abs() <= 10)
s["group"] = np.where(s.dataset == "bdg2017", "BDG2 m" + s.meter.astype(str), "COFACTOR")
agg = s.groupby(["scenario", "group", "m", "correction", "origin"]).agg(y=("y", "sum"), yhat=("yhat", "sum")).reset_index()
agg["bias_pct"] = 100 * (agg.yhat / agg.y - 1)
bias = agg.groupby(["scenario", "group", "m", "correction"]).bias_pct.mean().unstack("correction")[["none", "stream", "meter"]]
print("\n=== D: aggregate bias % (mean of Apr/Jul/Oct origins) ===")
print(bias.round(1).to_string())
bias.to_csv(O / "D_bias_by_group.csv")
st = s[ok].groupby(["scenario", "dataset", "m", "correction", "origin"]).agg(g14=("g14", "mean"), nmbe_med=("nmbe", "median"),
                                                                              cv_med=("cv", "median")).reset_index()
st["g14"] *= 100
g14 = st.groupby(["scenario", "dataset", "m", "correction"])[["g14", "nmbe_med", "cv_med"]].mean().unstack("correction")
print("\n=== D: Guideline 14 share %, median NMBE %, median CV(RMSE) % (mean of Apr/Jul/Oct) ===")
print(g14.round(1).to_string())
g14.to_csv(O / "D_g14.csv")
rm = o[~o.origin.str.endswith("01-01")].groupby(["scenario", "dataset", "m", "correction"]).rmsle_all.mean().unstack("correction")[["none", "stream", "meter"]]
print("\n=== D: RMSLE (mean of Apr/Jul/Oct) ===")
print(rm.round(4).to_string())
rm.to_csv(O / "D_rmsle.csv")
