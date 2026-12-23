"""Experiment I summary: pretraining-exposure strata (rules fixed in I_contamination/CHANGES.md before scoring)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"F:\chatgpt\基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測\research_20261009\independent_validation_design_20261010")
sys.path.insert(0, str(ROOT))
import paired_cluster_intervals_v1 as pci

O = Path(__file__).resolve().parent / "outputs"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
DOC = {0, 2, 3, 4, 9, 13, 15}
MODELS = ["L", "S", "C", "T", "S+C+T", "L+S", "E3", "E4", "L4", "H4"]
CONTRASTS = [("C", "S"), ("T", "S"), ("E4", "E3"), ("E3", "L+S"), ("E3", "L"), ("E4", "L")]
DID = [("T", "S"), ("C", "S"), ("E4", "E3")]

raw = pd.read_csv(O / "stream_band_sse_all_experts.csv")
g = raw.groupby(["scenario", "dataset", "origin", "model"] + pci.KEYS, as_index=False)[["n", "sse"]].sum()
g["stratum"] = np.where(g.dataset == "cofactor2021", "cofactor",
                np.where(g.meter != 0, "thermal", np.where(g.site_id.isin(DOC), "documented_elec", "other_elec")))
print("streams per stratum (January, observed, model L):")
print(g[(g.scenario == "observed") & g.origin.str.endswith("01-01") & (g.model == "L")].groupby(["dataset", "stratum"]).agg(
    streams=("n", "size"), sites=("site_id", "nunique"), rows=("n", "sum")).to_string())


def scopes(ds):
    yr = "2017" if ds == "bdg2017" else "2021"
    return {"January": [f"{yr}-01-01"], "four-origin": [f"{yr}-{m}-01" for m in ("01", "04", "07", "10")]}


def rmsle(frame, origins):
    """Equal-origin mean of pooled RMSLE."""
    s = frame[frame.origin.isin(origins)].groupby("origin")[["n", "sse"]].sum()
    return float(np.sqrt(s.sse / s.n).mean())


rows, ivrows = [], []
for scen in ["observed", "proxy"]:
    for ds in ["bdg2017", "cofactor2021"]:
        gs = g[(g.scenario == scen) & (g.dataset == ds)]
        for stratum in (["documented_elec", "other_elec", "thermal", "all"] if ds == "bdg2017" else ["cofactor"]):
            gg = gs if stratum == "all" else gs[gs.stratum == stratum]
            roster = gg[pci.KEYS].drop_duplicates().sort_values(pci.KEYS).reset_index(drop=True).astype("int64")
            for scope, origins in scopes(ds).items():
                r = {m: rmsle(gg[gg.model == m], origins) for m in MODELS}
                rows.append(dict(weather=scen, dataset=ds, stratum=stratum, endpoint=scope, **r))
                for cand, ctrl in CONTRASTS:
                    iv = pci.paired_intervals(gg.drop(columns=["scenario", "stratum"]), roster, dataset=ds, candidate=cand,
                                              control=ctrl, origins=origins, replicates=10000, seed=20261010,
                                              family_size=len(CONTRASTS), family_alpha=0.05)
                    ivrows.append(dict(weather=scen, dataset=ds, stratum=stratum, endpoint=scope, contrast=f"{cand} vs {ctrl}",
                                       gain_pct=iv["point"]["gain_pct"], lo=iv["intervals"]["gain_pct"][0],
                                       hi=iv["intervals"]["gain_pct"][1], clusters=len(iv["cluster_ids"])))
tab = pd.DataFrame(rows); tab.to_csv(O / "I_rmsle_by_stratum.csv", index=False)
iv = pd.DataFrame(ivrows); iv.to_csv(O / "I_contrasts_by_stratum.csv", index=False)
print("\n=== RMSLE by stratum ===")
print(tab.round(4).to_string())
print("\n=== Paired contrasts by stratum (gain %, Bonferroni over 6 per stratum and endpoint) ===")
print(iv.pivot_table(index=["weather", "dataset", "stratum", "endpoint"], columns="contrast",
                     values=["gain_pct", "lo", "hi"]).swaplevel(axis=1).sort_index(axis=1).round(1).to_string())


# ---- difference-in-differences: documented electricity minus other electricity (sites resampled within stratum) ----
def site_sums(frame, origins, cand, ctrl):
    out = {}
    for stratum in ["documented_elec", "other_elec"]:
        f = frame[(frame.stratum == stratum) & frame.origin.isin(origins)]
        sites = sorted(f.site_id.unique())
        arr = np.zeros((len(origins), len(sites), 3))
        for i, o in enumerate(origins):
            a = f[(f.origin == o) & (f.model == ctrl)].groupby("site_id")[["n", "sse"]].sum().reindex(sites, fill_value=0)
            b = f[(f.origin == o) & (f.model == cand)].groupby("site_id")[["n", "sse"]].sum().reindex(sites, fill_value=0)
            assert np.array_equal(a.n.to_numpy(), b.n.to_numpy())
            arr[i] = np.column_stack([a.n, a.sse, b.sse])
        out[stratum] = arr
    return out


def gain(sums):
    ref = np.sqrt(sums[:, 1] / sums[:, 0]).mean(); cand = np.sqrt(sums[:, 2] / sums[:, 0]).mean()
    return 100 * (1 - cand / ref)


drows = []
for scen in ["observed", "proxy"]:
    gs = g[(g.scenario == scen) & (g.dataset == "bdg2017")]
    for scope, origins in scopes("bdg2017").items():
        for cand, ctrl in DID:
            S = site_sums(gs, origins, cand, ctrl)
            point = gain(S["documented_elec"].sum(axis=1)) - gain(S["other_elec"].sum(axis=1))
            rng = np.random.default_rng(20261010); draws = []
            for _ in range(10000):
                d = []
                for k in ["documented_elec", "other_elec"]:
                    m = S[k].shape[1]; idx = rng.integers(0, m, m)
                    d.append(gain(S[k][:, idx].sum(axis=1)))
                draws.append(d[0] - d[1])
            tail = 0.05 / (2 * len(DID))
            lo, hi = np.quantile(draws, [tail, 1 - tail])
            drows.append(dict(weather=scen, endpoint=scope, contrast=f"{cand} vs {ctrl}",
                              gain_documented=gain(S["documented_elec"].sum(axis=1)),
                              gain_other=gain(S["other_elec"].sum(axis=1)), did_pp=point, lo=lo, hi=hi))
did = pd.DataFrame(drows); did.to_csv(O / "I_did_documented_vs_other.csv", index=False)
print("\n=== Difference-in-differences, documented minus other electricity (percentage points; Bonferroni over 3) ===")
print(did.round(2).to_string())

# ---- per-site view (observed, four-origin) for the supplementary table ----
ps = []
gs = g[(g.scenario == "observed") & (g.dataset == "bdg2017") & (g.meter == 0)]
for site, f in gs.groupby("site_id"):
    r = {m: rmsle(f[f.model == m], scopes("bdg2017")["four-origin"]) for m in ["L", "S", "C", "T", "E3", "E4"]}
    ps.append(dict(site_id=site, documented=site in DOC, streams=f[["building_id", "meter"]].drop_duplicates().shape[0], **r,
                   T_vs_S=100 * (1 - r["T"] / r["S"]), C_vs_S=100 * (1 - r["C"] / r["S"]), E4_vs_E3=100 * (1 - r["E4"] / r["E3"])))
ps = pd.DataFrame(ps); ps.to_csv(O / "I_per_site_electricity.csv", index=False)
print("\n=== Electricity by site (observed, four-origin) ===")
print(ps.round(3).to_string())
