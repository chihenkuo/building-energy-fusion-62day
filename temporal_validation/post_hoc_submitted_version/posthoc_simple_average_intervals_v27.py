"""Post hoc (declared after independent scoring) paired cluster intervals for simple averages.

Reuses the frozen bootstrap implementation, seed and replicate count of the independent
assessment. These 12 contrasts were NOT part of the frozen 20-contrast family; they are
reported as secondary, post hoc evidence with Bonferroni allocation over six contrasts
within each scope (January / four-origin).
"""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(r"F:\chatgpt\基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測\research_20261009\independent_validation_design_20261010")
sys.path.insert(0, str(ROOT))
import paired_cluster_intervals_v1 as pci

groups = pd.read_csv(ROOT / "final_independent_scores_v1/grouped_errors.csv")
diag = pd.read_csv(ROOT / "final_independent_energy_diagnostics_v1/stream_diagnostics.csv",
                   usecols=["building_id", "meter", "site_id", "dataset"])
contrasts = [("equal4", "direct_lgb127"), ("equal3_chronos", "direct_lgb127"), ("equal3_chronos", "equal4")]
out = []
for ds, y in [("bdg2017", "2017"), ("cofactor2021", "2021")]:
    roster = diag[diag.dataset == ds][pci.KEYS].drop_duplicates().sort_values(pci.KEYS).reset_index(drop=True)
    roster = roster.astype("int64")
    g = groups[groups.dataset == ds].copy()
    for scope in (["%s-01-01" % y], ["%s-%s-01" % (y, m) for m in ("01", "04", "07", "10")]):
        for cand, ctrl in contrasts:
            r = pci.paired_intervals(g, roster, dataset=ds, candidate=cand, control=ctrl, origins=scope,
                                     replicates=10000, seed=20261010, family_size=6, family_alpha=0.05)
            out.append(dict(dataset=ds, scope=r["scope"], candidate=cand, control=ctrl,
                            control_rmsle=r["point"]["control_rmsle"], candidate_rmsle=r["point"]["candidate_rmsle"],
                            gain_pct=r["point"]["gain_pct"], lo=r["intervals"]["gain_pct"][0], hi=r["intervals"]["gain_pct"][1]))
            print(out[-1], flush=True)
od = Path(__file__).resolve().parent / "outputs"; od.mkdir(exist_ok=True)
pd.DataFrame(out).to_csv(od / "posthoc_simple_average_intervals.csv", index=False)
