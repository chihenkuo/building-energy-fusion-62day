"""Experiment I: reconstruct S, C, T from the sealed fusions and score all experts per stream and horizon band."""
import io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(r"F:\chatgpt\基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測\research_20261009\independent_validation_design_20261010")
sys.path.insert(0, str(ROOT))
import prediction_barrier_v2 as barrier
import score_kernel_v2 as kernel
import final_score_runner_v2 as runner
OUT = Path(__file__).resolve().parent / "outputs"
release_path = ROOT / "final_evaluation_release_v1.json"
release = json.loads(release_path.read_bytes()); specs = runner.bound_sources(release)
inv = {}
for scen, name in [("observed", "primary_inventory.json"), ("proxy", "proxy_inventory.json")]:
    for x in json.loads((ROOT / "final_evaluation_inventory_v1" / name).read_bytes())["forecasts"]:
        inv[(scen, x["dataset"], x["origin"], x["model"])] = x["prediction"]
rows = []
for w in sorted(release["windows"], key=lambda w: (w["dataset"], w["origin"])):
    ds, origin = w["dataset"], w["origin"]
    ledger = pd.read_parquet(io.BytesIO(barrier.blob(w["ledger"], release_path.parent)))
    truth, _ = runner.load_truth(specs[ds], ledger, dataset=ds, origin=origin, audit=[])
    meta = kernel.validate_grid(ledger, ds, origin)
    native = kernel.align(truth, meta, "target_native"); obs = ~np.isnan(native)
    ylog = kernel.primary_transform(native[obs], ds)
    sel = meta.loc[obs, ["building_id", "meter", "site_id", "timestamp"]].reset_index(drop=True)
    el = ((sel.timestamp - pd.Timestamp(origin)) / pd.Timedelta(hours=1)).to_numpy()
    band = np.where(el < 168, "h1_7", np.where(el < 672, "h8_28", "h29_62"))
    for scen in ["observed", "proxy"]:
        P = {}
        for m in ["direct_lgb127", "half_lgb_weekly", "equal3_chronos", "equal4", "half_hurdle_equal4", "ordinary_hurdle"]:
            rec = inv[(scen, ds, origin, m)]
            P[m] = kernel.align(pd.read_parquet(io.BytesIO(barrier.blob(rec, Path(rec["path"]).parent))), meta, "prediction_log")[obs]
        L = P["direct_lgb127"]; S = 2 * P["half_lgb_weekly"] - L
        C = 3 * P["equal3_chronos"] - L - S; T = 4 * P["equal4"] - 3 * P["equal3_chronos"]
        np.testing.assert_allclose((L + S + C + T) / 4, P["equal4"], atol=1e-9)
        M = {"L": L, "S": S, "C": np.maximum(C, 0), "T": np.maximum(T, 0), "H": P["ordinary_hurdle"], "L+S": P["half_lgb_weekly"],
             "E3": P["equal3_chronos"], "E4": P["equal4"], "H4": P["half_hurdle_equal4"], "L4": 0.5 * L + 0.5 * P["equal4"],
             "S+C+T": (S + C + T) / 3}
        for name, p in M.items():
            g = sel[["building_id", "meter", "site_id"]].copy(); g["band"] = band; g["n"] = 1; g["sse"] = (p - ylog) ** 2
            s = g.groupby(["building_id", "meter", "site_id", "band"], as_index=False)[["n", "sse"]].sum()
            rows.append(s.assign(scenario=scen, dataset=ds, origin=origin, model=name))
        print(scen, ds, origin, {k: round(float(np.sqrt(((v - ylog) ** 2).mean())), 4) for k, v in M.items()}, flush=True)
pd.concat(rows).to_csv(OUT / "stream_band_sse_all_experts.csv", index=False)
print("done")
