"""Post-scoring supplementary metrics for the fixed independent assessments (v27).

Read-only use of the sealed forecasts (observed-weather and past-weather proxy)
and the bound target sources. No model is fitted, selected or re-weighted.
Outputs per-stream hourly native-unit statistics for ASHRAE Guideline 14 style
CV(RMSE)/NMBE, demand-regime and horizon strata, and proxy-weather RMSLE.
"""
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
OUT.mkdir(exist_ok=True)
release_path = ROOT / "final_evaluation_release_v1.json"
release = json.loads(release_path.read_bytes())
specs = runner.bound_sources(release)
inv = {}
for scen, name in [("observed", "primary_inventory.json"), ("proxy", "proxy_inventory.json")]:
    d = json.loads((ROOT / "final_evaluation_inventory_v1" / name).read_bytes())
    for x in d["forecasts"]:
        inv[(scen, x["dataset"], x["origin"], x["model"])] = x["prediction"]

origin_rows, stream_rows = [], []
for w in release["windows"]:
    ds, origin = w["dataset"], w["origin"]
    ledger = pd.read_parquet(io.BytesIO(barrier.blob(w["ledger"], release_path.parent)))
    truth, _ = runner.load_truth(specs[ds], ledger, dataset=ds, origin=origin, audit=[])
    meta = kernel.validate_grid(ledger, ds, origin)
    native = kernel.align(truth, meta, "target_native")
    obs = ~np.isnan(native)
    y_nat = native[obs]
    y_log = kernel.primary_transform(y_nat, ds)
    sel = meta.loc[obs, ["building_id", "meter", "site_id", "timestamp"]].reset_index(drop=True)
    elapsed = ((sel.timestamp - pd.Timestamp(origin)) / pd.Timedelta(hours=1)).to_numpy()
    zero = y_nat == 0
    masks = {"all": np.ones_like(zero), "zero": zero, "positive": ~zero,
             "h1_7": elapsed < 168, "h8_28": (elapsed >= 168) & (elapsed < 672), "h29_62": elapsed >= 672}
    for scen in ["observed", "proxy"]:
        for m in release["models"]:
            name = m["name"]
            rec = inv[(scen, ds, origin, name)]
            pred = pd.read_parquet(io.BytesIO(barrier.blob(rec, Path(rec["path"]).parent)))
            p = kernel.align(pred, meta, "prediction_log")[obs]
            e2 = (p - y_log) ** 2
            row = dict(scenario=scen, dataset=ds, origin=origin, model=name)
            for k, mk in masks.items():
                row[f"n_{k}"] = int(mk.sum()); row[f"sse_{k}"] = float(e2[mk].sum())
                row[f"rmsle_{k}"] = float(np.sqrt(e2[mk].mean()))
            origin_rows.append(row)
            if scen == "observed":
                yhat = np.clip(np.expm1(p), 0, None)
                g = sel[["building_id", "meter", "site_id"]].copy()
                g["n"] = 1; g["sse_log"] = e2; g["y"] = y_nat; g["yhat"] = yhat
                g["res"] = y_nat - yhat; g["res2"] = (y_nat - yhat) ** 2; g["zero"] = zero
                s = g.groupby(["building_id", "meter", "site_id"], as_index=False)[["n", "sse_log", "y", "yhat", "res", "res2", "zero"]].sum()
                s = s.assign(dataset=ds, origin=origin, model=name)
                stream_rows.append(s)
            print(scen, ds, origin, name, round(row["rmsle_all"], 6), flush=True)

pd.DataFrame(origin_rows).to_csv(OUT / "origin_strata_observed_and_proxy.csv", index=False)
pd.concat(stream_rows).to_csv(OUT / "stream_hourly_native_observed.csv", index=False)
print("done")
