"""ENB-D-26-09157 revision: experiments A (proxy-weather errors), B (L4 hurdle ablation) and
D (prequential bias correction) on the 96 sealed independent forecasts. No model is refitted.
Rules: see A_/B_/D_ CHANGES.md (written before this script was run)."""
import io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"F:\chatgpt\基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測\research_20261009\independent_validation_design_20261010")
sys.path.insert(0, str(ROOT))
import prediction_barrier_v2 as barrier
import score_kernel_v2 as kernel
import final_score_runner_v2 as runner

OUT = Path(__file__).resolve().parent / "outputs"; OUT.mkdir(exist_ok=True)
release_path = ROOT / "final_evaluation_release_v1.json"
release = json.loads(release_path.read_bytes())
specs = runner.bound_sources(release)
inv = {}
for scen, name in [("observed", "primary_inventory.json"), ("proxy", "proxy_inventory.json")]:
    d = json.loads((ROOT / "final_evaluation_inventory_v1" / name).read_bytes())
    for x in d["forecasts"]:
        inv[(scen, x["dataset"], x["origin"], x["model"])] = x["prediction"]
BASE = [m["name"] for m in release["models"]]
MODELS = BASE + ["half_lgb_equal4"]          # L4 = 1/2 L + 1/2 E4 (log space)
RMIN, RMAX, MINOBS = 0.5, 2.0, 168

windows = sorted(release["windows"], key=lambda w: (w["dataset"], w["origin"]))
prev_ratio = {}      # (scen, model, ds) -> DataFrame [building_id, meter, r_stream, r_meter]
grouped, origin_rows, stream_rows = [], [], []
for w in windows:
    ds, origin = w["dataset"], w["origin"]
    ledger = pd.read_parquet(io.BytesIO(barrier.blob(w["ledger"], release_path.parent)))
    truth, _ = runner.load_truth(specs[ds], ledger, dataset=ds, origin=origin, audit=[])
    meta = kernel.validate_grid(ledger, ds, origin)
    native = kernel.align(truth, meta, "target_native")
    obs = ~np.isnan(native)
    y = native[obs]
    ylog = kernel.primary_transform(y, ds)
    sel = meta.loc[obs, ["building_id", "meter", "site_id", "timestamp"]].reset_index(drop=True)
    zero = y == 0
    elapsed = ((sel.timestamp - pd.Timestamp(origin)) / pd.Timedelta(hours=1)).to_numpy()
    masks = {"all": np.ones_like(zero), "zero": zero, "positive": ~zero,
             "h1_7": elapsed < 168, "h8_28": (elapsed >= 168) & (elapsed < 672), "h29_62": elapsed >= 672}
    keys = sel[["building_id", "meter", "site_id"]]
    for scen in ["observed", "proxy"]:
        preds = {}
        for m in BASE:
            rec = inv[(scen, ds, origin, m)]
            preds[m] = kernel.align(pd.read_parquet(io.BytesIO(barrier.blob(rec, Path(rec["path"]).parent))), meta, "prediction_log")[obs]
        preds["half_lgb_equal4"] = 0.5 * preds["direct_lgb127"] + 0.5 * preds["equal4"]
        for m in MODELS:
            p = preds[m]
            yhat = np.clip(np.expm1(p), 0, None)
            variants = {"none": yhat}
            key = (scen, m, ds)
            if key in prev_ratio:
                pr = prev_ratio[key]
                j = keys[["building_id", "meter"]].merge(pr, on=["building_id", "meter"], how="left")
                variants["stream"] = yhat * j.r_stream.fillna(1.0).to_numpy()
                variants["meter"] = yhat * j.r_meter.fillna(1.0).to_numpy()
            for corr, yh in variants.items():
                e2 = (np.log1p(yh) - ylog) ** 2 if corr != "none" else (p - ylog) ** 2
                row = dict(scenario=scen, dataset=ds, origin=origin, model=m, correction=corr)
                for k, mk in masks.items():
                    row[f"n_{k}"] = int(mk.sum()); row[f"sse_{k}"] = float(e2[mk].sum())
                    row[f"rmsle_{k}"] = float(np.sqrt(e2[mk].mean())) if mk.any() else np.nan
                origin_rows.append(row)
                g = keys.copy(); g["n"] = 1; g["sse"] = e2; g["y"] = y; g["yhat"] = yh
                g["res"] = y - yh; g["res2"] = (y - yh) ** 2; g["zero"] = zero
                s = g.groupby(["building_id", "meter", "site_id"], as_index=False)[["n", "sse", "y", "yhat", "res", "res2", "zero"]].sum()
                s = s.assign(scenario=scen, dataset=ds, origin=origin, model=m, correction=corr)
                stream_rows.append(s)
                if corr == "none":
                    grouped.append(s[["building_id", "meter", "site_id", "n", "sse"]].assign(dataset=ds, origin=origin, model=m, scenario=scen))
                    # ratios for the NEXT origin, from this fully observed window
                    r = s[["building_id", "meter", "n", "y", "yhat"]].copy()
                    ok = (r.n >= MINOBS) & (r.yhat > 0)
                    r["r_stream"] = np.where(ok, np.clip(r.y / r.yhat.where(r.yhat > 0, 1), RMIN, RMAX), 1.0)
                    mt = r[ok].groupby("meter")[["y", "yhat"]].sum()
                    mt["r_meter"] = np.clip(mt.y / mt.yhat, RMIN, RMAX)
                    r = r.merge(mt[["r_meter"]], left_on="meter", right_index=True, how="left").fillna({"r_meter": 1.0})
                    prev_ratio[key] = r[["building_id", "meter", "r_stream", "r_meter"]]
                print(scen, ds, origin, m, corr, round(row["rmsle_all"], 6), flush=True)
pd.DataFrame(origin_rows).to_csv(OUT / "origin_strata_r1.csv", index=False)
pd.concat(stream_rows).to_csv(OUT / "stream_native_r1.csv", index=False)
gr = pd.concat(grouped)
for c in ["building_id", "meter", "site_id", "n"]:
    gr[c] = gr[c].astype("int64")
gr.to_csv(OUT / "grouped_errors_r1.csv", index=False)
print("done")
