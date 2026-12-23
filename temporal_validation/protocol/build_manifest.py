"""Dated protocol timeline and forecast-hash manifest for the independent assessment (R1 comment 1)."""
import json, hashlib
from pathlib import Path
import pandas as pd
ROOT = Path(r"F:\chatgpt\基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測\research_20261009\independent_validation_design_20261010")
rel_raw = (ROOT / "final_evaluation_release_v1.json").read_bytes()
rel = json.loads(rel_raw)
rows = []
for scen, name in [("observed", "primary_inventory.json"), ("proxy", "proxy_inventory.json")]:
    inv = json.loads((ROOT / "final_evaluation_inventory_v1" / name).read_bytes())
    for x in inv["forecasts"]:
        p = Path(x["prediction"]["path"])
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == x["prediction"]["sha256"], p
        rows.append(dict(weather=scen, dataset=x["dataset"], origin=x["origin"], method=x["model"],
                         file=p.name, sha256=h))
m = pd.DataFrame(rows).sort_values(["weather", "dataset", "origin", "method"])
m.to_csv("forecast_hash_manifest.csv", index=False)
timeline = [
    ("2026-10-10 16:31 (UTC+8)", "Evaluation release frozen: six methods, fusion weights, eight origins, scorer, 20 contrasts", hashlib.sha256(rel_raw).hexdigest()),
    ("2026-10-11 01:26-01:27", "All 96 forecasts (48 observed-weather, 48 proxy-weather) written and hashed; inventory sealed", ""),
    ("2026-10-11 01:40", "48 observed-weather forecasts scored against the targets; 20 pre-specified contrasts computed", ""),
    ("2026-10-11 01:58", "Native-unit energy diagnostics computed", ""),
    ("2026-10-12", "Post hoc analyses (simple-average contrasts, proxy scores, strata, Guideline 14)", ""),
    ("2026-12-20", "Post hoc revision analyses (proxy-weather intervals, hurdle ablation, prequential bias correction)", ""),
]
pd.DataFrame(timeline, columns=["date", "event", "sha256"]).to_csv("protocol_timeline.csv", index=False)
print(len(m), "forecasts verified;", m.weather.value_counts().to_dict())
