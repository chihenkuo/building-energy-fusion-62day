# -*- coding: utf-8 -*-
"""How close are the two Magnus-based dew-point derivations to the model's own 2 m dew point?

    .venv-grib/Scripts/python.exe -I -X utf8 scripts/35_check_dew_method.py

Uses the small `dewcheck` download (operational GEFSv12 control, 8 runs x leads 24 h and 240 h):
  A. 0.25 deg: Td_magnus(T2m, RH2m)            vs DPT2m   (method used for 2017 operational + v12 tail)
  B. 0.50 deg: Td_magnus(T2m, RH2m)            vs DPT2m
  C. 0.50 deg: Td_magnus(SPFH2m, PRES_sfc)     vs DPT2m   (method used for the reforecast)
evaluated at the nearest land grid point of every site with a coordinate.
Writes out/check_dew_method.csv (per sample) and prints a summary.
"""
import csv
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import LOGS, OUT, RAW, dewpoint_from_q_p, dewpoint_from_rh

spec = importlib.util.spec_from_file_location("extract_gefs", Path(__file__).resolve().parent / "30_extract_gefs.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def main():
    sites = pd.read_csv(OUT / "sites.csv")
    sites = sites[sites["lat"].notna()]
    grids = ex.load_grids()
    pts = {(s.site, g): ex.nearest_land_point(s.lat, s.lon, grids[g]) for s in sites.itertuples()
           for g in ("v12_0p25", "v12_0p50")}
    with open(LOGS / "gefs_manifest_dewcheck.csv", newline="", encoding="utf-8") as f:
        man = list(csv.DictReader(f))
    data = {}        # (init, lead, product) -> {name: field}
    for r in man:
        d = data.setdefault((r["init"], int(r["lead"]), r["product"]), {})
        for meta, v in ex.read_messages(RAW / r["dest"]):
            name = ex.PARAMS.get(meta["key"])
            assert name is not None and meta["end"] == int(r["lead"]), (r["dest"], meta["key"], meta["end"])
            d[name] = v
    rows = []
    for (init, lead, prod), d in sorted(data.items()):
        if prod == "pgrb2bp5":
            continue
        gname = "v12_0p25" if prod == "pgrb2sp25" else "v12_0p50"
        b = data[(init, lead, "pgrb2bp5")] if prod == "pgrb2ap5" else None
        for s in sites.itertuples():
            p = pts[(s.site, gname)]
            j, i = p["j"], p["i"]
            t_c = d["t2m_k"][j, i] - 273.15
            rh = d["rh2m"][j, i]
            td_model = (d["d2m_k"][j, i] if prod == "pgrb2sp25" else b["d2m_k"][j, i]) - 273.15
            row = dict(init=init, lead_hours=lead, grid=gname, site=s.site, t2m_c=round(float(t_c), 3),
                       rh2m_pct=float(rh), dpt_model_c=round(float(td_model), 3),
                       dpt_magnus_rh_c=round(float(dewpoint_from_rh(t_c, rh)), 3))
            if prod == "pgrb2ap5":
                row["dpt_magnus_spfh_pres_c"] = round(float(dewpoint_from_q_p(b["q2m"][j, i], d["psfc_pa"][j, i])), 3)
            rows.append(row)
    df = pd.DataFrame(rows)
    df["err_rh"] = df["dpt_magnus_rh_c"] - df["dpt_model_c"]
    df["err_spfh_pres"] = df["dpt_magnus_spfh_pres_c"] - df["dpt_model_c"]
    df.to_csv(OUT / "check_dew_method.csv", index=False, lineterminator="\n")
    out = []
    for gname, col in [("v12_0p25", "err_rh"), ("v12_0p50", "err_rh"), ("v12_0p50", "err_spfh_pres")]:
        x = df[df["grid"] == gname]
        for lab, sel in [("all", x), ("T2m>=0C", x[x["t2m_c"] >= 0]), ("T2m<0C", x[x["t2m_c"] < 0])]:
            e = sel[col].dropna()
            out.append(dict(grid=gname, method=col.replace("err_", "magnus_from_"), subset=lab, n=len(e),
                            mean_err=round(e.mean(), 3), mad=round(e.abs().mean(), 3),
                            p95_abs=round(e.abs().quantile(0.95), 3), max_abs=round(e.abs().max(), 3)))
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / "check_dew_method_summary.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 200)
    print("dew-point derivation minus model DPT (deg C):")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
