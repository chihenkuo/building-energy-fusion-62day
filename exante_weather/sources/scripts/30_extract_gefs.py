# -*- coding: utf-8 -*-
"""Decode the downloaded GEFS GRIB2 files and extract the nearest LAND grid point per site.

Run with the dedicated venv (eccodes):
    .venv-grib/Scripts/python.exe -I -X utf8 scripts/30_extract_gefs.py

Outputs: out/gefs_site_forecasts.parquet, out/gefs_grid_points.csv, out/check_gefs_coverage.csv
Native time steps are kept (no interpolation). Every value comes from a decoded GRIB message;
dew point is either the model DPT or derived with the documented Magnus formula.
"""
import csv
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eccodes as ec
import numpy as np
import pandas as pd
from common import (LOGS, OUT, RAW, dewpoint_from_q_p, dewpoint_from_rh, haversine_km, init_for_origin,
                    origins_for_site)

STATIC = RAW / "gefs" / "static"
MANIFEST = LOGS / "gefs_manifest.csv"

# (discipline, category, number, typeOfLevel, level) -> short internal name
PARAMS = {
    (0, 0, 0, "heightAboveGround", 2): "t2m_k",
    (0, 0, 6, "heightAboveGround", 2): "d2m_k",
    (0, 1, 1, "heightAboveGround", 2): "rh2m",
    (0, 1, 0, "heightAboveGround", 2): "q2m",
    (0, 3, 0, "surface", 0): "psfc_pa",
    (0, 2, 2, "heightAboveGround", 10): "u10",
    (0, 2, 3, "heightAboveGround", 10): "v10",
    (0, 1, 8, "surface", 0): "apcp",
    (0, 6, 1, "atmosphere", 0): "tcdc",
    (0, 6, 1, "entireAtmosphere", 0): "tcdc",
    (0, 6, 1, "atmosphereSingleLayer", 0): "tcdc",
    (0, 3, 1, "meanSea", 0): "prmsl_pa",
}


def read_messages(path):
    """Yield (meta dict, values 2-D array [Nj, Ni] with NaN for missing) for each GRIB message."""
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                return
            try:
                g = lambda k: ec.codes_get(gid, k)
                assert g("gridType") == "regular_ll", g("gridType")
                ni, nj = g("Ni"), g("Nj")
                assert g("jScansPositively") == 0 and g("iScansNegatively") == 0
                assert abs(g("latitudeOfFirstGridPointInDegrees") - 90.0) < 1e-6
                assert abs(g("longitudeOfFirstGridPointInDegrees")) < 1e-6
                dx, dy = g("iDirectionIncrementInDegrees"), g("jDirectionIncrementInDegrees")
                assert abs(dx - dy) < 1e-9 and abs(360.0 / dx - ni) < 1e-6 and abs(180.0 / dy + 1 - nj) < 1e-6
                pdt = g("productDefinitionTemplateNumber")
                meta = dict(key=(g("discipline"), g("parameterCategory"), g("parameterNumber"),
                                 g("typeOfLevel"), g("level")),
                            short=g("shortName"), date=g("dataDate"), time=g("dataTime"),
                            start=int(g("startStep")), end=int(g("endStep")), step_units=g("stepUnits"),
                            res=float(dx), ni=ni, nj=nj, pdt=pdt,
                            ens_type=g("typeOfEnsembleForecast") if pdt in (1, 11) else None,
                            pert=g("perturbationNumber") if pdt in (1, 11) else None,
                            derived=g("derivedForecast") if pdt in (2, 12) else None, gid=gid)
                v = ec.codes_get_values(gid)
                if g("bitmapPresent"):
                    v = np.where(v == g("missingValue"), np.nan, v)
                yield meta, v.reshape(nj, ni)
            finally:
                ec.codes_release(gid)


def first_field(path, short):
    for meta, v in read_messages(path):
        if meta["short"] == short:
            return meta, v
    raise KeyError((path, short))


def load_grids():
    """Land masks + orography per grid.  GEFS 0.25-deg products carry no LAND field, so the bitmap of
    SOILW (defined on land points only) is used as the land mask there (and on the 2017 1-deg grid)."""
    grids = {}
    _, orog25 = first_field(STATIC / "opv12_0p25_hgt_soilw_f000.grib2", "orog")
    _, soilw25 = first_field(STATIC / "opv12_0p25_hgt_soilw_f000.grib2", "soilw")
    _, orog25r = first_field(STATIC / "reforecast_v12_Days1-10_hgt_sfc_first.grib2", "orog")
    _, soilw25r = first_field(STATIC / "reforecast_v12_Days1-10_soilw_bgrnd_first.grib2", "soilw")
    _, orog50 = first_field(STATIC / "opv12_0p50_hgt_soilw_f000.grib2", "orog")
    _, soilw50 = first_field(STATIC / "opv12_0p50_hgt_soilw_f000.grib2", "soilw")
    _, land50 = first_field(STATIC / "opv12_0p50_land_f000.grib2", "lsm")
    _, orog50r = first_field(STATIC / "reforecast_v12_Days10-16_hgt_sfc_first.grib2", "orog")
    _, soilw50r = first_field(STATIC / "reforecast_v12_Days10-16_soilw_bgrnd_first.grib2", "soilw")
    _, orog100 = first_field(STATIC / "op2017_1p00_hgt_soilw_f000.grib2", "orog")
    _, soilw100 = first_field(STATIC / "op2017_1p00_hgt_soilw_f000.grib2", "soilw")
    # the reforecast and the operational v12 share grid + orography -> same land mask is applicable
    print("orography identical reforecast vs operational v12: 0.25deg max|diff| = %.4g m, 0.5deg = %.4g m"
          % (np.abs(orog25 - orog25r).max(), np.abs(orog50 - orog50r).max()))
    print("0.5deg: LAND>=0.5 points = %d, SOILW-defined points = %d, disagreement = %d"
          % ((land50 >= 0.5).sum(), np.isfinite(soilw50).sum(), ((land50 >= 0.5) != np.isfinite(soilw50)).sum()))
    print("0.25deg: SOILW-defined (op v12) = %d ; reforecast soilw<0.999 = %d ; disagreement = %d"
          % (np.isfinite(soilw25).sum(), (soilw25r < 0.999).sum(), (np.isfinite(soilw25) != (soilw25r < 0.999)).sum()))
    print("0.5deg LAND unique values:", np.unique(land50)[:10])
    grids["v12_0p25"] = dict(res=0.25, land=np.isfinite(soilw25), orog=orog25, refo_soilw=soilw25r,
                             land_src="SOILW(0-0.1m) bitmap, operational GEFSv12 pgrb2sp25 f000 2020-12-31 00Z")
    grids["v12_0p50"] = dict(res=0.5, land=land50 >= 0.5, orog=orog50, refo_soilw=soilw50r,
                             land_src="LAND>=0.5, operational GEFSv12 pgrb2bp5 f000 2020-12-31 00Z")
    grids["v11_1p00"] = dict(res=1.0, land=np.isfinite(soilw100), orog=orog100,
                             land_src="SOILW(0-0.1m) bitmap, operational GEFS pgrb2a f000 2017-03-31 00Z")
    return grids


def nearest_land_point(lat, lon, grid, halfwidth=3):
    res, land = grid["res"], grid["land"]
    nj, ni = land.shape
    j0 = int(round((90.0 - lat) / res))
    i0 = int(round((lon % 360.0) / res)) % ni
    cand = []
    for dj in range(-halfwidth, halfwidth + 1):
        j = j0 + dj
        if j < 0 or j >= nj:
            continue
        for di in range(-halfwidth, halfwidth + 1):
            i = (i0 + di) % ni
            glat, glon = 90.0 - j * res, i * res
            glon_pm = glon - 360.0 if glon > 180.0 else glon
            cand.append((haversine_km(lat, lon, glat, glon_pm), j, i, glat, glon_pm, bool(land[j, i])))
    cand.sort()
    near_any = cand[0]
    near_land = next(c for c in cand if c[5])
    return dict(j=near_land[1], i=near_land[2], grid_lat=near_land[3], grid_lon=near_land[4],
                grid_dist_km=round(near_land[0], 2), nearest_point_is_land=near_any[5],
                dist_nearest_any_km=round(near_any[0], 2), nearest_any_j=near_any[1], nearest_any_i=near_any[2],
                grid_elev_m=round(float(grid["orog"][near_land[1], near_land[2]]), 1))


def grid_name(source, res):
    if abs(res - 0.25) < 1e-9:
        return "v12_0p25"
    if abs(res - 0.5) < 1e-9:
        return "v12_0p50"
    if abs(res - 1.0) < 1e-9 and source == "operational":
        return "v11_1p00"
    raise ValueError((source, res))


def main():
    t_start = time.time()
    sites = pd.read_csv(OUT / "sites.csv")
    sites = sites[sites["lat"].notna()].reset_index(drop=True)
    grids = load_grids()

    # nearest land grid point per site and grid
    pts, gp_rows = {}, []
    for s in sites.itertuples():
        for gname, grid in grids.items():
            if gname == "v11_1p00" and s.dataset != "BDG2":
                continue                      # 2017 operational runs are only used for BDG2 origins
            p = nearest_land_point(s.lat, s.lon, grid)
            pts[(s.site, gname)] = p
            gp_rows.append(dict(site=s.site, site_lat=s.lat, site_lon=s.lon, grid=gname, grid_res_deg=grid["res"],
                                **{k: p[k] for k in ("grid_lat", "grid_lon", "grid_dist_km", "nearest_point_is_land",
                                                     "dist_nearest_any_km", "grid_elev_m")},
                                land_mask_source=grid["land_src"]))
    gp = pd.DataFrame(gp_rows)
    # the reforecast's own soil-moisture field (no bitmap; water points = 1.0) must agree at the chosen points
    bad = [(k, float(grids[k[1]]["refo_soilw"][p["j"], p["i"]])) for k, p in pts.items()
           if "refo_soilw" in grids[k[1]] and not grids[k[1]]["refo_soilw"][p["j"], p["i"]] < 0.999]
    print(f"chosen 0.25/0.5-deg points that are NOT land in the reforecast's own SOILW field: {bad}")
    assert not bad
    gp.to_csv(OUT / "gefs_grid_points.csv", index=False, lineterminator="\n")

    # which sites need which init
    need = {}
    for s in sites.itertuples():
        for o in origins_for_site(s.site):
            need.setdefault(init_for_origin(o).strftime("%Y%m%d%H"), []).append((s.site, o))

    with open(MANIFEST, newline="", encoding="utf-8") as f:
        man = [r for r in csv.DictReader(f) if r["group"] != "static" and int(r["n_msgs"]) > 0]
    recs = {}          # (site, origin, init, lead, member, source) -> dict
    checked_nearest = set()
    n_files = n_msgs = n_missing_files = 0
    for k, r in enumerate(man, 1):
        path = RAW / r["dest"]
        if not path.exists():
            n_missing_files += 1
            continue
        init = r["init"]
        targets = need.get(init, [])
        if not targets:
            continue
        init_dt = datetime.strptime(init, "%Y%m%d%H").replace(tzinfo=timezone.utc)
        source, member = r["source"], r["member"]
        n_files += 1
        for meta, v in read_messages(path):
            name = PARAMS.get(meta["key"])
            if name is None:
                continue                      # e.g. 100 m wind in other files (not downloaded here)
            assert meta["step_units"] in (1, "h"), meta["step_units"]
            assert f"{meta['date']}{meta['time'] // 100:02d}" == init, (path, meta["date"], meta["time"], init)
            if member == "c00":
                assert meta["pdt"] in (1, 11) and meta["pert"] == 0 and meta["ens_type"] in (0, 1), (path, meta)
            else:
                assert meta["pdt"] in (2, 12) and meta["derived"] == 0, (path, meta)   # 0 = unweighted mean of all members
            gname = grid_name(source, meta["res"])
            n_msgs += 1
            lead = meta["end"]
            for site, origin in targets:
                p = pts[(site, gname)]
                key = (site, origin, init, lead, member, source)
                rec = recs.setdefault(key, dict(grid_res_deg=meta["res"], grid=gname))
                assert rec["grid"] == gname, (key, rec["grid"], gname)
                val = float(v[p["j"], p["i"]])
                assert name not in rec, (key, name, path)
                rec[name] = val
                if name in ("apcp", "tcdc"):
                    rec[name + "_window_h"] = meta["end"] - meta["start"]
                # one-off cross-check of my index arithmetic against ecCodes' own nearest-point search
                ck = (site, gname)
                if ck not in checked_nearest and p["nearest_point_is_land"]:
                    srow = sites[sites["site"] == site].iloc[0]
                    nn = ec.codes_grib_find_nearest(meta["gid"], float(srow["lat"]), float(srow["lon"]))[0]
                    assert abs(nn.lat - p["grid_lat"]) < 1e-6 and abs(((nn.lon + 180) % 360 - 180) - p["grid_lon"]) < 1e-6, (ck, nn, p)
                    assert abs(nn.value - val) < 1e-6 * max(1.0, abs(val)), (ck, nn.value, val)
                    checked_nearest.add(ck)
        if k % 200 == 0:
            print(f"  files {k}/{len(man)}  msgs {n_msgs}  {time.time() - t_start:.0f}s", flush=True)
    print(f"decoded {n_msgs} messages from {n_files} files ({n_missing_files} manifest files not on disk); "
          f"ecCodes nearest-point cross-check passed for {len(checked_nearest)} site/grid pairs")

    rows = []
    for (site, origin, init, lead, member, source), rec in recs.items():
        init_dt = datetime.strptime(init, "%Y%m%d%H").replace(tzinfo=timezone.utc)
        p = pts[(site, rec["grid"])]
        t_k = rec.get("t2m_k", np.nan)
        t_c = t_k - 273.15
        if "d2m_k" in rec:
            dew, method = rec["d2m_k"] - 273.15, "DPT_direct"
        elif "rh2m" in rec and np.isfinite(t_k):
            dew, method = float(dewpoint_from_rh(t_c, rec["rh2m"])), "magnus_from_RH"
        elif "q2m" in rec and "psfc_pa" in rec:
            dew, method = float(dewpoint_from_q_p(rec["q2m"], rec["psfc_pa"])), "magnus_from_spfh_pres"
        else:
            dew, method = np.nan, "none"
        rows.append(dict(
            site=site, origin_local=origin, init_time_utc=init_dt, valid_time_utc=init_dt + timedelta(hours=lead),
            lead_hours=lead, member=member,
            source="reforecast_v12" if source == "reforecast_v12" else "operational",
            grid_res_deg=rec["grid_res_deg"], t2m_c=t_c, dew2m_c=dew, dew_method=method,
            rh2m_pct_native=rec.get("rh2m", np.nan), spfh2m_kgkg=rec.get("q2m", np.nan),
            psfc_hpa=rec["psfc_pa"] / 100.0 if "psfc_pa" in rec else np.nan,
            u10_ms=rec.get("u10", np.nan), v10_ms=rec.get("v10", np.nan),
            prmsl_hpa=rec["prmsl_pa"] / 100.0 if "prmsl_pa" in rec else np.nan,
            tcdc_pct=rec.get("tcdc", np.nan), tcdc_window_h=rec.get("tcdc_window_h", np.nan),
            apcp_mm=rec.get("apcp", np.nan), apcp_window_h=rec.get("apcp_window_h", np.nan),
            grid_lat=p["grid_lat"], grid_lon=p["grid_lon"], grid_dist_km=p["grid_dist_km"],
            grid_elev_m=p["grid_elev_m"]))
    df = pd.DataFrame(rows)
    df["origin_local"] = pd.to_datetime(df["origin_local"]).dt.date
    for c in ("init_time_utc", "valid_time_utc"):
        df[c] = pd.to_datetime(df[c], utc=True).astype("datetime64[us, UTC]")
    df["lead_hours"] = df["lead_hours"].astype("int32")
    for c in ("site", "member", "source", "dew_method"):
        df[c] = df[c].astype("object")
    df = df.sort_values(["site", "origin_local", "source", "member", "lead_hours"]).reset_index(drop=True)
    assert not df.duplicated(["site", "origin_local", "source", "member", "lead_hours"]).any()
    out = OUT / "gefs_site_forecasts.parquet"
    df.to_parquet(out, index=False, engine="pyarrow", compression="snappy", version="2.4")
    print(f"wrote {out.name}: {len(df)} rows, {out.stat().st_size} bytes")

    cov = (df.groupby(["origin_local", "site", "source", "member"])
             .agg(init_time_utc=("init_time_utc", "first"), n_leads=("lead_hours", "size"),
                  min_lead=("lead_hours", "min"), max_lead=("lead_hours", "max"),
                  n_3h_steps=("lead_hours", lambda s: int((np.diff(np.sort(s.values)) == 3).sum())),
                  n_6h_steps=("lead_hours", lambda s: int((np.diff(np.sort(s.values)) == 6).sum())),
                  n_other_steps=("lead_hours", lambda s: int((~np.isin(np.diff(np.sort(s.values)), [3, 6])).sum())),
                  missing_t2m=("t2m_c", lambda s: int(s.isna().sum())),
                  missing_dew=("dew2m_c", lambda s: int(s.isna().sum())),
                  dew_gt_t=("dew2m_c", "size"))
             .reset_index())
    d = df.assign(ex=(df["dew2m_c"] - df["t2m_c"]))
    exc = d.groupby(["origin_local", "site", "source", "member"])["ex"].agg(
        dew_gt_t=lambda s: int((s > 0).sum()), max_dew_minus_t=lambda s: round(float(s.max()), 3)).reset_index()
    cov = cov.drop(columns="dew_gt_t").merge(exc, on=["origin_local", "site", "source", "member"])
    cov.to_csv(OUT / "check_gefs_coverage.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 30)
    print(gp.drop(columns=["land_mask_source"]).to_string(index=False))
    print(cov.groupby(["source", "member", "n_leads", "min_lead", "max_lead", "n_3h_steps", "n_6h_steps",
                       "n_other_steps", "missing_t2m", "missing_dew"]).size().rename("n_site_origins").reset_index().to_string(index=False))
    print(f"total time {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
