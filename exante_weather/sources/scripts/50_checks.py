# -*- coding: utf-8 -*-
"""Weather-only sanity checks (no meter data is opened).

    .venv-grib/Scripts/python.exe -I -X utf8 scripts/50_checks.py

1. GEFS vs ERA5 2 m temperature at leads 0-24 h, day 5, day 10, day 15 (corr, MAD, bias) per site,
   plus a +-6 h lag scan on leads <= 72 h (a wrong time axis shows up as a non-zero best shift).
2. ERA5 (shifted to local STANDARD time) vs BDG2 weather.csv airTemperature / dewTemperature, 2016,
   plus a +-3 h lag scan (all year, winter, summer) - a wrong coordinate shows up as a large MAD,
   a wrong time convention as a non-zero best lag.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import BDG2_WEATHER, OUT, RAW

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)

BINS = [("0-24h", -1, 24), ("day5_97-120h", 96, 120), ("day10_217-240h", 216, 240), ("day15_337-360h", 336, 360)]


def stats(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return dict(n=int(len(a)), corr=np.nan, mad=np.nan, bias=np.nan)
    return dict(n=int(len(a)), corr=round(float(np.corrcoef(a, b)[0, 1]), 3),
                mad=round(float(np.mean(np.abs(a - b))), 2), bias=round(float(np.mean(a - b)), 2))


def gefs_vs_era5():
    g = pd.read_parquet(OUT / "gefs_site_forecasts.parquet")
    e = pd.read_parquet(OUT / "era5_site_hourly.parquet", columns=["site", "time_utc", "temperature_2m", "dew_point_2m"])
    m = g.merge(e, left_on=["site", "valid_time_utc"], right_on=["site", "time_utc"], how="left")
    print(f"GEFS rows {len(g)}; matched to an ERA5 hour: {int(m['temperature_2m'].notna().sum())}")
    rows = []
    for (site, source, member), d in m.groupby(["site", "source", "member"]):
        for name, lo, hi in BINS:
            x = d[(d["lead_hours"] > lo) & (d["lead_hours"] <= hi)]
            st = stats(x["t2m_c"].to_numpy(float), x["temperature_2m"].to_numpy(float))
            sd = stats(x["dew2m_c"].to_numpy(float), x["dew_point_2m"].to_numpy(float))
            rows.append(dict(site=site, source=source, member=member, lead_bin=name,
                             n_origins=x["origin_local"].nunique(), n=st["n"], corr_t=st["corr"], mad_t=st["mad"],
                             bias_t_gefs_minus_era5=st["bias"], corr_dew=sd["corr"], mad_dew=sd["mad"],
                             bias_dew_gefs_minus_era5=sd["bias"]))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "check_gefs_vs_era5.csv", index=False, lineterminator="\n")

    # lag scan: compare GEFS(valid) with ERA5(valid + shift)
    ee = e.set_index(["site", "time_utc"])["temperature_2m"]
    lrows = []
    short = g[g["lead_hours"] <= 72]
    for (site, source, member), d in short.groupby(["site", "source", "member"]):
        mads = {}
        for sh in range(-6, 7):
            idx = pd.MultiIndex.from_arrays([d["site"], d["valid_time_utc"] + pd.Timedelta(hours=sh)])
            ref = ee.reindex(idx).to_numpy(float)
            mads[sh] = stats(d["t2m_c"].to_numpy(float), ref)["mad"]
        best = min(mads, key=lambda k: (np.inf if np.isnan(mads[k]) else mads[k]))
        lrows.append(dict(site=site, source=source, member=member, mad_shift0=mads[0], best_shift_h=best,
                          mad_best=mads[best], mad_shift_m3=mads[-3], mad_shift_p3=mads[3]))
    lag = pd.DataFrame(lrows)
    lag.to_csv(OUT / "check_gefs_vs_era5_lagscan.csv", index=False, lineterminator="\n")

    wide = res.pivot_table(index=["site", "source", "member"], columns="lead_bin", values=["corr_t", "mad_t"], sort=False)
    wide = wide.reindex(columns=[(a, b[0]) for a in ("corr_t", "mad_t") for b in BINS])
    print("\n=== GEFS vs ERA5 t2m (corr / MAD degC) per site, pooled over origins ===")
    print(wide.to_string())
    print("\n=== summary over sites (median) ===")
    print(res.groupby(["source", "member", "lead_bin"], sort=False)[["n", "corr_t", "mad_t", "bias_t_gefs_minus_era5", "mad_dew"]]
             .median().round(2).to_string())
    print("\n=== lag scan (leads <= 72 h): best ERA5 shift in hours ===")
    print(lag.to_string(index=False))
    return res, lag


def era5_vs_bdg2():
    sites = pd.read_csv(OUT / "sites.csv")
    w = pd.read_csv(BDG2_WEATHER, usecols=["timestamp", "site_id", "airTemperature", "dewTemperature"],
                    parse_dates=["timestamp"])
    w = w[(w["timestamp"] >= "2016-01-01") & (w["timestamp"] < "2017-01-01")]
    e = pd.read_parquet(OUT / "era5_site_hourly.parquet", columns=["site", "time_utc", "temperature_2m", "dew_point_2m"])
    e = e[(e["time_utc"] >= "2015-12-31") & (e["time_utc"] < "2017-01-02")]
    # extra candidate: Wolf at the as-is metadata coordinate (coordinate check only)
    extra = RAW / "era5_coordcheck" / "Wolf_metadata_asis_2016-01-01_2016-12-31.json"
    cands = [(s.site, s.site, s.std_utc_offset_h, s.lat, s.lon) for s in sites.itertuples() if s.dataset == "BDG2"]
    series = {s: d.set_index("time_utc") for s, d in e.groupby("site")}
    if extra.exists():
        js = json.loads(extra.read_bytes())
        d = pd.DataFrame({"time_utc": pd.to_datetime(js["hourly"]["time"], utc=True),
                          "temperature_2m": js["hourly"]["temperature_2m"],
                          "dew_point_2m": js["hourly"]["dew_point_2m"]}).set_index("time_utc")
        d.index = d.index.astype("datetime64[us, UTC]")
        series["Wolf_metadata_asis"] = d
        wolf = sites[sites["site"] == "Wolf"].iloc[0]
        cands.append(("Wolf_metadata_asis", "Wolf", 0, wolf["lat_metadata_median"], wolf["lon_metadata_median"]))
    rows = []
    for label, bsite, off, lat, lon in cands:
        ws = w[w["site_id"] == bsite].set_index("timestamp").sort_index()
        row = dict(candidate=label, bdg2_site=bsite, lat=lat, lon=lon, std_utc_offset_h=off,
                   n_bdg2_hours=int(ws["airTemperature"].notna().sum()))
        if label not in series:
            row["note"] = "no ERA5 (no coordinate)"
            rows.append(row)
            continue
        er = series[label]

        def cmp(lag_h, months=None, col_e="temperature_2m", col_w="airTemperature"):
            x = ws if months is None else ws[ws.index.month.isin(months)]
            # BDG2 local-standard timestamp t  <->  UTC = t - offset ; lag shifts the ERA5 side
            t_utc = (x.index - pd.Timedelta(hours=off) + pd.Timedelta(hours=lag_h)).tz_localize("UTC")
            ref = er[col_e].reindex(t_utc).to_numpy(float)
            return stats(ref, x[col_w].to_numpy(float))
        s0 = cmp(0)
        row.update(n=s0["n"], mad_t=s0["mad"], bias_t_era5_minus_bdg2=s0["bias"], corr_t=s0["corr"])
        sd = cmp(0, col_e="dew_point_2m", col_w="dewTemperature")
        row.update(mad_dew=sd["mad"], bias_dew_era5_minus_bdg2=sd["bias"])
        for name, months in [("all", None), ("winter_DJF", [12, 1, 2]), ("summer_JJA", [6, 7, 8])]:
            mads = {lg: cmp(lg, months)["mad"] for lg in range(-3, 4)}
            best = min(mads, key=lambda k: (np.inf if np.isnan(mads[k]) else mads[k]))
            row[f"best_lag_h_{name}"] = best
            row[f"mad_at_best_lag_{name}"] = mads[best]
            if name != "all":
                row[f"mad_lag0_{name}"] = mads[0]
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "check_era5_vs_bdg2_weather_2016.csv", index=False, lineterminator="\n")
    print("\n=== ERA5 (UTC + standard offset) vs BDG2 weather.csv, 2016, hourly ===")
    print(res.to_string(index=False))
    return res


def bdg2_cross_matrix():
    """Diagnostic only: every BDG2 weather.csv temperature series (2016) against ERA5 at every site
    coordinate we have.  Shows (a) whether a site's weather matches its own coordinate best and
    (b) for the anonymous sites, whether their weather resembles a documented site.  A resemblance is a
    HINT, not documentation - no coordinate is assigned from it."""
    sites = pd.read_csv(OUT / "sites.csv")
    b = sites[sites["dataset"] == "BDG2"]
    w = pd.read_csv(BDG2_WEATHER, usecols=["timestamp", "site_id", "airTemperature"], parse_dates=["timestamp"])
    w = w[(w["timestamp"] >= "2016-01-01") & (w["timestamp"] < "2017-01-01")]
    e = pd.read_parquet(OUT / "era5_site_hourly.parquet", columns=["site", "time_utc", "temperature_2m"])
    e = e[(e["time_utc"] >= "2015-12-31") & (e["time_utc"] < "2017-01-02")]
    series = {s: d.set_index("time_utc")["temperature_2m"] for s, d in e.groupby("site") if s in set(b["site"])}
    rows = []
    wide = w.pivot(index="timestamp", columns="site_id", values="airTemperature")
    for s in b.itertuples():
        ws = w[w["site_id"] == s.site].set_index("timestamp").sort_index()["airTemperature"]
        t_utc = (ws.index - pd.Timedelta(hours=s.std_utc_offset_h)).tz_localize("UTC")
        # other BDG2 sites whose weather.csv temperature series is the very same series (same station)
        same = []
        for o in wide.columns:
            if o != s.site:
                d = (wide[s.site] - wide[o]).dropna()
                if len(d) > 1000 and (d == 0).mean() > 0.999:
                    same.append(o)
        res = {}
        for other, er in series.items():
            st = stats(er.reindex(t_utc).to_numpy(float), ws.to_numpy(float))
            res[other] = (st["mad"], st["corr"])
        ranked = sorted(res.items(), key=lambda kv: kv[1][0])
        own = res.get(s.site, (np.nan, np.nan))
        rows.append(dict(bdg2_weather_site=s.site, has_coordinate=bool(pd.notna(s.lat)), mad_own_coord=own[0],
                         corr_own_coord=own[1], best_match_era5_site=ranked[0][0], best_mad=ranked[0][1][0],
                         best_corr=ranked[0][1][1], second_match=ranked[1][0], second_mad=ranked[1][1][0],
                         own_is_best=(ranked[0][0] == s.site) if pd.notna(s.lat) else np.nan,
                         identical_weather_series_as=";".join(same)))
    res = pd.DataFrame(rows)
    ok_mad = res.loc[res["has_coordinate"], "mad_own_coord"]
    thr = round(float(ok_mad.median() + 3 * 1.4826 * (ok_mad - ok_mad.median()).abs().median()), 2)   # robust outlier bound

    def flag(r):
        same_with_coord = [o for o in r["identical_weather_series_as"].split(";") if o and o in series]
        if r["has_coordinate"]:
            if r["mad_own_coord"] > thr:
                return (f"UNCERTAIN COORDINATE: MAD {r['mad_own_coord']} degC at own coordinate exceeds the robust bound "
                        f"{thr}; weather.csv fits ERA5 at {r['best_match_era5_site']} better (MAD {r['best_mad']})")
            return "ok"
        if same_with_coord:
            return (f"NO COORDINATE; HINT (not applied): weather.csv series identical to {same_with_coord[0]} "
                    f"-> same weather station; candidate proxy = {same_with_coord[0]}")
        if r["best_mad"] <= thr and r["best_corr"] >= 0.97:
            return (f"NO COORDINATE; HINT (not applied): weather.csv fits ERA5 at the coordinate of "
                    f"{r['best_match_era5_site']} (MAD {r['best_mad']}, corr {r['best_corr']}); weaker evidence")
        return "NO COORDINATE; no documented site resembles its weather"
    res["flag"] = res.apply(flag, axis=1)
    res["mad_outlier_bound"] = thr
    res.to_csv(OUT / "check_bdg2_weather_vs_era5_cross_matrix.csv", index=False, lineterminator="\n")
    print("\n=== BDG2 weather.csv (2016) vs ERA5 at every available site coordinate: best match ===")
    print(res.to_string(index=False))
    return res


def refo_vs_op():
    """Like-for-like comparison of the two 2017 sources (v12 reforecast, 0.25/0.5 deg vs the real operational
    run, 1 deg) on identical (site, origin, lead) samples: the 3 origins and 6-hourly leads both have.
    Also the control vs ensemble mean for the operational v12 runs (Norway)."""
    g = pd.read_parquet(OUT / "gefs_site_forecasts.parquet")
    e = pd.read_parquet(OUT / "era5_site_hourly.parquet", columns=["site", "time_utc", "temperature_2m"])
    sites = pd.read_csv(OUT / "sites.csv")
    good = set(sites.loc[sites["coordinate_status"].isin(["ok", "corrected"]), "site"])
    g = g[g["site"].isin(good)].merge(e, left_on=["site", "valid_time_utc"], right_on=["site", "time_utc"], how="left")
    key = ["site", "origin_local", "lead_hours"]
    bins = [("000-024h", -1, 24), ("030-120h", 24, 120), ("126-240h", 120, 240), ("246-384h", 240, 384)]
    out = []
    for label, sel_a, sel_b, na, nb in [
            ("2017 BDG2: reforecast_v12 c00 vs operational c00",
             (g["source"] == "reforecast_v12") & (g["member"] == "c00"),
             (g["source"] == "operational") & (g["member"] == "c00") & (g["grid_res_deg"] == 1.0), "reforecast", "operational"),
            ("2021-22 Norway: operational c00 vs ensemble mean",
             (g["source"] == "operational") & (g["member"] == "c00") & (g["grid_res_deg"] < 1.0),
             (g["source"] == "operational") & (g["member"] == "mean"), "c00", "mean")]:
        a = g[sel_a][key + ["t2m_c", "dew2m_c", "temperature_2m"]]
        b = g[sel_b][key + ["t2m_c", "dew2m_c"]]
        m = a.merge(b, on=key, suffixes=("_a", "_b"))
        for name, lo, hi in bins:
            x = m[(m["lead_hours"] > lo) & (m["lead_hours"] <= hi)]
            if not len(x):
                continue
            out.append(dict(comparison=label, lead_bin=name, n=len(x), n_site_origins=len(x[["site", "origin_local"]].drop_duplicates()),
                            **{f"mad_t_{na}_vs_era5": round(float((x["t2m_c_a"] - x["temperature_2m"]).abs().mean()), 2),
                               f"mad_t_{nb}_vs_era5": round(float((x["t2m_c_b"] - x["temperature_2m"]).abs().mean()), 2),
                               "mad_t_between": round(float((x["t2m_c_a"] - x["t2m_c_b"]).abs().mean()), 2),
                               "mean_t_a_minus_b": round(float((x["t2m_c_a"] - x["t2m_c_b"]).mean()), 2),
                               "mad_dew_between": round(float((x["dew2m_c_a"] - x["dew2m_c_b"]).abs().mean()), 2)}))
    res = pd.DataFrame(out)
    res.to_csv(OUT / "check_gefs_source_member_comparison.csv", index=False, lineterminator="\n")
    print("\n=== like-for-like source / member comparison (sites with ok/corrected coordinates) ===")
    for c, d in res.groupby("comparison", sort=False):
        print(c)
        print(d.drop(columns="comparison").dropna(axis=1, how="all").to_string(index=False))
    return res


if __name__ == "__main__":
    which = sys.argv[1:] or ["gefs", "bdg2", "cross", "sources"]
    if "sources" in which:
        refo_vs_op()
    if "bdg2" in which:
        era5_vs_bdg2()
    if "cross" in which:
        bdg2_cross_matrix()
    if "gefs" in which:
        gefs_vs_era5()
