# -*- coding: utf-8 -*-
"""Tidy the raw Open-Meteo ERA5 JSON files into out/era5_site_hourly.parquet.

    .venv-grib/Scripts/python.exe -I -X utf8 scripts/40_build_era5_parquet.py

Idempotent: re-run after scripts/10_fetch_era5_openmeteo.py has fetched more blocks.
Also writes out/era5_coverage.csv (which site/decade blocks are present) and
out/era5_grid_points.csv (the ERA5 grid cell + elevation Open-Meteo reports per request).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import OUT, RAW, haversine_km

HOURLY = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "wind_speed_10m",
          "wind_direction_10m", "cloud_cover", "pressure_msl", "precipitation"]
BLOCKS = [("1991-01-01", "2000-12-31"), ("2001-01-01", "2010-12-31"),
          ("2011-01-01", "2020-12-31"), ("2021-01-01", "2022-12-31")]
EXPECTED_UNITS = {"temperature_2m": "°C", "dew_point_2m": "°C", "relative_humidity_2m": "%",
                  "wind_speed_10m": "m/s", "wind_direction_10m": "°", "cloud_cover": "%",
                  "pressure_msl": "hPa", "precipitation": "mm"}


def load(path):
    js = json.loads(path.read_bytes())
    assert js["utc_offset_seconds"] == 0 and js["timezone"] == "GMT", path
    for v, u in EXPECTED_UNITS.items():
        assert js["hourly_units"][v] == u, (path, v, js["hourly_units"][v])
    h = js["hourly"]
    df = pd.DataFrame({"time_utc": pd.to_datetime(h["time"], format="%Y-%m-%dT%H:%M", utc=True)})
    for v in HOURLY:
        df[v] = pd.array(h[v], dtype="float64")       # JSON null -> NaN
    meta = dict(grid_lat=js["latitude"], grid_lon=js["longitude"], elevation_m=js["elevation"])
    return df, meta


def main():
    sites = pd.read_csv(OUT / "sites.csv")
    frames, cov, gpts = [], [], []
    by_site = sites.set_index("site")
    for s in sites.itertuples():
        # a site with exactly the same coordinate as another one reuses that site's raw files
        alias = s.era5_download_alias if isinstance(s.era5_download_alias, str) and s.era5_download_alias else None
        if alias:
            assert (by_site.loc[alias, "lat"], by_site.loc[alias, "lon"]) == (s.lat, s.lon), (s.site, alias)
        for a, b in BLOCKS:
            p = RAW / "era5" / f"{alias or s.site}_{a}_{b}.json"
            exp = int((pd.Timestamp(b) - pd.Timestamp(a)).days + 1) * 24
            row = dict(site=s.site, block=f"{a[:4]}-{b[:4]}", expected_hours=exp, present=p.exists(), rows=0)
            if p.exists():
                df, meta = load(p)
                assert len(df) == exp and df["time_utc"].is_monotonic_increasing and df["time_utc"].is_unique
                assert df["time_utc"].iloc[0] == pd.Timestamp(a, tz="UTC")
                df.insert(0, "site", s.site)
                frames.append(df)
                row["rows"] = len(df)
                for v in HOURLY:
                    row[f"nan_{v}"] = int(df[v].isna().sum())
                gpts.append(dict(site=s.site, block=row["block"], site_lat=s.lat, site_lon=s.lon, **meta,
                                 grid_dist_km=round(haversine_km(s.lat, s.lon, meta["grid_lat"], meta["grid_lon"]), 2),
                                 raw_file=p.name, raw_bytes=p.stat().st_size,
                                 note=f"same coordinate as {alias}: raw file reused" if alias else ""))
            elif pd.isna(s.lat):
                row["note"] = "no coordinate (anonymous BDG2 site) - not requested"
            else:
                row["note"] = "NOT YET DOWNLOADED (Open-Meteo daily quota) - re-run scripts/10 then scripts/40"
            cov.append(row)
    out = pd.concat(frames, ignore_index=True)
    out["time_utc"] = out["time_utc"].astype("datetime64[us, UTC]")
    out["site"] = out["site"].astype("object")
    out = out.sort_values(["site", "time_utc"]).reset_index(drop=True)
    assert not out.duplicated(["site", "time_utc"]).any()
    path = OUT / "era5_site_hourly.parquet"
    out.to_parquet(path, index=False, engine="pyarrow", compression="zstd", version="2.4")
    cov = pd.DataFrame(cov)
    cov.to_csv(OUT / "era5_coverage.csv", index=False, lineterminator="\n")
    g = pd.DataFrame(gpts)
    g.to_csv(OUT / "era5_grid_points.csv", index=False, lineterminator="\n")
    # the grid cell must not change between blocks of a site
    chk = g.groupby("site")[["grid_lat", "grid_lon", "elevation_m"]].nunique().max().max()
    print(f"wrote {path.name}: {len(out)} rows, {path.stat().st_size} bytes; grid cell constant per site: {chk == 1}")
    piv = cov.pivot(index="site", columns="block", values="rows").astype(int)
    pd.set_option("display.width", 200)
    print(piv.to_string())
    print(g.drop_duplicates("site")[["site", "site_lat", "site_lon", "grid_lat", "grid_lon", "elevation_m", "grid_dist_km"]].to_string(index=False))
    nan_cols = [c for c in cov.columns if c.startswith("nan_")]
    print("total NaN per variable:", cov[nan_cols].sum().astype(int).to_dict())
    print("value ranges:")
    print(out[HOURLY].describe().loc[["min", "max", "mean"]].round(2).to_string())


if __name__ == "__main__":
    main()
