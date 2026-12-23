# CHANGES - T1B_exante_weather

## 2026-12-20 - initial build

New, self-contained folder; nothing outside `T1B_exante_weather/` was modified.  Inputs read
outside the folder (read-only): BDG2 `metadata.csv` (site_id, lat, lng, timezone, site_id_kaggle)
and `weather.csv` (timestamp, site_id, airTemperature, dewTemperature).  No meter file was opened.
No GPU; downloads used at most 4 parallel connections; decoding is single-process.

### What was built

| step | script | result |
|---|---|---|
| sites | `scripts/00_make_sites.py` | `out/sites.csv` (21 sites: 19 BDG2 + Drammen + Oslo) |
| ERA5 download | `scripts/10_fetch_era5_openmeteo.py` | `raw/era5/*.json` (Open-Meteo archive API, `models=era5`), paced + resumable |
| GEFS plan/fetch | `scripts/20_gefs_fetch.py` | `logs/gefs_manifest.csv`, `logs/gefs_size_table.csv`, `raw/gefs/**` (idx + byte-range subsets) |
| GEFS extraction | `scripts/30_extract_gefs.py` | `out/gefs_site_forecasts.parquet`, `out/gefs_grid_points.csv`, `out/check_gefs_coverage.csv` |
| dew-method check | `scripts/35_check_dew_method.py` | `out/check_dew_method*.csv` |
| ERA5 tidy | `scripts/40_build_era5_parquet.py` | `out/era5_site_hourly.parquet`, `out/era5_coverage.csv`, `out/era5_grid_points.csv` |
| checks | `scripts/50_checks.py` | `out/check_gefs_vs_era5*.csv`, `out/check_gefs_source_member_comparison.csv`, `out/check_era5_vs_bdg2_weather_2016.csv`, `out/check_bdg2_weather_vs_era5_cross_matrix.csv` |
| inventory / README | `scripts/60_inventory.py`, `scripts/70_render_readme.py` | `out/INVENTORY.md`, `README.md` (from `scripts/README.template.md`) |

`scripts/common.py` holds the fixed initialisation rule, the origins, paths and the Magnus formulas.
`scripts/_probe_grib.py` is a debug helper (prints GRIB message metadata).  GRIB decoding: dedicated
venv `.venv-grib` (ecCodes 2.50.1 binary wheel; exact versions in `scripts/requirements-venv-grib.txt`);
the first library tried worked, no fallback was needed.  Five extracted values were re-read
independently with cfgrib/xarray and agree exactly.

### Deviations from the brief (all flagged in the outputs)

1. **ERA5 is not complete for 1991-2022.**  Open-Meteo counts weighted calls
   (`X-RateLimit-Cost` = days/14 x variables/10 = 208.7 per site-decade), so 17 coordinates x 1991-2022
   costs about 11 400 calls against a free limit of 10 000 per day.  The script was run with a
   self-imposed daily budget of 9 100 and an hourly budget of 4 500; 57 requests were made, all HTTP
   200 (no 429), 8 870 weighted calls.  State at delivery: **2001-2022 complete for all 18 sites with a
   coordinate; 1991-2000 present only for Drammen, Oslo, Bear, Bull and Cockatoo**.  Missing: 1991-2000
   for 12 coordinates (about 2 505 weighted calls).  To finish: re-run
   `scripts/10_fetch_era5_openmeteo.py` on a later day, then scripts 40, 50, 60 and 70 (the parquet
   hash and the README inventory will change).  The request order was changed once while running
   (2021-2022 before 1991-2000) and the process was restarted twice (run logs 1-3 in `logs/`); the
   second restart followed a 179-s response on an idle keep-alive connection, after which the script
   opens a fresh connection per request.
2. **Site coordinates** (see README section 2):
   * Bobcat, Gator, Swan: no coordinate, no documented city -> no weather rows (hints recorded, not applied).
   * Eagle: a coordinate is *proposed* (Princeton NJ) from a documented chain (paper Table 1/3 by Kaggle
     id and building count); `coordinate_status = proposed`.  Drop the site if this is not accepted.
   * Peacock: metadata coordinate kept as prescribed but flagged `uncertain` (probably wrong).
   * Wolf: longitude sign corrected (`coordinate_status = corrected`).
3. **Reforecast**: no lead 0 exists (leads 3-384 h); control member only.  A 5-member mean would
   need about 2.7 GB more (p01-p04), so it was not fetched.
4. **2017 operational runs**: only the 1.0-deg `pgrb2a` product exists in the bucket (6-hourly, no
   mean product); control only.  2016-12-31 is not in the bucket (it starts 2017-01-01).
5. **Optional variables** (10 m wind, cloud cover, MSL pressure, precipitation) were fetched only for
   the 2017 operational runs, where they are cheap.  For the reforecast (+1.8 GB) and the v12
   operational runs (+2.7 GB) they were skipped to stay near the 3 GB budget; the size table is in
   `logs/gefs_size_table.csv` and in the README.  Surface pressure is included where it was needed for
   the dew point (reforecast) or cheap (2017 operational).
6. **Land mask**: GEFS 0.25-deg and 1.0-deg products have no LAND field; the `SOILW` bitmap is used
   as the land mask there (0.5 deg uses LAND).  Declared in the README and in `out/gefs_grid_points.csv`.
7. **Extra columns** in `gefs_site_forecasts.parquet` beyond the requested ones: `dew_method`,
   native humidity inputs, the grid point (`grid_lat`, `grid_lon`, `grid_dist_km`, `grid_elev_m`) and
   the accumulation windows.  Dew point is not clipped to the air temperature.
8. **ERA5 request details** not fixed by the brief: `cell_selection=land` (Open-Meteo default, made
   explicit), `wind_speed_unit=ms`, `timezone=GMT`; Open-Meteo's default elevation adjustment is kept.
9. **Small extra downloads** for verification: Wolf at the as-is metadata coordinate for 2016
   (`raw/era5_coordcheck/`, about 21 weighted API calls) and the `dewcheck` GRIB set (47.8 MB).
10. **Extra checks** beyond the brief: lag scans (time-axis check), cross-site weather matrix,
    reforecast-vs-operational and control-vs-mean comparisons, dew-method check, independent cfgrib
    spot-check.
11. Both parquet files are written with the venv's pandas/pyarrow and were read back with the base
    Anaconda (pandas 3.0.1 / pyarrow 23.0.1).
