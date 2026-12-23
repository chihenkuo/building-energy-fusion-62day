# T1B ex-ante weather: archived GEFS forecasts + ERA5 history at the study sites

Weather-only data engineering for the building-energy forecasting study (62-day hourly forecasts
issued at fixed origins).  It provides what a forecaster could really have known at each forecast
origin: (a) the NOAA GEFS forecast issued before the origin and (b) ERA5 hourly history for
climatology and for checking.  No meter data was read or analysed; only `metadata.csv`
(coordinates, time zone, Kaggle id, building counts) and `weather.csv` of BDG2 were opened.

This file is rendered by `scripts/70_render_readme.py` from `scripts/README.template.md` and the
current outputs (rendered {{RENDERED_AT}}).  Re-render after any rebuild.

## 1. Fixed initialisation rule (do not change)

For a forecast origin at local midnight on date D, use the GEFS run initialised at **00 UTC on
the calendar day before D** (e.g. 2016-12-31 00Z for the 2017-01-01 origin).  That run was
disseminated several hours before local midnight of D at every site (UTC-8 ... UTC+1).
Implemented once, in `scripts/common.py::init_for_origin`.

| sites | origins (local midnight) | GEFS init (00 UTC) |
|---|---|---|
| BDG2 sites | 2017-01-01, 2017-04-01, 2017-07-01, 2017-10-01 | 2016-12-31, 2017-03-31, 2017-06-30, 2017-09-30 |
| Drammen | 2021-01-01, 2021-04-01, 2021-07-01, 2021-10-01, 2022-01-01 | 2020-12-31, 2021-03-31, 2021-06-30, 2021-09-30, 2021-12-31 |
| Oslo | 2022-01-01, 2022-04-01, 2022-07-01, 2022-10-01 | 2021-12-31, 2022-03-31, 2022-06-30, 2022-09-30 |

`lead_hours` counts from the init time, so local midnight of the origin is lead 24 h minus the
UTC offset (lead 23 h in Norway, 24 h in the UK/Ireland, 29-32 h in North America, standard time).

## 2. Sites (`out/sites.csv`)

One coordinate per site.  BDG2: median of the building `lat`/`lng` in `metadata.csv` (all buildings
of a site share one coordinate).  `coordinate_status`: ok / corrected / proposed / uncertain / missing.

{{SITES_TABLE}}

Coordinate findings (details: `out/check_era5_vs_bdg2_weather_2016.csv`,
`out/check_bdg2_weather_vs_era5_cross_matrix.csv`):

* **Bobcat, Gator, Swan: no coordinate** in `metadata.csv`, and the BDG2 data descriptor
  (Miller et al. 2020, Table 1) lists them as Anonymous / location N/A.  No coordinate was guessed;
  they have **no GEFS/ERA5 rows**.  Hints that were *not* applied: the `weather.csv` series of Gator is
  identical to Panther's (same weather station, so the Panther rows are a candidate proxy); Swan's
  series resembles ERA5 at Bear's coordinate but is not the same station; nothing resembles Bobcat.
* **Eagle: proposed coordinate (flagged).**  `metadata.csv` has no coordinate for Eagle, but Eagle is
  Kaggle site 14 with 106 buildings there, and the paper's Table 1 documents Kaggle site 14
  (106 buildings) as Princeton University, Princeton NJ (printed under the name Peacock; Table 3 gives
  its weather station as ISD 724095-14792).  Eagle's `weather.csv` series fits ERA5 at that coordinate
  as well as the best sites do.  The proposed coordinate is the one `metadata.csv` lists under Peacock.
* **Peacock: coordinate uncertain, probably wrong.**  In `metadata.csv` Peacock is Kaggle site 6 with
  47 buildings, which the paper lists as an Anonymous site (climate zone 4A, printed under the name
  Eagle).  Its `weather.csv` series fits ERA5 at the Princeton coordinate worst of all sites and fits a
  mid-Atlantic climate further south better.  Rows are still produced at the metadata coordinate (as the
  brief prescribes) but should not be used for Peacock's buildings without a decision.  Eagle and
  Peacock rows are numerically identical because they share the coordinate.
* **Wolf: corrected.**  `metadata.csv` has lng = +6.2603 with time zone Europe/Dublin; the paper
  documents Dublin, Ireland.  The sign was flipped (53.3498 N, 6.2603 W); the weather check confirms it.
* Hog is "Anonymous" in the paper but has a coordinate in `metadata.csv`; it passes the weather check.

## 3. Sources

### 3a. GEFS (NOAA Open Data Dissemination on AWS, anonymous HTTPS, no credentials)

| `source` | init dates | bucket / prefix | grid, step | members here |
|---|---|---|---|---|
| `reforecast_v12` | 2016-12-31, 2017-03-31, 2017-06-30, 2017-09-30 | `https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast/YYYY/YYYYMMDD00/c00/Days:1-10/` and `.../Days:10-16/` (files `tmp_2m_*`, `spfh_2m_*`, `pres_sfc_*`, one GRIB2 file per variable) | 0.25 deg, 3-hourly, leads 3-240 h; 0.5 deg, 6-hourly, leads 246-384 h (**no lead 0**) | `c00` |
| `operational` (GEFS v11, real 2017 runs) | 2017-03-31, 2017-06-30, 2017-09-30 (2016-12-31 is **not** in the bucket; it starts 2017-01-01) | `https://noaa-gefs-pds.s3.amazonaws.com/gefs.YYYYMMDD/00/gec00.t00z.pgrb2afFFF` | 1.0 deg, 6-hourly, leads 0-384 h | `c00` |
| `operational` (GEFS v12) | 2020-12-31 ... 2022-09-30 (8 runs) | `https://noaa-gefs-pds.s3.amazonaws.com/gefs.YYYYMMDD/00/atmos/pgrb2sp25/ge{c00,avg}.t00z.pgrb2s.0p25.fFFF` (leads 0-240 h) and `.../atmos/pgrb2ap5/ge{c00,avg}.t00z.pgrb2a.0p50.fFFF` (leads 246-384 h) | 0.25 deg, 3-hourly to 240 h; 0.5 deg, 6-hourly 246-384 h | `c00`, `mean` (NCEP's `geavg`) |

Only the needed GRIB messages were fetched, using the wgrib2 `.idx` sidecars and HTTP Range requests
(the reforecast per-variable files were fetched whole).  Exact URLs and byte ranges of every piece:
`logs/gefs_manifest.csv` (and `logs/gefs_manifest_dewcheck.csv`).  Planned sizes, including what was
deliberately **not** fetched to stay near the 3 GB budget:

{{SIZE_TABLE}}

Static fields: orography (`HGT:surface`), `SOILW` and, at 0.5 deg, `LAND` from
`gefs.20201231/00/atmos/pgrb2{sp25,ap5,bp5}` f000, from `gefs.20170331/00/gec00.t00z.pgrb2af000`,
and the first message of the reforecast `hgt_sfc`/`soilw_bgrnd` files.

### 3b. ERA5 (Open-Meteo Historical Weather API; free, no key)

`https://archive-api.open-meteo.com/v1/archive?latitude=..&longitude=..&start_date=..&end_date=..`
`&hourly=temperature_2m,dew_point_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,cloud_cover,pressure_msl,precipitation`
`&models=era5&timezone=GMT&cell_selection=land&wind_speed_unit=ms`

`models=era5` pins ERA5 (0.25 deg) so that no ERA5-Land / IFS blend is mixed in.  One request per
site per decade block (1991-2000, 2001-2010, 2011-2020, 2021-2022), strictly sequential, paced below
the documented free limits (600/min, 5 000/h, 10 000/day).  Raw JSON: `raw/era5/`.

**Completeness.** {{ERA5_STATUS}}

{{ERA5_COVERAGE}}

Open-Meteo returns the ERA5 cell it selected and the elevation it used (`out/era5_grid_points.csv`).
By default (kept here) Open-Meteo adjusts temperature from the ERA5 cell height to the 90 m DEM
elevation of the requested coordinate, so the ERA5 series refers to the site elevation, while the
GEFS values refer to the model orography (`grid_elev_m`).

## 4. Outputs

### `out/gefs_site_forecasts.parquet` ({{GEFS_ROWS}} rows)

| column | meaning |
|---|---|
| `site`, `origin_local` (date) | site and forecast origin (local midnight of that date) |
| `init_time_utc`, `valid_time_utc`, `lead_hours` | GEFS init (fixed rule), valid time, lead; **native step, not interpolated** |
| `member` | `c00` (control) or `mean` (NCEP ensemble mean `geavg`, v12 operational runs only) |
| `source` | `reforecast_v12` or `operational` |
| `grid_res_deg` | 0.25 / 0.5 / 1.0 (changes inside a run at lead 240 -> 246 h for v12) |
| `t2m_c` | 2 m temperature, K - 273.15 |
| `dew2m_c`, `dew_method` | 2 m dew point and how it was obtained: `DPT_direct` (model field), `magnus_from_RH`, `magnus_from_spfh_pres` |
| `rh2m_pct_native`, `spfh2m_kgkg`, `psfc_hpa` | native humidity inputs where they were downloaded |
| `u10_ms`, `v10_ms`, `prmsl_hpa`, `tcdc_pct`, `apcp_mm` (+ `tcdc_window_h`, `apcp_window_h`) | optional variables, **only for the 2017 operational runs** (period fields are 6-h averages / accumulations ending at the valid time; absent at lead 0) |
| `grid_lat`, `grid_lon`, `grid_dist_km`, `grid_elev_m` | the grid point used, its distance to the site, model orography |

Units were converted only as stated (K -> deg C, Pa -> hPa).  Dew point is **not** clipped to the air
temperature; the largest excess is {{DEW_EXCESS}}.

Dew-point formulas (Magnus form, Alduchov & Eskridge 1996 coefficients, over liquid water;
`scripts/common.py`): `es(T) = 6.1094 exp(17.625 T / (243.04 + T))` hPa with T in deg C;
`Td = 243.04 g / (17.625 - g)` with `g = ln(e / 6.1094)`; from RH: `e = es(T) RH/100` (RH floored at
0.1 %); from specific humidity q and surface pressure p: `e = q p / (0.622 + 0.378 q)`.
Check against the model's own 2 m dew point (`out/check_dew_method_summary.csv`):

{{CHECK_DEW}}

Nearest **land** grid point (`out/gefs_grid_points.csv`): among the grid points around the site the
closest one flagged land is used (great-circle distance).  Land flags: 0.5 deg = `LAND >= 0.5`
(operational v12 `pgrb2bp5`); 0.25 deg and 1.0 deg products carry no LAND field, so the bitmap of
`SOILW` (defined on land points only) is used as the mask.  The reforecast and the operational v12
products share grid and orography (max difference 0.16 m), so one mask serves both.

{{GRID_TABLE}}

### `out/era5_site_hourly.parquet` ({{ERA5_ROWS}} rows)

`site`, `time_utc` (hour, UTC), `temperature_2m` and `dew_point_2m` (deg C), `relative_humidity_2m`
(%), `wind_speed_10m` (m/s), `wind_direction_10m` (deg), `cloud_cover` (%), `pressure_msl` (hPa),
`precipitation` (mm, sum of the preceding hour).  Values exactly as returned by the API.

### Other outputs

`out/sites.csv`, `out/gefs_grid_points.csv`, `out/era5_grid_points.csv`, `out/era5_coverage.csv`,
the check tables `out/check_*.csv`, and `out/INVENTORY.md`.

## 5. Checks (weather only)

### 5a. GEFS coverage (`out/check_gefs_coverage.csv`; one line per origin, all sites identical)

{{COVERAGE_TABLE}}

### 5b. GEFS vs ERA5 2 m temperature (`out/check_gefs_vs_era5.csv`), pooled over the origins of a site

r = Pearson correlation, MAD = mean absolute difference (deg C).  Bins: 0-24 h; day 5 = leads
97-120 h; day 10 = 217-240 h; day 15 = 337-360 h.  The samples are tiny ({{N_RANGE}} values per cell)
and the correlations mostly reflect the seasonal contrast between origins; the purpose is to catch
unit, time-shift and grid errors, not to measure skill.

{{CHECK_GEFS_ERA5}}

Lag scan on leads <= 72 h (`out/check_gefs_vs_era5_lagscan.csv`): the ERA5 shift that minimises the
MAD is {{LAG_SUMMARY}}.  A 3-hour shift is worse for every series, so the time axes agree to within
the resolution of this test (the forecasts are 3- or 6-hourly).

Like-for-like comparison of sources and members (`out/check_gefs_source_member_comparison.csv`):

{{CHECK_SOURCES}}

### 5c. ERA5 vs BDG2 `weather.csv`, 2016 (`out/check_era5_vs_bdg2_weather_2016.csv`)

ERA5 shifted to local standard time (UTC + standard offset) against `airTemperature` /
`dewTemperature`.  `best lag` = shift (h) of the ERA5 series that minimises the MAD.

{{CHECK_BDG2}}

{{BDG2_LAG_SUMMARY}}  `Wolf_metadata_asis` is the uncorrected metadata coordinate.

## 6. Caveats

1. **Reforecast is not the forecast that was issued in 2017.**  `reforecast_v12` is a homogeneous
   retrospective run of the model version that became operational in September 2020, started from
   the GEFSv12 reanalysis.  It uses only information available at the init time, but with a better
   model and analysis than the 2017 operational system, so it is an optimistic stand-in.  The real
   2017 operational control run is included for the three origins that exist in the archive
   (`source = operational`, 1.0 deg, 6-hourly) so both can be compared; for the 2017-01-01 origin only
   the reforecast exists.
2. **No ensemble mean for the 2017 origins.**  The reforecast has 5 members (c00, p01-p04) and the
   2017 operational archive 21, without a mean product; building a mean needs the extra downloads
   listed in the size table.  The `mean` rows exist for the v12 operational runs only.
3. **Resolution and step change inside a run**: 0.25 deg / 3-hourly to 240 h, then 0.5 deg / 6-hourly
   (v12 reforecast and operational); the grid point, its distance and its elevation change at that
   seam.  The 2017 operational runs are 1.0 deg / 6-hourly throughout.  The reforecast starts at
   lead 3 h.  Nothing was interpolated in time or space.
4. **Dew point is derived differently by source** (see `dew_method`); for the `mean` member beyond
   240 h it is computed from the ensemble-mean T and ensemble-mean RH, which is not the mean of the
   members' dew points.
5. **Grid-point representativeness**: values are raw model grid-point values at the model orography
   (no elevation or bias correction).  The grid elevation differs from the site notably at Drammen
   and Oslo ({{NORWAY_ELEV}}).  At Lamb (Cardiff) the nearest grid point is sea at 0.25 and 0.5 deg, so
   the land point used is 28 km / 48 km away (0.25 deg: on the Somerset side of the Bristol Channel); at
   Wolf the 1.0 deg land point is 63 km away.
6. **ERA5 via Open-Meteo is not raw ERA5**: nearest land cell + elevation adjustment of temperature
   (Open-Meteo defaults), values rounded by the API.  ERA5 is a reanalysis: it must not be used as
   ex-ante information after the origin; for climatology use only years before the origin.
7. **Sites**: see section 2 (three sites without coordinate, Eagle proposed, Peacock uncertain, Wolf
   corrected).
8. The long-lead GEFS-minus-ERA5 differences in 5b come from 3-5 forecasts per site and are not a
   bias estimate.

## 7. Licence and attribution

* **NOAA GEFS** (operational archive and GEFSv12 reforecast): NOAA open data distributed through the
  NOAA Open Data Dissemination program on AWS (`https://registry.opendata.aws/noaa-gefs/`,
  `https://registry.opendata.aws/noaa-gefs-reforecast/`); no restrictions on use.  Suggested
  attribution: "NOAA Global Ensemble Forecast System (GEFS) data were obtained from the NOAA Open
  Data Dissemination program on Amazon Web Services."  Reference papers to check before citing:
  Zhou et al. 2022 (GEFSv12, Weather and Forecasting), Guan et al. 2022 (GEFSv12 reforecast, Monthly
  Weather Review), Hamill et al. 2022 (GEFSv12 reanalysis, Monthly Weather Review).
* **ERA5 via Open-Meteo**: API data under CC BY 4.0; required attribution "Weather data by
  Open-Meteo.com" with a link to `https://open-meteo.com/`.  Citation given by Open-Meteo:
  Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo.
  doi:10.5281/ZENODO.7970649.  ERA5 itself: Hersbach et al. (2020), Q. J. R. Meteorol. Soc. 146,
  1999-2049, and the Copernicus Climate Change Service ERA5 dataset; outputs contain modified
  Copernicus Climate Change Service information (check the current wording on Open-Meteo's licence
  page and in the Copernicus licence before publication).
* **BDG2** coordinates and weather (checks only): Miller et al. (2020), Scientific Data 7, 368,
  doi:10.1038/s41597-020-00712-x.

## 8. File inventory

{{INVENTORY}}

## 9. Reproduce

Windows 10, Git Bash, base Python 3.12 (pandas, requests).  `-I` (isolated mode) is used because
`raw/` holds untrusted downloads; `-X utf8` replaces `PYTHONIOENCODING`.

```bash
cd "<...>/enb_revision_r1/T1B_exante_weather"
python -m venv .venv-grib
.venv-grib/Scripts/python.exe -m pip install -r scripts/requirements-venv-grib.txt   # eccodes 2.50.1 wheel bundles the library

python -I -X utf8 scripts/00_make_sites.py
python -I -X utf8 scripts/10_fetch_era5_openmeteo.py --max-daily-weight 9100   # resumable; repeat on later days until it prints "done"
python -I -X utf8 scripts/20_gefs_fetch.py plan
python -I -X utf8 scripts/20_gefs_fetch.py fetch --groups static reforecast_c00_core op2017_c00 opv12_c00 opv12_avg
python -I -X utf8 scripts/20_gefs_fetch.py plan-dewcheck
python -I -X utf8 scripts/20_gefs_fetch.py fetch --groups dewcheck
.venv-grib/Scripts/python.exe -I -X utf8 scripts/30_extract_gefs.py
.venv-grib/Scripts/python.exe -I -X utf8 scripts/35_check_dew_method.py
.venv-grib/Scripts/python.exe -I -X utf8 scripts/40_build_era5_parquet.py
.venv-grib/Scripts/python.exe -I -X utf8 scripts/50_checks.py
python -I -X utf8 scripts/60_inventory.py
python -I -X utf8 scripts/70_render_readme.py
```

GRIB decoding uses the ecCodes Python API directly (`cfgrib`/`xarray` are installed in the venv but
not needed).  Logs of this run are in `logs/`.
