# T1B ex-ante weather: archived GEFS forecasts + ERA5 history at the study sites

Weather-only data engineering for the building-energy forecasting study (62-day hourly forecasts
issued at fixed origins).  It provides what a forecaster could really have known at each forecast
origin: (a) the NOAA GEFS forecast issued before the origin and (b) ERA5 hourly history for
climatology and for checking.  No meter data was read or analysed; only `metadata.csv`
(coordinates, time zone, Kaggle id, building counts) and `weather.csv` of BDG2 were opened.

This file is rendered by `scripts/70_render_readme.py` from `scripts/README.template.md` and the
current outputs (rendered 2026-12-19 19:46 UTC).  Re-render after any rebuild.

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

| site | lat | lon | timezone | std_utc_offset_h | coordinate_status | site_id_kaggle | n_buildings |
|---|---|---|---|---|---|---|---|
| Bear | 37.871903 | -122.260729 | US/Pacific | -8 | ok | 4 | 92 |
| Bobcat |  |  | US/Mountain | -7 | missing | 10 | 36 |
| Bull | 30.267200 | -97.743100 | US/Central | -6 | ok | 9 | 124 |
| Cockatoo | 42.459837 | -76.485292 | US/Eastern | -5 | ok | 15 | 124 |
| Crow | 45.387600 | -75.696000 | US/Eastern | -5 | ok | 11 | 5 |
| Eagle | 40.350000 | -74.700000 | US/Eastern | -5 | proposed | 14 | 106 |
| Fox | 33.424425 | -111.928140 | US/Mountain | -7 | ok | 2 | 137 |
| Gator |  |  | US/Eastern | -5 | missing | 8 | 74 |
| Hog | 44.978782 | -93.255398 | US/Central | -6 | ok | 13 | 163 |
| Lamb | 51.497838 | -3.186246 | Europe/London | 0 | ok | 5 | 147 |
| Moose | 45.421500 | -75.697200 | US/Eastern | -5 | ok | 7 | 15 |
| Mouse | 51.521939 | -0.120069 | Europe/London | 0 | ok |  | 7 |
| Panther | 28.517689 | -81.379039 | US/Eastern | -5 | ok | 0 | 136 |
| Peacock | 40.350000 | -74.700000 | US/Eastern | -5 | uncertain | 6 | 47 |
| Rat | 38.903504 | -77.005349 | US/Eastern | -5 | ok | 3 | 305 |
| Robin | 51.518790 | -0.134556 | Europe/London | 0 | ok | 1 | 52 |
| Shrew | 51.499840 | -0.124663 | Europe/London | 0 | ok |  | 9 |
| Swan |  |  | US/Pacific | -8 | missing |  | 21 |
| Wolf | 53.349800 | -6.260300 | Europe/Dublin | 0 | corrected | 12 | 36 |
| Drammen | 59.744000 | 10.204000 | Europe/Oslo | 1 | ok |  |  |
| Oslo | 59.913000 | 10.752000 | Europe/Oslo | 1 | ok |  |  |

`coordinate_source` and `notes` in the CSV give the full justification per site.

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

| group | fetched | files | n_msgs | MB | what |
|---|---|---|---|---|---|
| reforecast_c00_core | yes | 24 | 1248 | 687.5 |  |
| static | yes | 8 | 11 | 2.1 |  |
| op2017_c00 | yes | 195 | 1554 | 95.1 |  |
| opv12_c00 | yes | 840 | 1680 | 865.7 |  |
| opv12_avg | yes | 840 | 1680 | 772.2 |  |
| reforecast_c00_optional (NOT fetched) | no |  |  | 1813.1 | pres_msl,tcdc_eatm,apcp_sfc,ugrd_hgt,vgrd_hgt whole files (u/v files also hold 100 m) |
| reforecast_p01-p04_core (NOT fetched; needed for a 5-member mean) | no |  |  | 2738.7 | tmp_2m,spfh_2m,pres_sfc for p01..p04 |
| opv12_c00_optional (NOT fetched) | no |  |  | 2681.0 | PRES sfc,U10,V10,APCP,TCDC,PRMSL: 0.25deg f000-f240 + 0.5deg f246-f384, c00 only |
| op2017_p01-p20 (NOT fetched; needed for a 21-member mean; ESTIMATE = 20 x c00) | no |  |  | 1902.4 | same messages as op2017_c00 for 20 perturbed members |

Fetched for the main table: 2.42 GB (plus the 47.8 MB `dewcheck` set, see 4). For a T2m+RH-only 21-member mean of the 2017 operational runs the estimate is about 0.4 GB.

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

**Completeness.** **INCOMPLETE: 59 of 72 site-blocks are present.**  The API counts weighted calls (`X-RateLimit-Cost` = days/14 x variables/10 = 208.7 per site-decade), so the full request (17 distinct coordinates x 1991-2022, about 11 400 weighted calls) exceeds the free daily limit of 10 000.  The download was paced and stopped on the client side (daily budget 9 100 weighted calls) rather than by hammering the API; the server answered 0 request(s) with HTTP 429 and 0 with another error.  Still to fetch: 12 requests, about 2505 weighted calls - re-run `scripts/10_fetch_era5_openmeteo.py` on a later day (it skips existing files), then scripts 40, 50, 60, 70.  Everything the checks need (2016-2017 for BDG2, 2021-2022 for Norway) is present.  Eagle shares its coordinate with another site and reuses that site's raw files (see `era5_download_alias` in `out/sites.csv`).

| site | 1991-2000 | 2001-2010 | 2011-2020 | 2021-2022 |
|---|---|---|---|---|
| Bear | yes | yes | yes | yes |
| Bull | yes | yes | yes | yes |
| Cockatoo | yes | yes | yes | yes |
| Crow | MISSING | yes | yes | yes |
| Drammen | yes | yes | yes | yes |
| Eagle | MISSING | yes | yes | yes |
| Fox | MISSING | yes | yes | yes |
| Hog | MISSING | yes | yes | yes |
| Lamb | MISSING | yes | yes | yes |
| Moose | MISSING | yes | yes | yes |
| Mouse | MISSING | yes | yes | yes |
| Oslo | yes | yes | yes | yes |
| Panther | MISSING | yes | yes | yes |
| Peacock | MISSING | yes | yes | yes |
| Rat | MISSING | yes | yes | yes |
| Robin | MISSING | yes | yes | yes |
| Shrew | MISSING | yes | yes | yes |
| Wolf | MISSING | yes | yes | yes |

Open-Meteo returns the ERA5 cell it selected and the elevation it used (`out/era5_grid_points.csv`).
By default (kept here) Open-Meteo adjusts temperature from the ERA5 cell height to the 90 m DEM
elevation of the requested coordinate, so the ERA5 series refers to the site elevation, while the
GEFS values refer to the model orography (`grid_elev_m`).

## 4. Outputs

### `out/gefs_site_forecasts.parquet` (11,666 rows)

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
temperature; the largest excess is 0.041 deg C (8 rows with dew point above air temperature).

Dew-point formulas (Magnus form, Alduchov & Eskridge 1996 coefficients, over liquid water;
`scripts/common.py`): `es(T) = 6.1094 exp(17.625 T / (243.04 + T))` hPa with T in deg C;
`Td = 243.04 g / (17.625 - g)` with `g = ln(e / 6.1094)`; from RH: `e = es(T) RH/100` (RH floored at
0.1 %); from specific humidity q and surface pressure p: `e = q p / (0.622 + 0.378 q)`.
Check against the model's own 2 m dew point (`out/check_dew_method_summary.csv`):

| grid | method | subset | n | mean_err | mad | p95_abs | max_abs |
|---|---|---|---|---|---|---|---|
| v12_0p25 | magnus_from_rh | all | 288 | 0.029 | 0.079 | 0.290 | 1.491 |
| v12_0p25 | magnus_from_rh | T2m>=0C | 255 | 0.010 | 0.067 | 0.271 | 1.491 |
| v12_0p25 | magnus_from_rh | T2m<0C | 33 | 0.173 | 0.175 | 0.745 | 1.235 |
| v12_0p50 | magnus_from_rh | all | 288 | 0.018 | 0.071 | 0.285 | 1.403 |
| v12_0p50 | magnus_from_rh | T2m>=0C | 252 | -0.002 | 0.058 | 0.218 | 0.995 |
| v12_0p50 | magnus_from_rh | T2m<0C | 36 | 0.162 | 0.165 | 0.700 | 1.403 |
| v12_0p50 | magnus_from_spfh_pres | all | 288 | 0.008 | 0.024 | 0.067 | 0.166 |
| v12_0p50 | magnus_from_spfh_pres | T2m>=0C | 252 | 0.011 | 0.024 | 0.066 | 0.166 |
| v12_0p50 | magnus_from_spfh_pres | T2m<0C | 36 | -0.016 | 0.021 | 0.070 | 0.090 |

(error = derived minus model dew point, deg C, at the sites' grid points, 8 runs x leads 24 h and 240 h)

Nearest **land** grid point (`out/gefs_grid_points.csv`): among the grid points around the site the
closest one flagged land is used (great-circle distance).  Land flags: 0.5 deg = `LAND >= 0.5`
(operational v12 `pgrb2bp5`); 0.25 deg and 1.0 deg products carry no LAND field, so the bitmap of
`SOILW` (defined on land points only) is used as the mask.  The reforecast and the operational v12
products share grid and orography (max difference 0.16 m), so one mask serves both.

| site | grid | grid_res_deg | grid_lat | grid_lon | grid_dist_km | nearest_point_is_land | dist_nearest_any_km | grid_elev_m |
|---|---|---|---|---|---|---|---|---|
| Bear | v12_0p25 | 0.25 | 37.75 | -122.25 | 13.59 | yes | 13.59 | 103 |
| Bear | v12_0p50 | 0.50 | 38.00 | -122.50 | 25.36 | yes | 25.36 | 64 |
| Bear | v11_1p00 | 1.00 | 38.00 | -122.00 | 26.94 | yes | 26.94 | 121 |
| Bull | v12_0p25 | 0.25 | 30.25 | -97.75 | 2.02 | yes | 2.02 | 218 |
| Bull | v12_0p50 | 0.50 | 30.50 | -97.50 | 34.84 | yes | 34.84 | 189 |
| Bull | v11_1p00 | 1.00 | 30.00 | -98.00 | 38.64 | yes | 38.64 | 260 |
| Cockatoo | v12_0p25 | 0.25 | 42.50 | -76.50 | 4.63 | yes | 4.63 | 380 |
| Cockatoo | v12_0p50 | 0.50 | 42.50 | -76.50 | 4.63 | yes | 4.63 | 380 |
| Cockatoo | v11_1p00 | 1.00 | 42.00 | -76.00 | 64.89 | yes | 64.89 | 389 |
| Crow | v12_0p25 | 0.25 | 45.50 | -75.75 | 13.19 | yes | 13.19 | 143 |
| Crow | v12_0p50 | 0.50 | 45.50 | -75.50 | 19.75 | yes | 19.75 | 122 |
| Crow | v11_1p00 | 1.00 | 45.00 | -76.00 | 49.24 | yes | 49.24 | 125 |
| Eagle | v12_0p25 | 0.25 | 40.25 | -74.75 | 11.90 | yes | 11.90 | 49 |
| Eagle | v12_0p50 | 0.50 | 40.50 | -74.50 | 23.77 | yes | 23.77 | 60 |
| Eagle | v11_1p00 | 1.00 | 40.00 | -75.00 | 46.52 | yes | 46.52 | 33 |
| Fox | v12_0p25 | 0.25 | 33.50 | -112.00 | 10.73 | yes | 10.73 | 423 |
| Fox | v12_0p50 | 0.50 | 33.50 | -112.00 | 10.73 | yes | 10.73 | 423 |
| Fox | v11_1p00 | 1.00 | 33.00 | -112.00 | 47.67 | yes | 47.67 | 448 |
| Hog | v12_0p25 | 0.25 | 45.00 | -93.25 | 2.40 | yes | 2.40 | 274 |
| Hog | v12_0p50 | 0.50 | 45.00 | -93.50 | 19.38 | yes | 19.38 | 280 |
| Hog | v11_1p00 | 1.00 | 45.00 | -93.00 | 20.22 | yes | 20.22 | 275 |
| Lamb | v12_0p25 | 0.25 | 51.25 | -3.25 | 27.91 | no | 4.42 | 106 |
| Lamb | v12_0p50 | 0.50 | 51.50 | -2.50 | 47.50 | no | 12.89 | 90 |
| Lamb | v11_1p00 | 1.00 | 51.00 | -3.00 | 56.85 | yes | 56.85 | 88 |
| Moose | v12_0p25 | 0.25 | 45.50 | -75.75 | 9.65 | yes | 9.65 | 143 |
| Moose | v12_0p50 | 0.50 | 45.50 | -75.50 | 17.68 | yes | 17.68 | 122 |
| Moose | v11_1p00 | 1.00 | 45.00 | -76.00 | 52.53 | yes | 52.53 | 125 |
| Mouse | v12_0p25 | 0.25 | 51.50 | 0.00 | 8.66 | yes | 8.66 | 66 |
| Mouse | v12_0p50 | 0.50 | 51.50 | 0.00 | 8.66 | yes | 8.66 | 66 |
| Mouse | v11_1p00 | 1.00 | 52.00 | 0.00 | 53.80 | yes | 53.80 | 80 |
| Panther | v12_0p25 | 0.25 | 28.50 | -81.50 | 11.98 | yes | 11.98 | 32 |
| Panther | v12_0p50 | 0.50 | 28.50 | -81.50 | 11.98 | yes | 11.98 | 32 |
| Panther | v11_1p00 | 1.00 | 29.00 | -81.00 | 65.13 | yes | 65.13 | 5 |
| Peacock | v12_0p25 | 0.25 | 40.25 | -74.75 | 11.90 | yes | 11.90 | 49 |
| Peacock | v12_0p50 | 0.50 | 40.50 | -74.50 | 23.77 | yes | 23.77 | 60 |
| Peacock | v11_1p00 | 1.00 | 40.00 | -75.00 | 46.52 | yes | 46.52 | 33 |
| Rat | v12_0p25 | 0.25 | 39.00 | -77.00 | 10.74 | yes | 10.74 | 81 |
| Rat | v12_0p50 | 0.50 | 39.00 | -77.00 | 10.74 | yes | 10.74 | 81 |
| Rat | v11_1p00 | 1.00 | 39.00 | -77.00 | 10.74 | yes | 10.74 | 80 |
| Robin | v12_0p25 | 0.25 | 51.50 | -0.25 | 8.26 | yes | 8.26 | 70 |
| Robin | v12_0p50 | 0.50 | 51.50 | 0.00 | 9.54 | yes | 9.54 | 66 |
| Robin | v11_1p00 | 1.00 | 52.00 | 0.00 | 54.30 | yes | 54.30 | 80 |
| Shrew | v12_0p25 | 0.25 | 51.50 | 0.00 | 8.63 | yes | 8.63 | 66 |
| Shrew | v12_0p50 | 0.50 | 51.50 | 0.00 | 8.63 | yes | 8.63 | 66 |
| Shrew | v11_1p00 | 1.00 | 51.00 | 0.00 | 56.25 | yes | 56.25 | 58 |
| Wolf | v12_0p25 | 0.25 | 53.25 | -6.25 | 11.12 | yes | 11.12 | 126 |
| Wolf | v12_0p50 | 0.50 | 53.50 | -6.50 | 23.05 | yes | 23.05 | 82 |
| Wolf | v11_1p00 | 1.00 | 53.00 | -7.00 | 62.80 | no | 42.59 | 140 |
| Drammen | v12_0p25 | 0.25 | 59.75 | 10.25 | 2.66 | yes | 2.66 | 228 |
| Drammen | v12_0p50 | 0.50 | 59.50 | 10.00 | 29.46 | yes | 29.46 | 232 |
| Oslo | v12_0p25 | 0.25 | 60.00 | 10.75 | 9.67 | yes | 9.67 | 263 |
| Oslo | v12_0p50 | 0.50 | 60.00 | 11.00 | 16.86 | yes | 16.86 | 243 |

`v12_0p25`/`v12_0p50`: reforecast and operational v12; `v11_1p00`: 2017 operational runs.

### `out/era5_site_hourly.parquet` (3,909,480 rows)

`site`, `time_utc` (hour, UTC), `temperature_2m` and `dew_point_2m` (deg C), `relative_humidity_2m`
(%), `wind_speed_10m` (m/s), `wind_direction_10m` (deg), `cloud_cover` (%), `pressure_msl` (hPa),
`precipitation` (mm, sum of the preceding hour).  Values exactly as returned by the API.

### Other outputs

`out/sites.csv`, `out/gefs_grid_points.csv`, `out/era5_grid_points.csv`, `out/era5_coverage.csv`,
the check tables `out/check_*.csv`, and `out/INVENTORY.md`.

## 5. Checks (weather only)

### 5a. GEFS coverage (`out/check_gefs_coverage.csv`; one line per origin, all sites identical)

| source | member | origin_local | init_time_utc | sites | leads | min_lead | max_lead | steps_3h | steps_6h | missing_t2m | missing_dew |
|---|---|---|---|---|---|---|---|---|---|---|---|
| operational | c00 | 2017-04-01 | 2017-03-31 00Z | 16 | 65 | 0 | 384 | 0 | 64 | 0 | 0 |
| operational | c00 | 2017-07-01 | 2017-06-30 00Z | 16 | 65 | 0 | 384 | 0 | 64 | 0 | 0 |
| operational | c00 | 2017-10-01 | 2017-09-30 00Z | 16 | 65 | 0 | 384 | 0 | 64 | 0 | 0 |
| operational | c00 | 2021-01-01 | 2020-12-31 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | c00 | 2021-04-01 | 2021-03-31 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | c00 | 2021-07-01 | 2021-06-30 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | c00 | 2021-10-01 | 2021-09-30 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | c00 | 2022-01-01 | 2021-12-31 00Z | 2 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | c00 | 2022-04-01 | 2022-03-31 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | c00 | 2022-07-01 | 2022-06-30 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | c00 | 2022-10-01 | 2022-09-30 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | mean | 2021-01-01 | 2020-12-31 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | mean | 2021-04-01 | 2021-03-31 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | mean | 2021-07-01 | 2021-06-30 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | mean | 2021-10-01 | 2021-09-30 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | mean | 2022-01-01 | 2021-12-31 00Z | 2 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | mean | 2022-04-01 | 2022-03-31 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | mean | 2022-07-01 | 2022-06-30 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| operational | mean | 2022-10-01 | 2022-09-30 00Z | 1 | 105 | 0 | 384 | 80 | 24 | 0 | 0 |
| reforecast_v12 | c00 | 2017-01-01 | 2016-12-31 00Z | 16 | 104 | 3 | 384 | 79 | 24 | 0 | 0 |
| reforecast_v12 | c00 | 2017-04-01 | 2017-03-31 00Z | 16 | 104 | 3 | 384 | 79 | 24 | 0 | 0 |
| reforecast_v12 | c00 | 2017-07-01 | 2017-06-30 00Z | 16 | 104 | 3 | 384 | 79 | 24 | 0 | 0 |
| reforecast_v12 | c00 | 2017-10-01 | 2017-09-30 00Z | 16 | 104 | 3 | 384 | 79 | 24 | 0 | 0 |

Total 130 site-origin-source-member series, 11,666 rows, 0 missing temperatures, 0 missing dew points.

### 5b. GEFS vs ERA5 2 m temperature (`out/check_gefs_vs_era5.csv`), pooled over the origins of a site

r = Pearson correlation, MAD = mean absolute difference (deg C).  Bins: 0-24 h; day 5 = leads
97-120 h; day 10 = 217-240 h; day 15 = 337-360 h.  The samples are tiny (12-45 values per cell)
and the correlations mostly reflect the seasonal contrast between origins; the purpose is to catch
unit, time-shift and grid errors, not to measure skill.

| site | source | member | r 0-24h | r day5 | r day10 | r day15 | MAD 0-24h | MAD day5 | MAD day10 | MAD day15 |
|---|---|---|---|---|---|---|---|---|---|---|
| Bear | operational | c00 | 0.83 | 0.90 | 0.91 | 0.86 | 2.91 | 3.53 | 4.61 | 3.05 |
| Bear | reforecast_v12 | c00 | 0.93 | 0.76 | 0.78 | 0.87 | 1.42 | 2.87 | 3.07 | 3.05 |
| Bull | operational | c00 | 0.98 | 0.97 | 0.95 | 0.81 | 1.63 | 1.41 | 2.01 | 5.97 |
| Bull | reforecast_v12 | c00 | 0.99 | 0.99 | 0.96 | 0.95 | 1.13 | 1.54 | 1.78 | 6.05 |
| Cockatoo | operational | c00 | 0.97 | 0.94 | 0.92 | 0.62 | 2.32 | 5.03 | 3.06 | 7.63 |
| Cockatoo | reforecast_v12 | c00 | 0.99 | 0.94 | 0.91 | 0.96 | 2.11 | 3.53 | 5.43 | 5.82 |
| Crow | operational | c00 | 0.99 | 0.99 | 0.91 | 0.70 | 1.45 | 1.11 | 2.35 | 6.82 |
| Crow | reforecast_v12 | c00 | 0.99 | 0.98 | 0.94 | 0.94 | 1.73 | 2.37 | 4.67 | 5.60 |
| Drammen | operational | c00 | 0.96 | 0.94 | 0.96 | 0.94 | 2.45 | 3.66 | 2.77 | 4.72 |
| Drammen | operational | mean | 0.97 | 0.98 | 0.96 | 0.95 | 2.48 | 2.45 | 3.56 | 3.85 |
| Eagle | operational | c00 | 0.98 | 0.91 | 0.93 | 0.43 | 1.76 | 3.53 | 2.82 | 6.52 |
| Eagle | reforecast_v12 | c00 | 0.99 | 0.94 | 0.96 | 0.94 | 0.83 | 1.94 | 3.26 | 5.11 |
| Fox | operational | c00 | 0.99 | 0.97 | 0.93 | 0.97 | 1.66 | 1.99 | 2.60 | 1.40 |
| Fox | reforecast_v12 | c00 | 0.97 | 0.98 | 0.94 | 0.92 | 2.00 | 1.89 | 3.56 | 2.90 |
| Hog | operational | c00 | 0.99 | 0.75 | 0.92 | 0.67 | 1.16 | 4.24 | 2.81 | 7.27 |
| Hog | reforecast_v12 | c00 | 0.99 | 0.99 | 0.97 | 0.89 | 1.66 | 1.67 | 2.31 | 4.61 |
| Lamb | operational | c00 | 0.94 | 0.91 | 0.94 | 0.63 | 1.04 | 1.67 | 2.67 | 4.46 |
| Lamb | reforecast_v12 | c00 | 0.98 | 0.94 | 0.84 | 0.68 | 1.27 | 1.92 | 4.38 | 4.80 |
| Moose | operational | c00 | 0.99 | 0.99 | 0.91 | 0.70 | 1.42 | 1.07 | 2.37 | 6.78 |
| Moose | reforecast_v12 | c00 | 0.99 | 0.98 | 0.94 | 0.94 | 1.65 | 2.29 | 4.62 | 5.55 |
| Mouse | operational | c00 | 0.93 | 0.94 | 0.78 | 0.78 | 1.16 | 2.43 | 4.98 | 4.99 |
| Mouse | reforecast_v12 | c00 | 0.98 | 0.97 | 0.87 | 0.77 | 1.17 | 1.53 | 3.85 | 3.64 |
| Oslo | operational | c00 | 0.99 | 0.98 | 0.84 | 0.92 | 2.02 | 1.92 | 3.72 | 6.02 |
| Oslo | operational | mean | 0.99 | 0.98 | 0.98 | 0.93 | 1.97 | 1.91 | 4.29 | 3.27 |
| Panther | operational | c00 | 0.90 | 0.85 | 0.90 | 0.82 | 0.97 | 1.15 | 2.04 | 1.75 |
| Panther | reforecast_v12 | c00 | 0.97 | 0.89 | 0.98 | 0.87 | 1.56 | 1.25 | 1.64 | 2.09 |
| Peacock | operational | c00 | 0.98 | 0.91 | 0.93 | 0.43 | 1.76 | 3.53 | 2.82 | 6.52 |
| Peacock | reforecast_v12 | c00 | 0.99 | 0.94 | 0.96 | 0.94 | 0.83 | 1.94 | 3.26 | 5.11 |
| Rat | operational | c00 | 0.96 | 0.89 | 0.90 | 0.63 | 2.37 | 3.97 | 4.21 | 7.50 |
| Rat | reforecast_v12 | c00 | 0.99 | 0.90 | 0.95 | 0.98 | 1.58 | 2.83 | 3.34 | 4.08 |
| Robin | operational | c00 | 0.93 | 0.94 | 0.79 | 0.77 | 1.14 | 2.42 | 5.05 | 4.95 |
| Robin | reforecast_v12 | c00 | 0.98 | 0.98 | 0.85 | 0.78 | 1.08 | 1.41 | 3.97 | 3.54 |
| Shrew | operational | c00 | 0.91 | 0.97 | 0.80 | 0.76 | 1.05 | 1.23 | 3.82 | 4.18 |
| Shrew | reforecast_v12 | c00 | 0.98 | 0.97 | 0.86 | 0.77 | 1.10 | 1.55 | 3.94 | 3.68 |
| Wolf | operational | c00 | 0.91 | 0.89 | 0.97 | 0.52 | 1.80 | 3.33 | 2.57 | 5.50 |
| Wolf | reforecast_v12 | c00 | 0.96 | 0.93 | 0.81 | 0.60 | 1.12 | 2.24 | 2.87 | 4.02 |

Lag scan on leads <= 72 h (`out/check_gefs_vs_era5_lagscan.csv`): the ERA5 shift that minimises the
MAD is -1 h for 7 series, 0 h for 20 series, +1 h for 9 series (largest MAD gain over shift 0: 0.26 deg C; a +-3 h shift raises the MAD by at least 0.20 deg C).  A 3-hour shift is worse for every series, so the time axes agree to within
the resolution of this test (the forecasts are 3- or 6-hourly).

Like-for-like comparison of sources and members (`out/check_gefs_source_member_comparison.csv`):

*2017 BDG2: reforecast_v12 c00 vs operational c00* (MAD in deg C; identical site/origin/lead samples)

| lead_bin | n | n_site_origins | mad_t_reforecast_vs_era5 | mad_t_operational_vs_era5 | mad_t_between | mean_t_a_minus_b | mad_dew_between |
|---|---|---|---|---|---|---|---|
| 000-024h | 168 | 42 | 1.36 | 1.47 | 1.46 | 0.28 | 1.31 |
| 030-120h | 672 | 42 | 1.63 | 2.02 | 1.80 | 0.49 | 1.75 |
| 126-240h | 840 | 42 | 2.58 | 2.77 | 2.76 | 0.24 | 3.06 |
| 246-384h | 1008 | 42 | 4.07 | 4.36 | 3.16 | 0.04 | 4.32 |

*2021-22 Norway: operational c00 vs ensemble mean* (MAD in deg C; identical site/origin/lead samples)

| lead_bin | n | n_site_origins | mad_t_between | mean_t_a_minus_b | mad_dew_between | mad_t_c00_vs_era5 | mad_t_mean_vs_era5 |
|---|---|---|---|---|---|---|---|
| 000-024h | 81 | 9 | 0.33 | 0.12 | 0.30 | 2.26 | 2.25 |
| 030-120h | 288 | 9 | 1.01 | 0.15 | 1.36 | 2.71 | 2.43 |
| 126-240h | 360 | 9 | 2.07 | 0.97 | 2.53 | 3.28 | 2.93 |
| 246-384h | 216 | 9 | 2.76 | -1.53 | 2.58 | 4.49 | 3.21 |

### 5c. ERA5 vs BDG2 `weather.csv`, 2016 (`out/check_era5_vs_bdg2_weather_2016.csv`)

ERA5 shifted to local standard time (UTC + standard offset) against `airTemperature` /
`dewTemperature`.  `best lag` = shift (h) of the ERA5 series that minimises the MAD.

| site | n hours | MAD T | bias T (ERA5-BDG2) | r T | MAD dew | best lag all | best lag DJF | best lag JJA |
|---|---|---|---|---|---|---|---|---|
| Bear | 8783 | 1.08 | -0.33 | 0.964 | 1.22 | 0 | 0 | 0 |
| Bobcat |  |  |  |  |  |  |  |  |
| Bull | 8775 | 0.84 | 0.03 | 0.990 | 1.16 | 0 | 0 | 0 |
| Cockatoo | 8455 | 1.44 | 1.09 | 0.989 | 1.16 | 0 | 0 | 0 |
| Crow | 8614 | 1.10 | -0.12 | 0.993 | 1.23 | -1 | -1 | -1 |
| Eagle | 8776 | 0.80 | 0.30 | 0.995 | 1.07 | 0 | 0 | 0 |
| Fox | 8782 | 1.26 | -0.76 | 0.989 | 1.96 | 0 | 0 | 0 |
| Gator |  |  |  |  |  |  |  |  |
| Hog | 8782 | 0.75 | -0.27 | 0.997 | 1.12 | 0 | 0 | 0 |
| Lamb | 8753 | 0.74 | 0.26 | 0.984 | 0.70 | 0 | 0 | 0 |
| Moose | 8614 | 1.10 | -0.22 | 0.993 | 1.19 | -1 | -1 | 0 |
| Mouse | 8762 | 0.74 | -0.53 | 0.991 | 0.75 | 0 | 0 | 0 |
| Panther | 8781 | 0.82 | -0.08 | 0.984 | 0.98 | 0 | 0 | 0 |
| Peacock | 8772 | 2.52 | -1.56 | 0.960 | 3.01 | 0 | -1 | 0 |
| Rat | 8776 | 1.13 | -0.61 | 0.991 | 1.13 | 0 | 0 | 0 |
| Robin | 8762 | 0.73 | -0.56 | 0.993 | 0.71 | 0 | 0 | 0 |
| Shrew | 8762 | 0.67 | -0.38 | 0.991 | 0.76 | 0 | 0 | 0 |
| Swan |  |  |  |  |  |  |  |  |
| Wolf | 8755 | 1.11 | 0.98 | 0.980 | 1.57 | 0 | 0 | 0 |
| Wolf_metadata_asis | 8755 | 3.40 | 0.27 | 0.760 | 3.37 | -1 | 1 | -2 |

Lag 0 minimises the MAD in winter and in summer at 13 of 16 sites; at the other 3 a 1-h shift improves the MAD by at most 0.05 deg C, i.e. `weather.csv` is consistent with local standard time (UTC + standard offset) all year, with no daylight-saving shift.  `Wolf_metadata_asis` is the uncorrected metadata coordinate.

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
   and Oslo (Drammen: GEFS 228 m at 0.25 deg / 232 m at 0.5 deg vs 10 m site elevation used by Open-Meteo; Oslo: GEFS 263 m at 0.25 deg / 243 m at 0.5 deg vs 20 m site elevation used by Open-Meteo).  At Lamb (Cardiff) the nearest grid point is sea at 0.25 and 0.5 deg, so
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

### out/

| file | bytes | sha256 |
|---|---:|---|
| out/check_bdg2_weather_vs_era5_cross_matrix.csv | 1819 | 6b95584a32f29bbee67957ca9f47c7b2c18c9858ad8b061e69b34081c3d349d9 |
| out/check_dew_method.csv | 58733 | 8a7c61f7bcf0d5864e376f81e014de893485695e74c8a33062da24db476d2be8 |
| out/check_dew_method_summary.csv | 589 | e9202e67dd902ed5b34f70c4a037d9978bc85f62c6e662311a63704911832704 |
| out/check_era5_vs_bdg2_weather_2016.csv | 2570 | 56a89ff2f1f1ee8421937bb9971d81ed50eb29ea9f40c6d5fd83a4815e4cfe6b |
| out/check_gefs_coverage.csv | 11915 | 6c20c9408de1e68b96d40c10cda296f946c89ad136a04dad5061d0378ee2b23e |
| out/check_gefs_source_member_comparison.csv | 903 | a80c5f088372bf798936ee174b6a792e12bf16f3c5c83bf63eea6c8cf0ea45fe |
| out/check_gefs_vs_era5.csv | 10729 | b8a319b4a97de1d254b82793b4f934af342e861a1d88df2f073ca68340c99933 |
| out/check_gefs_vs_era5_lagscan.csv | 1694 | 9eaa6058898667d7e486c197d0ea313db1d6b6001ef7bb40680ed63ed0981eb6 |
| out/era5_coverage.csv | 6694 | 33e5a0eee96448e342ae27d4f3fdca2c9a95719f23a33b0afb84ba0c7bae72f7 |
| out/era5_grid_points.csv | 6681 | c87bad0a3e941e434486e748d21f8721ea20fb705402569138d8d0f8903664b2 |
| out/era5_site_hourly.parquet | 55376011 | 93b446da3284f4e82af5cf8761069fc0bccbc5ac9f4337ebfccb67c5cfdc73c4 |
| out/gefs_grid_points.csv | 7965 | 28c73f0c40fa2a298c00c69dc79c82f802bbf5481b8b96c5ecf732cf20e3a4a0 |
| out/gefs_site_forecasts.parquet | 347778 | 745fb06c8a3644e9f75a72bdb461fc056029dfa041d3a7f3eee738b928a3a17f |
| out/sites.csv | 6072 | 5d3c5b57407c5d93ed5b0eacaeaeed598ffb85a43285b999e74e6a8a5f9d2a9c |

### raw/ (downloads; untrusted data, never executed)

| directory | files | bytes | MB |
|---|---:|---:|---:|
| raw/era5/ | 56 | 205020292 | 205.0 |
| raw/era5_coordcheck/ | 1 | 482638 | 0.5 |
| raw/gefs/reforecast_v12/ | 48 | 687551274 | 687.6 |
| raw/gefs/operational/ | 3750 | 1739499050 | 1739.5 |
| raw/gefs/static/ | 14 | 2169914 | 2.2 |
| raw/gefs/dewcheck/ | 96 | 48583503 | 48.6 |
| **total raw** | 3965 | 2683306671 | 2683.3 |

GRIB2 files: 1955 (2470.4 MB); .idx sidecars: 1953 (7.4 MB); ERA5 JSON: 56 files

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
