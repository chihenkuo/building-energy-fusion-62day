# T1-B. Weather information that was really available at the forecast origin (ex-ante weather)

Registered 2026-12-20 (UTC+8) before any ex-ante weather series was built and before any forecast under it existed.
Reviewer 2, first point: the main results condition on the observed weather of the forecast window.

## Hypothesis
If the weather of the forecast window is replaced by what a forecaster had at the origin (a numerical forecast for
about two weeks, climatology afterwards), then the advantage of the weather-driven experts shrinks in the later part
of the horizon but does not vanish, and the fixed fusions still improve on LightGBM, because day-to-day weather is not
predictable beyond about two weeks while the seasonal course is carried by climatology and the calendar.

## Ex-ante scenario X (fixed)
1. Numerical forecast: NOAA GEFS control member, run initialised at 00 UTC on the calendar day before the origin
   (available everywhere before local midnight). Operational archive where it exists; for the origin 2017-01-01 the
   run of 2016-12-31 is not in the public archive and the GEFS v12 reforecast of the same initial time is used
   (declared exception; at the three 2017 origins where both exist the two sources are compared in a table).
2. Air temperature and dew point at the grid point nearest to the site are interpolated linearly to hourly values and
   moved to the local standard clock. A constant offset, the mean of (station minus GEFS) over the forecast hours that
   are valid before the origin, is added (pre-origin observations only).
3. Climatology: ERA5 hourly means of 1991-2020 by day of year and hour (circular 15-day smoothing), on the local
   standard clock, plus the mean of (station minus ERA5) by hour of day over the last 365 days before the origin.
4. Composition by lead time: days 0-10 forecast; days 10-16 linear transition from forecast to climatology; after day
   16 climatology.
5. The other covariates of the BDG2 recipe (cloud cover, precipitation, pressure, wind) keep the 28-day diurnal proxy.
   A site without published coordinates keeps the 28-day proxy for all variables; results are also given for the
   sites with coordinates only. Missing scenario values are treated as in the frozen recipes.
6. COFACTOR and Oslo use air temperature only, as in their frozen recipe.

## Forecasts under scenario X
No model is refitted. L and H: saved models (all seeds) applied to the covariates of scenario X. S: unchanged
(history only). C and T: zero-shot inference with the scenario-X covariates. W (TOWT): scenario-X temperature.
Fusions and guards as registered elsewhere.

## Read-outs
RMSLE (four-origin mean and January) of every expert and fusion under the three weather settings (observed, 28-day
proxy, ex-ante X), horizon bands, the paired contrasts of the T1-A family under X, and the quality of the weather
input itself (mean absolute temperature error by lead band for the proxy and for X).

## Evidence levels
Retrospective: BDG2 2017 and COFACTOR 2021. Prospective: C22, OSL and BNC, provided the scenario-X forecasts are in the
T1-A hash manifest before the scoring run.

## Amendment 2026-12-20 02:57 (UTC+8), after the weather files were delivered and before any scenario series was built
Reasons are data availability only (see `../T1B_exante_weather/README.md`); no energy value was involved.
- Climatology years: ERA5 could be downloaded for 2011-2020 at every site (free-tier limit of the API; 2021-2022 also
  for Drammen and Oslo). The climatology therefore uses the ERA5 years from 2011 up to the calendar year before the
  origin (2011-2016 for the 2017 origins; 2011-2020 for 2021; 2011-2021 for 2022), never a year at or after the origin.
- Transition: the GEFS run ends 16 days after its initial time, which is 14.7 to 15 days after the origin. The linear
  transition from forecast to climatology therefore runs from day 10 to day 14 (not 16); after day 14 climatology.
- Sites: the forecast part is used where the coordinate status in `sites.csv` is ok, corrected or proposed. Bobcat,
  Gator and Swan have no published coordinate and Peacock's metadata coordinate does not fit its weather series; these
  four sites keep the 28-day proxy for all variables (as registered for sites without coordinates).
- Member and source: control member; operational runs (GEFS v11 at 1 degree and 6 h for the 2017 origins, GEFS v12 at
  0.25 degree and 3 h for 2021-2022); reforecast v12 only for the origin 2017-01-01, as registered.
- Dew point of scenario X is limited to the air temperature of scenario X.

## Run log
- 2026-12-20 03:26 (UTC+8): the January BDG2 2017 run stores its weather tables with the metadata, not in the panel folder,
  so the first build of that scenario panel had no `weather.parquet` and the saved-model forecast stopped with a
  missing-file error. `exante.py` and `predict_cpu.py` now read the table from the metadata folder; the panel was
  rebuilt and its scenario array is identical to the first build (which TOWT had already used).

## Retrospective result, CPU experts (2026-12-20 03:58 UTC+8; BDG2 2017 and COFACTOR 2021, outcomes already seen)
Files: `outputs/exante_retro_summary.txt`, `outputs/exante_retro_rmsle.csv`, `outputs/exante_retro_contrasts.csv`,
`outputs/weather_quality_all.csv`. Chronos-2 and TimesFM 3.0 under scenario X still need the GPU, so E3, E4, L4, H4
and HA14 under X are not available yet.
- Weather input (mean absolute air-temperature error, deg C, lead bands 1-7 / 8-14 / 15-28 / 29-62 days):
  BDG2 2017 sites with a forecast: X 2.5 / 3.4 / 3.4 / 3.3, 28-day proxy 3.6 / 4.2 / 4.6 / 6.5;
  COFACTOR 2021: X 2.3 / 2.4 / 3.2 / 3.3, proxy 3.3 / 4.3 / 5.4 / 6.7.
- RMSLE, four-origin mean, observed / X / proxy:
  BDG2 2017: L 1.1188 / 1.1583 / 1.2531 (X +3.5%, proxy +12.0%); L+S 0.9899 / 1.0174 / 1.1110; W 1.0852 / 1.1116 / 1.1955.
  COFACTOR 2021: L 0.3452 / 0.3683 / 0.4407 (X +6.7%, proxy +27.7%); L+S 0.3554 / 0.3675 / 0.4422; W 0.3410 / 0.3593 / 0.5150.
- Paired contrast L+S vs L under X: BDG2 +12.2% [7.5, 16.4] (sign-flip p < 0.001); COFACTOR +0.2% [-12.9, 13.3].
  Under observed weather the same contrast is +11.5% [5.6, 16.7] and -3.0% [-20.5, 13.0].
- Reading: with the information that was really available at the origin, the weather-driven tree loses a few percent,
  not the 12 to 28 percent suggested by the 28-day persistence proxy of the submitted manuscript, and the gain of the
  foundation-free fusion on BDG2 is unchanged. The hypothesis is supported for the experts tested so far.
- Check after delivery of the final weather files: all 17 scenario panels rebuilt with the enlarged ERA5 table are
  identical to the stored ones (`outputs/verify_panels_vs_current_era5.csv`).
