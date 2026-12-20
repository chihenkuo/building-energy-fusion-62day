# T1-A. Prospective test of the frozen fusion method on data that were never used (protocol)

Manuscript ENB-D-26-09157, revision 1. Written 2026-12-20 (UTC+8) before any forecast-window target of the three
data sets below was decoded. The SHA-256 of this file and the time of sealing are recorded in `protocol_seal.json`.
Later amendments are appended at the end with a date and are allowed only before the single scoring run.

## 1. Purpose and hypothesis
Reviewer 1 (comment 1) and Reviewer 2 ask for evidence beyond a later year of the portfolios that were used to develop
the method. Hypothesis: if the frozen method is applied unchanged to buildings and years that were never read, the
fixed fusions still reduce the 62-day error of the direct LightGBM model, because the gain comes from combining a
weather-driven model with history-driven models and not from tuning to particular meters.

## 2. What had been read when this protocol was sealed
- BDG2 (downloaded 2026-12-20, CC BY-SA 4.0): `metadata.csv`, the header rows and timestamp columns of the four raw
  meter files, and `weather.csv`. No meter reading of a non-competition building has been decoded.
- COFACTOR Drammen: energy up to 2021-12-31 (2021 was the temporal-validation year of the submitted manuscript).
  Timestamps of 2022 were read to count complete windows; no 2022 energy value has been decoded.
- COFACTOR-SBHUB Oslo (downloaded 2026-12-20, CC BY 4.0, doi 10.60609/czgf-5e46): README, file headers, metadata
  blocks, timestamps and non-null counts. No energy value has been decoded. The archive of plots was not downloaded.

## 3. Data sets, rosters and origins (all rules use metadata and timestamps only)
| Code | Data | Roster rule | Origins (62 days each) | History |
|---|---|---|---|---|
| C22 | COFACTOR Drammen, third year | buildings whose file has all 1,488 timestamps of the window (26 of 45); the pooled tree is trained on the history of all 45 | 2022-01-01 | from 2018-01-01 |
| OSL | Oslo schools (new portfolio, new city) | first timestamp <= 2021-01-01 00:00 and last timestamp >= 2022-12-01 23:00 (expected 38 of 48); target = `ElImp` in kWh; weather = `Tout` of the same file | 2022-01-01, 04-01, 07-01, 10-01 | from 2019-01-01 |
| BNC | BDG2 buildings that are not in the GEPIII competition data | every electricity, chilled-water, steam and hot-water column of the raw BDG2 meter files whose building has no `building_id_kaggle` (expected 199 meters in 156 buildings at 13 sites; Mouse, Shrew and Swan are sites that the competition data do not contain) | 2017-01-01, 04-01, 07-01, 10-01 | from 2016-01-01 |

Later origins are prequential: the history of an origin may contain the outcomes of earlier windows, and the forecasts
of every origin are produced from the panel of that origin only.

## 4. Method (frozen; no choice is made on these data)
- C22 and OSL use the COFACTOR 2021 recipe without change (`portfolio_runner.py`; replay of the sealed 2021 forecasts
  is bit-identical, see `cofactor/logs/replay2021_check.txt`). BNC uses the BDG2 2017 recipe (67 calendar, weather and
  building covariates; one LightGBM per meter type; identifiers of the new buildings and sites are new categories).
- Experts: L (LightGBM, 127 leaves, early stopping on the last 672 h of history, then refit on all history),
  S (weekly profile of the last 28 days), C (Chronos-2, zero-shot), T (TimesFM 3.0, zero-shot), H (hurdle model).
  L and H are averaged over seeds 20261009, 20261010 and 20261011 in all three data sets. For BNC this is a declared
  difference from the single-seed BDG2 2017 run; the forecast of each seed is stored.
- Fusions (log space): L+S = (L+S)/2; E3 = (L+S+C)/3; E4 = (L+S+C+T)/4; L4 = L/2 + E4/2; H4 = H/2 + E4/2;
  HA14 = a(h) L + (1 - a(h)) (S+C+T)/3 with a(h) = 0.25 + 0.375 min(1, h/336), h = 0..1487 (constant selected on the
  development data only, see `../H_horizon_rule/CHANGES.md`).
- Weather settings: observed weather of the forecast window (main reading, as in the manuscript) and the 28-day diurnal
  proxy built from pre-origin weather only. Ex-ante weather scenarios or further expert arms (experiments T1-B, T1-C)
  count as prospective only if their forecasts enter the hash manifest before the scoring run.
- Streams with fewer than 168 observed hours in the last 28 days receive the fallback fixed in each recipe.
- Negative or non-numeric readings are treated as missing, in the history and in the targets.

## 5. Sealing and scoring
1. All forecast files of all origins are written and their SHA-256 values are listed in `forecast_hash_manifest.csv`.
2. Only then does `score_t1a.py` (written and hashed before step 1 is complete) decode the targets, once.
3. Metric definitions are those of the submitted manuscript: pooled RMSLE per origin on log1p targets (rounding order
   of each recipe), equal-origin mean; paired cluster percentile bootstrap, 10,000 draws, seed 20261010, the same
   cluster sample in both models and all origins; Bonferroni tail allocation within the family below.
   Clusters: buildings (C22, OSL); sites (BNC), with building clusters as a sensitivity analysis because 13 sites
   are few. An exact sign-flip test over clusters is reported as a second sensitivity analysis.
4. Contrast family (9 per data set, weather setting and endpoint): E4 vs L, E3 vs L, L+S vs L, L4 vs L, HA14 vs L,
   HA14 vs E4, HA14 vs L4, H4 vs L4, E4 vs L+S.
5. Endpoints: primary = four-origin mean RMSLE under observed weather (January origin for C22). Secondary: January
   origin alone; proxy weather; horizon bands (days 1-7, 8-28, 29-62); stream-level NMBE, CV(RMSE) and the share of
   streams inside the ASHRAE Guideline 14 hourly limits; portfolio energy bias.
6. Strata fixed now for BNC: meter type; new sites (Mouse, Shrew, Swan) against sites present in the competition data;
   electricity at sites documented in public pretraining corpora (Rat, Hog, Fox, Bear) against other electricity.

## 6. Reading rule
The hypothesis counts as supported in a data set if the Bonferroni interval of E4 vs L (primary endpoint) excludes
zero, as direction-consistent if only the point estimate is positive, and as not supported otherwise. Every contrast
is reported whatever its sign. Nothing in the method is changed after scoring; any later analysis of these data is
labelled post hoc.

## Amendments
- 2026-12-20 01:54 (UTC+8), before any Oslo forecast: `portfolio_runner.py` corrected to read the archive digest from the
  key `downloaded_files` of the Oslo download receipt (the first version used a wrong key name and stopped before
  reading any data). No rule changed. Current runner hashes are appended to `runner_hash_log.csv` at every run.
- 2026-12-20 01:57 (UTC+8), before any BNC model was fitted and before any Oslo hurdle forecast was inspected: the frozen
  hurdle head stops when the pooled fitting data of a meter type contain a single occurrence class (no zero reading, or
  no positive reading). Declared fallback for that case: H is set equal to L for the streams of that meter type, so
  that H4 equals L4 there. The case is recorded in the run receipt. The hurdle model enters only the contrast H4 vs L4.
- 2026-12-20 01:58 (UTC+8), after the BNC roster and the January history panel were built, before any BNC model was
  fitted: the roster rule gives 199 meters in 154 buildings (not 156) at 13 sites. At the January origin 108 of the 199
  streams have at least 168 observed hours in the last 28 days of history; the others started reporting later. In the
  frozen recipe such streams receive the LightGBM forecast for every expert, so every fusion equals L there by
  construction. The primary endpoint keeps all roster streams, as declared. Added secondary stratum (fixed by history
  only): streams that are eligible at the origin, against fallback streams.
- 2026-12-20 02:01 (UTC+8), after the smoke test on the three BNC steam meters (January origin), before any target was
  read: on this very small pool the frozen hurdle head stopped at its own check "Serialized tree count differs"
  (the occurrence classifier ran out of admissible splits). The fallback H = L is therefore extended to every validity
  stop raised inside the frozen hurdle head; the message is stored in the receipt of the meter type. The same rule
  holds for C22 and OSL. No forecast or target had been inspected when this was written.
- 2026-12-20 02:06 (UTC+8): the assemble stage of `portfolio_runner.py` (not yet run for any data set) now also writes
  the HA14 forecast declared in section 4. CPU stages are unchanged.
- 2026-12-20 02:22 (UTC+8), before any foundation forecast existed and before any target was read: the four arms of
  experiment T1-C (registered in `../T1C_towt/CHANGES.md`: TOWT expert W and the native-unit fusions E4n, E5n, E3w) are
  written by the assemble stages and enter the hash manifest, so that they are evaluated prospectively. They form a
  separate family of four RMSLE contrasts (E5n vs E4, E4n vs E4, W vs L, E3w vs L+S); their main read-outs are the
  energy end points of section 5. The family of nine contrasts of T1-A is unchanged. Expected forecast files per
  weather setting and origin: 15 (C22, OSL) and 18 (BNC, including three seed-wise LightGBM forecasts).
- 2026-12-20 02:48 (UTC+8), before any foundation forecast existed and before any target was read: two guarded arms
  (E4g, E5g; cap at twice the largest hourly value of the last 8,760 h of history, see the addendum in
  `../T1C_towt/CHANGES.md`) are added to the assemble stages after the retrospective analysis of BDG2 2017 and COFACTOR
  2021 showed rare explosive foundation-model forecasts. The T1-C family now has six RMSLE contrasts. Expected forecast
  files per weather setting and origin: 17 (C22, OSL) and 20 (BNC).
- 2026-12-20 02:52 (UTC+8), correction of this list: the times of the seven amendments above were first typed by hand as
  estimates and did not match the system clock (the last one was even later than the clock). They have been replaced
  by times taken from the machine-stamped records: `runner_hash_log.csv` (01:54, 02:06, 02:22, 02:48) and the run logs
  in `logs/` (roster 01:57:52, January panel 01:58:12, steam smoke-test rerun 02:01:57). The order of events and the
  content of every amendment are unchanged. From here on, times are written by the system clock.
- 2026-12-20 03:09 (UTC+8), before any foundation forecast existed and before any target was read: the ex-ante weather
  scenario X of experiment T1-B (GEFS forecast, then climatology; registered and amended in `../T1B_scenario/CHANGES.md`)
  becomes a third weather setting of C22, OSL and BNC. Its LightGBM and hurdle forecasts come from the saved models
  (no refit; `../T1B_scenario/predict_cpu.py`, whose observed-weather replay is identical to the stored forecasts), the
  foundation models receive the scenario-X covariates, and the assemble stages write all three settings. Expected
  forecast files per origin: 51 (C22, OSL) and 60 (BNC). The contrast families are evaluated under each setting; the
  primary end point stays the observed-weather setting, and scenario X is the declared answer to the look-ahead concern.
- 2026-12-20 16:34 (UTC+8), before any foundation forecast existed and before any target was read: by decision of the author the
  foundation stage (Chronos-2 and TimesFM 3.0, zero-shot) of C22, OSL and BNC is executed on a second workstation
  with one GPU of at least 24 GB, because the GPU of this workstation is occupied. The local GPU queue was stopped
  while it was still waiting; it had produced no file. The second workstation receives a package that contains, for
  every data set, origin and weather setting, the six panel files that the frozen call reads (history before the
  origin, mask, calendar and weather covariates, row mapping, catalogue, manifest), the LightGBM forecasts that serve
  as fallback for ineligible streams (C22, OSL), the frozen code and the pinned model weights. It contains no raw
  data file, no target file of a forecast window and no scoring code; as declared in section 3, the history of a
  later origin contains the readings of earlier windows. The worker commands are those of the runners, issued in the
  same order (`../school_task_build/tools/school_runner.py`; the 126 job labels and indices were compared with the
  job lists of the runners and are identical). Software versions are pinned (torch 2.11.0+cu128, chronos-forecasting
  2.3.2, timesfm 3.0.2, Python 3.12); the GPU model may differ from the RTX 3090 named in the cost statements.
  SHA-256 of the package manifest (2,857 files): `46144b9b25dc93920bccd2332765fc1fe690701977f46543296c63b7d518443c`. On return the forecast files are checked against the
  manifest written on the second workstation and their hashes are logged at arrival
  (`../school_task_build/arrival_log.csv`); the assemble stages then run here, the hash manifest of all forecasts is
  sealed and committed, and only then are the targets decoded, once. The same package carries the scenario-X
  foundation forecasts of the retrospective sets (T1-B) and the deep-baseline chain (T2-4), which do not belong to
  this protocol.
  The copy of this file inside the package is the text as it stood before this amendment
  (sha256 eefedc71b2b368050c78004e8188d905d41c370fa3ce683667d1a31d6ec5af57, logged on 2026-12-20 03:10).
