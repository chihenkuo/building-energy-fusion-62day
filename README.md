# Two-month building energy forecasting: registered validation protocol

Author: Chih-En Kuo, Institute of Data Science and Information Computing, National Chung Hsing University.

This repository accompanies the manuscript on 62-day hourly building energy forecasting with fixed-weight fusion of a
gradient-boosted tree model, a weekly profile and two time-series foundation models.

## Status (2026-12-23)

The study has three stages: development (ASHRAE GEPIII 2016, CU-BEMS 2019, COFACTOR 2020), temporal validation (BDG2 2017,
COFACTOR 2021) and prospective validation (the three data sets below). The history of this repository gives the order of the
prospective stage: protocol (20 December 2026, 08:11 +0800), amendment on the second workstation (16:35), hash manifest of
all 495 forecasts (21 December, 20:41), then the scores of the single scoring run (21:07).

| code | content | role |
|---|---|---|
| C22 | COFACTOR Drammen, origin 2022-01-01 (third year, 26 buildings) | later period |
| OSL | COFACTOR-SBHUB Oslo, four origins in 2022 (38 school buildings) | new building portfolio |
| BNC | Building Data Genome 2 buildings outside the GEPIII competition, four origins in 2017 (199 meters, 154 buildings, 13 sites) | new buildings and sites |

The registered files listed at the end were fixed before any target value of the forecast windows of these three data sets
was decoded. The history of a later origin contains the readings of the earlier windows, and no forecast uses a reading at
or after its own origin.

## Files

| folder | content | in the manuscript |
|---|---|---|
| `development/` | scripts of the development stage: tree, hurdle, neural and pretrained models, learned weighting rules | Sections 4.1 to 4.3, 5.2 |
| `deep_models/` | three seeds of all trainable models, equal tuning budget for four deep models and LightGBM, scores; `tables/tab_deep.tex` and `tables/tab_grid.tex` list every model and every tuning configuration | Section 3.5, Fig. 2, Table 4 |
| `temporal_validation/` | frozen release of 10 October 2026, dated timeline, hash manifest of the 96 forecasts, scorer, scores, energy diagnostics | Sections 3.7, 4.4, 4.7, Tables 6, 7, Figs. 5, 7, 8 |
| `prospective_validation/` | `PROTOCOL.md` with dated amendments, seals and hash manifests, runners, scoring script, `results/` | Sections 3.7, 4.5, Table 9, Fig. 9 |
| `scores_by_origin/` | RMSLE of every method at each of the 17 validation origins under the three weather settings | Section 5.3, Fig. 9 |
| `horizon_rule/` | selection of the horizon-aware rule HA14 on development data | Section 3.3 |
| `exante_weather/` | ex-ante weather setting (archived GEFS forecast, then ERA5 climatology), scores of both validation years in all settings | Sections 3.4, 4.6, Fig. 6 |
| `towt/` | time-of-week-and-temperature baseline, native-unit and guarded fusions | Sections 3.2, 5.5, Table 11 |
| `revision_analyses/`, `sign_flip_test/`, `seeds_bdg2_2017/`, `rule_choice/` | hurdle ablation, exposure strata, sign-flip test, seeds of the tree experts, comparison of the two weightings by origin | Tables 7, 8, 10, Sections 5.2 to 5.4 |
| `hyperparameters_and_costs/` | settings and run times read from the run records | Tables 3, 12, Section 5.6 |
| `figures/`, `tables/` | figure scripts, plotted data, table scripts and the tables as printed; `data_development/` holds the scores of the development stage | all |
| `second_workstation/` | runner used for the foundation-model forecasts and the deep models | Sections 3.5, 4.5 |

The scripts keep the paths of the workstation on which they ran and document the computations; they need the original data
and are not a packaged library. Results per stream that exceed 3 MB are not stored here.

## Dated steps

Times are local (UTC+8) and are taken from machine-stamped records.

| date and time | step |
|---|---|
| 10 Oct 2026, 16:31 | temporal validation: release frozen (six methods, fusion weights, eight origins, scorer, 20 contrasts) |
| 11 Oct 2026, 01:26-01:27 | all 96 forecasts (48 observed weather, 48 proxy weather) written and hashed |
| 11 Oct 2026, 01:40 | 48 observed-weather forecasts scored, 20 pre-specified contrasts computed |
| 12 Oct 2026 | post hoc analyses (contrasts among E4, E3 and L, proxy scores, strata, Guideline 14) |
| 20-23 Dec 2026 | further post hoc analyses (ablation, additional seeds, ex-ante weather, native-unit rules) |
| 20 Dec 2026, 01:50-03:14 | prospective validation: forecasts of the tree, hurdle and TOWT experts written for the three weather settings and hashed at 02:54 and 03:14 |
| 20 Dec 2026, 01:53 | protocol sealed with its hash; no reading of a forecast window decoded |
| 20 Dec 2026, 01:54-16:34 | dated amendments, all before scoring: fallback of the hurdle model, native-unit and guarded rules, ex-ante weather setting, second workstation |
| 20 Dec 2026, 22:52-23:23 | foundation-model forecasts written on a second workstation; their hashes logged on arrival |
| 21 Dec 2026, 20:38-20:41 | fused forecasts assembled; hash manifest of all 495 forecasts sealed and committed |
| 21 Dec 2026, 20:41-20:45 | targets read and all forecasts scored, once |

## Model versions

`amazon/chronos-2` at revision `29ec3766d36d6f73f0696f85560a422f50e8498c`, `google/timesfm-3.0-pytorch` at revision
`43046b85ec22d584a13f8098c2ed39c889e129c2`, LightGBM 4.7, NeuralForecast 3.3, Time-Series-Library commit `4e938a17`.

No data are stored here. The data sets are public and are cited in the manuscript.

## Licence

The code, protocols and result files of this repository are released under the MIT License (`LICENSE`). Two reference files
in `development/stage3/category_storage_diagnostic_v1/` are unmodified copies from other projects under the same licence:
`lightgbm_2_3_1_basic.py` from LightGBM 2.3.1, Copyright (c) Microsoft Corporation, and `source_04_predict_lgb_meter.py`
from the published solutions of the GEPIII competition, Copyright (c) 2020 Building and Urban Data Science (BUDS) Group.
The scripts in `development/stage3/rank1_*` follow the first-ranked of these solutions. The data sets keep the terms of
their providers.

## SHA-256 of the registered files

The hashes are those of the first registration (commit 64ee888, 20 December 2026, 08:11 +0800). `PROTOCOL.md` and
`runner_hash_log.csv` were extended by the amendment of the same day (commit c1a68b8, 16:35), and `AMENDMENTS.md` gives
their hashes after it. All other files in the table are unchanged since the registration.

| file | sha256 |
|---|---|
| `exante_weather/CHANGES.md` | `24ccde78b7c0d30da8304ddea1b01de8f4ebbfe02224ef21bcca3d843d3cd7dc` |
| `exante_weather/exante.py` | `5260923a990edc96c5ec906105bb45042783a5b188e46912d327139309bb4e57` |
| `exante_weather/predict_cpu.py` | `8b51935a7a7d9047387e19b1721545d519bf05a4bbaffad3251ec5a37ca2dc40` |
| `horizon_rule/CHANGES.md` | `0699cde4ecce6daf72c450961ad77842a8b2874227326f1cc2a079d6d72904ee` |
| `horizon_rule/select_ha_dev.py` | `61f66f3e0fd8be82692a8d5eb32b3b4d75eea402b8aa96790b56753378ec79fc` |
| `prospective_validation/CHANGES.md` | `e1574be4a82efa73649ee17ed65c23f501dde56907f3cf1577cbea77eb6660d9` |
| `prospective_validation/PROTOCOL.md` | `eefedc71b2b368050c78004e8188d905d41c370fa3ce683667d1a31d6ec5af57` |
| `prospective_validation/bnc_runner.py` | `a1364b0eaa8f4cde3fad5bc47baa98503b94bed9382d5264960c997d368cb5bd` |
| `prospective_validation/cpu_expert_hash_manifest.csv` | `ab6512b88549c1127623812c737430f63487498d2ab7698df9a5ac852ff7b825` |
| `prospective_validation/cpu_expert_hash_manifest_v2_with_exante.csv` | `3c9e2733651e947c417e06f431c9a239ab9033dc74e0d081fbd66559390d2f6a` |
| `prospective_validation/cpu_expert_hash_seal.json` | `9a99752b74d56138ed8164f2defd4c11adc18a3b6b0d1e5d8bf15cf4b4b0f796` |
| `prospective_validation/cpu_expert_hash_seal_v2_with_exante.json` | `400dde9a51112c3f494d751221e1c2155f43c020adb9f0cb8212fd4fbd93937f` |
| `prospective_validation/hash_cpu_experts.py` | `fc31bc4dc9c816be38a470f5317514dc0f15667499234e2e9ea939ec31bd8557` |
| `prospective_validation/portfolio_runner.py` | `2c41fdb9030b8298ffbfaa32a13537bf108f6a8eb14fb362a9372bdaddc9554b` |
| `prospective_validation/protocol_seal.json` | `80df62b590fb164af86d47fa3abceb17960cf4128550be298dbc1e5ac0c9bdc0` |
| `prospective_validation/runner_hash_log.csv` | `3122f1e5ac8b8ef7b7b2c1fa1a7a6f379bcb0e2d158bfa957642599843f0b3c4` |
| `prospective_validation/score_t1a.py` | `66628aa2b780866605becd10fffb55591713a5a041d3a964ef5a221c228e4632` |
| `prospective_validation/summarize_t1a.py` | `1f87d758611c8df6eaef81efdf72821bf785852e185fb3366c6a16273ebd067e` |
| `towt/CHANGES.md` | `a36f46d0ded8e18a37e177dfce8e105f2b02d22160e2204f4921226fb4b29ac0` |
| `towt/run_towt.py` | `d5c3938b92cad2b5e3b20155523c6db1965cc01344090826b0d6f84011599a4a` |
| `towt/towt.py` | `2e30a47d12a66cf515f4f9fac79558739d1d07aa9c19f201e22d48a0f59c6edb` |
