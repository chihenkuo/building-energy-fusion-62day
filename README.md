# Two-month building energy forecasting: registered validation protocol

Author: Chih-En Kuo, Institute of Data Science and Information Computing, National Chung Hsing University.

This repository accompanies the manuscript on 62-day hourly building energy forecasting with fixed-weight fusion of a
gradient-boosted tree model, a weekly profile and two time-series foundation models.

## Status (2026-12-20 08:11 +0800)

Registration commit. The files below were fixed **before** any target value of the forecast windows of the three new
data sets was decoded. Forecasts of the CPU experts are already hashed; the foundation-model forecasts, the fused
forecasts, their hash manifest and the scores will be added in later commits, in that order.

| data set | content | role |
|---|---|---|
| C22 | COFACTOR Drammen, origin 2022-01-01 (third year, 26 buildings) | later period |
| OSL | COFACTOR-SBHUB Oslo, four origins in 2022 (38 school buildings) | new building portfolio |
| BNC | Building Data Genome 2 buildings outside the GEPIII competition, four origins in 2017 (199 meters, 154 buildings, 13 sites) | unseen buildings and sites |

## Files

| folder | content |
|---|---|
| `prospective_validation/` | `PROTOCOL.md` with dated amendments, seal and hash logs, the two runners, the sealing and scoring script, the summary script, hashes of the CPU expert forecasts |
| `horizon_rule/` | registration and development-data selection of the horizon-aware fixed rule (HA14) |
| `exante_weather/` | registration and builder of the ex-ante weather setting (archived GEFS forecast, then climatology) |
| `towt/` | registration and implementation of the time-of-week-and-temperature baseline and the native-unit fusions |

No data are stored here. The data sets are public and are cited in the manuscript.

## SHA-256 of the registered files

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
