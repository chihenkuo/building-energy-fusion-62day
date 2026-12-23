# CHANGES - T2-4 stage (b), LightGBM part: equal-budget grid L0..L7 (`lgb_grid/`)

Assembled 2026-12-20 09:37:11 +0800 by `assemble_changes.py` from `CHANGES_template.md` (time from the system clock; every number in
Section 5 and every number marked below as "from file" is inserted by script from the named file).

R = `research_20261009`. Everything written by this task is inside `R/enb_revision_r1/T2_4_deep_models/lgb_grid/`.
Nothing outside this folder was created, edited, moved or deleted (check: `verification/outside_folder_check.txt`).
CPU only: `CUDA_VISIBLE_DEVICES=-1`, 2 threads per fit process, at most 2 fit processes at a time (single-threaded
reader scripts - replay check, scorer test, self-tests - were run next to them).

**Status: prepared, not run.** `runs/` and `lgb_tuning_selection.csv` do not exist. No selection was made, no non-L0
configuration was scored, and no validation metric of a non-L0 configuration is printed anywhere in this document.
The only fits executed are the smoke / replay jobs of Section 5 (trees `smoke/` and `smoke_grid_admission/`).

## 1. What was built

| file | purpose |
|---|---|
| `lgb_grid.json` | machine-readable copy of the frozen half-fraction design L0..L7 (`../TUNING_PROPOSAL.md`, Section 4); `lgb_common.load_grid()` re-derives every configuration from the two levels and the generator D = ABC and refuses a file that differs |
| `lgb_common.py` | registry (paths, pins of the two original bindings, seeds, cap, patience, job-folder layout) and helpers; imports no ML package |
| `run_lgb_grid.py` | stages `selector` and `refit` for one (data set, origin, meter type) and one or more (configuration, seed) jobs; calls the original runners (Section 2) |
| `select_lgb_config.py` | phase B: per job the configuration with the smallest selector validation metric, ties to the lower ID; opens selector outputs only; never overwrites; prints the SHA-256 |
| `score_lgb_grid.py` | scores refit predictions on the development targets with the functions of `../score_deep.py`; refuses without the selection file and records its SHA-256 |
| `make_lgb_plan.py` | job lists: `lgb_plan_A.csv` (selectors), `lgb_plan_C.csv` (refits, needs the selection file) |
| `run_lgb_queue.sh` | serial / 2-parallel runner for phases A, B, C (`A`, `B`, `C`, `ALL`, or an explicit `PLAN`) |
| `check_replay.py` | compares every finished L0 job with the stored LGB127 fit (rounds, curve, model file, predictions) |
| `estimate_cost.py`, `cost_estimate.json` | time projection from the stored L0 timings and the smoke timings |
| `collect_stored_l0_facts.py`, `verification/stored_L0_facts.csv` | rows and rounds of the 24 stored LGB127 fits (read from their receipts) |
| `selftest_select.py`, `selftest_score_tables.py` | self-tests on synthetic (fabricated) inputs: selection rule and refusals; aggregation tables and the selection-consistency check |
| `write_verification_summary.py`, `verification/smoke_summary.md` | generator and generated tables of Section 5 |
| `assemble_changes.py`, `CHANGES_template.md` | generator and template of this file |
| `lgb_plan_A.csv`, `lgb_plan_A_summary.json` | the real phase-A plan (24 batches, 192 selector jobs); written, not run |
| `smoke/`, `smoke_grid_admission/` | outputs of the smoke / replay jobs; marked `SMOKE_NOT_A_RESULT.txt`; **not results** |
| `selftest/` | synthetic trees of the self-tests, marked `SYNTHETIC_NOT_A_RESULT.txt` |
| `smoke_superseded/` | first versions of test outputs that were regenerated after a script changed (kept for the record, see its `README.txt`) |
| `verification/`, `logs/` | check outputs and logs named in Sections 5 and 6 |

Job-folder layout (identical for `runs/` and the test trees):
`<root>/<dataset>/<origin>/meter<M>/<config>/selector_seed20261009/` and `.../refit_seed<S>/`, with `<dataset>` = `main`
(ASHRAE, meters 0-3) or `external` (CU-BEMS, meter 0 = AC, 1 = Light, 2 = Plug). Each folder holds the files written by
the original adapter (`fit_spec.json`, `model.txt`, `receipt.json`; selector: `training_curve.json`, ASHRAE also
`frozen_rounds.json`; CU-BEMS also the two row-id arrays), the predictions of a refit, and `lgb_grid_result.json`, which
is written last and is the completion marker.

- Selector result: `selected_rounds`, `evaluated_rounds`, `reached_cap`,
  `validation_rmsle_clipped_at_selected_round` (element `[rounds - 1]` of `valid_0 / rmsle_clipped` in the
  `training_curve.json` that the original adapter wrote; asserted to be the earliest minimum of that curve).
- Refit predictions, same schema and writer as the stored LGB127 forecasts: ASHRAE `predictions.parquet`
  (`original_row_id, building_id, meter, site_id, timestamp, prediction_log` float32, written by
  `storage_adapter.save_prediction`); CU-BEMS `predictions.csv.gz` (`row_id, prediction_log`, `%.17g`, written by
  `run_external.save_prediction`), one load type per file where the stored `seed<S>.csv.gz` holds all three.
- Every result records the parameters that the adapter passed to LightGBM (read back from `fit_spec.json`, asserted
  equal to frozen recipe + grid values), the parameters LightGBM itself wrote into `model.txt`, timings, peak memory,
  file hashes, the hashes of the wrapper and of the original modules, package versions.

Arguments of `run_lgb_grid.py` (full text in its docstring): `selector|refit --dataset main|external --origin
YYYY-MM-DD --meter M --config L0 [..]`, for `refit` also `--seed S [..]` (all combinations) and/or `--pair
CONFIG:SEED [..]`; `--root` (default `runs`), `--dry-run`, `--budget-seconds`. Exit codes 0 finished, 1 failed,
2 bad arguments, 3 a folder exists without completion marker (never re-run), 4 refit without a finished selector.

## 2. How the wrapper admits the grid parameters

No training logic is copied. The wrapper imports the original modules and changes only what parameter dictionary they
are given.

### ASHRAE (`R/stage3/forward_validation_runner/`)

1. `run_forward.load_admission` (l. 53-89) is called for the ORIGINAL root binding
   `root_execution_binding_v1.json` (sha256 `81d6aa7e...`, the `binding_sha256` of `runs/run_v1/run.json`). It runs
   `forward_core.bind_candidates` (l. 46-84), which checks the frozen roster against `protocol.json` via
   `fixed_parameters` (l. 26-33), and verifies the hash of every pinned source and input file.
2. `storage_adapter.load_prepared` (l. 119-159) loads the stored prepared matrices of the origin
   (`runs/run_v1/{first_seed,pilot_july}/<origin>/prepared/`); the manifest hash comes from
   `first_seed/completion_manifest.json`, which is itself pinned by `R/stage3/local_calendar_temperature/release_v1.json`.
   It only compares `release_sha256`, `audit_sha256` and the source pins of the binding (l. 125-126).
3. Per configuration a derived binding is made (`run_lgb_grid.py`, `MainBackend.binding_for`):
   `dataclasses.replace(binding, unique_families=(ANCHOR, 'lgb_grid_<ID>'), recipes={ANCHOR: frozen recipe,
   'lgb_grid_<ID>': frozen recipe with the five grid keys replaced})`. `release_sha256` and `audit_sha256` are kept, so
   `load_prepared` and `fit_meter` (l. 74) still accept the stored matrices.
4. `estimator_adapter.fit_meter` (l. 66-177) is called with that binding and family: `require_binding` (l. 73),
   `forward_core.estimator_spec` (l. 161-192: family must be in `unique_families`, l. 162; parameters are a deep copy
   of `binding.recipes[family]['parameters']`, l. 166; selector seed must be `SEEDS[0]`, l. 176; `random_state` and
   `n_estimators` are set in l. 184-185), then `LGBMRegressor(**spec['parameters'])` (l. 116), selector with early
   stopping (l. 117-123) or fixed-round refit (l. 126).
5. The refit receives `forward_core.RoundChoice(**frozen_rounds.json)` of the same configuration's selector (as
   `run_forward.py` l. 283) and its predictions are written by `storage_adapter.save_prediction` (as `run_forward.py`
   l. 267-268).

**The proposal's description does not work literally** (Section 4, "Obstacle": "construct the `forward_core.Binding`
with eight extra recipes"). `preparation_adapter.require_binding` (l. 28-31) demands `2 <= len(unique_families) <= 3`
and `estimator_spec` demands that the family is one of them, so a binding cannot carry eight extra families. Smallest
alternative used: one derived binding per configuration with exactly two families (the frozen reference and the one
grid configuration). L0 goes through the same path (`lgb_grid_L0`); its recipe is asserted equal to the frozen one.

### CU-BEMS (`R/external_candidates/cu_bems/`)

1. `run_external.verify_binding` (l. 65-97) is called for the ORIGINAL execution binding
   `external_supervision_v1/execution_binding.json` (sha256 `4ff4b8e1...`, the `execution_binding_sha256` of every
   stored receipt): source pins, bound inputs, target-store manifests, audited plan.
2. The data of one origin are prepared with the call sequence of `run_external.run` (l. 145-165):
   `monthly_target_store.read_prior_targets` (l. 97-140, strictly historical partitions), `metadata_grid`,
   `external_estimator.prepare_origin` (l. 47-79) with `include_context` of the stored reference (`lgb_127_context`).
3. `external_estimator.fit_group` (l. 106-244) obtains its parameters in l. 118 from the module-level name
   `source_parameters`. While one job runs, the wrapper sets `external_estimator.source_parameters` to a function
   (`ExternalBackend._fit`, `grid_source_parameters`) that calls the ORIGINAL `source_parameters` (l. 27-44) with
   `capacity = num_leaves` and then replaces the remaining grid keys; afterwards the original function is restored.
   This works as the proposal describes. Detail: 127 and 255 leaves are both in the admitted roster of the original
   function (l. 32-34), so its checks (protocol hash, capacity, seed list, round range) stay active and only
   `learning_rate`, `min_child_samples`, `colsample_bytree`, `subsample` are overridden.
4. The refit uses the `rounds` of the same configuration's selector receipt and the predictions are written by
   `run_external.save_prediction` (l. 105-119).

In both wrappers `lgb_common.grid_parameters` replaces exactly the five grid keys, only if the frozen recipe already
has the key and the value has the same Python type; nothing can be added.

## 3. Findings that add to, or differ from, the proposal's description

1. **One binding per configuration** (ASHRAE), see Section 2. The proposal's "eight extra recipes" in one binding is
   refused by `require_binding`.
2. **The stored LGB127 value of CU-BEMS is not a single-seed score.** `reference.csv.gz` is the mean of the three
   seeds' forecasts (`run_external.py` l. 177-190), and the manuscript's CU-BEMS LGB127 value is the score of that
   mean forecast; the ASHRAE value is one seed (20261009). The per-seed scores of the equal-budget table are therefore
   a different quantity from the published CU-BEMS number. Section 5 shows it for L0 on the one complete origin of the
   smoke test (three single-seed values against the value of the mean forecast). `score_lgb_grid.py` writes both
   conventions (`scores_seed_summary.csv` per seed; `scores_seed_mean_prediction.csv` for the mean forecast). The
   manuscript should say which one a table uses.
3. **ASHRAE validation block.** The early-stopping set is not the whole 28-day block of a meter type: at most 300,000
   rows are drawn once, jointly over the four meter types, with `PCG64(20261009)` (`forward_core.es_sample_ids`, l.
   90-97), and each meter-type model is validated on its share of that sample. From
   `verification/stored_L0_facts.csv`: the block has about 1.57 million rows per origin, and the selectors see between
   about 18,300 (meter 3) and 177,800 (meter 0) rows. The proposal's "at most 300,000 sampled rows" is correct but does
   not say that the sample is shared. The selection metric of the grid is computed on the same rows for all eight
   configurations. CU-BEMS uses all complete hours of the 28 days of one load type (no sampling); its history starts
   on 2018-07-01.
4. **Very early stops of the frozen configuration on ASHRAE.** In 4 of the 12 stored jobs the frozen selector chose
   29 to 40 rounds (meters 0, 1 and 2 of the August origin and meter 2 of the July origin;
   `verification/stored_L0_facts.csv`). This is a property of the baseline that a hyperparameter description should
   not hide; with a learning rate of 0.02 these jobs will select other round counts.
5. Parameters of the frozen recipe that the proposal's Section 4 does not list (from `protocol.json`, identical in the
   root binding): `objective = regression`, `metric = None` (the clipped RMSLE is a custom evaluation function),
   `force_col_wise = true`, `verbosity = -1`. LightGBM defaults apply to everything else; `model.txt` records e.g.
   `max_bin = 255`. Early stopping uses `first_metric_only = True`; the saved model is cut at the best iteration; the
   refit uses the same number of rounds on all pre-origin rows (no rescaling for the larger sample).
6. The LightGBM defaults that the proposal quotes from memory agree with the installed package
   (`verification/lightgbm_installed_defaults.txt`, `LGBMRegressor` of 4.7.0: `num_leaves` 31, `learning_rate` 0.1,
   `min_child_samples` 20, `subsample` 1.0, `colsample_bytree` 1.0). This is the installed API, not the web
   documentation.
7. Everything else was found as described: parameters, seeds (20261009-20261011, selector always the first), cap
   9,999, patience 60, the stored ASHRAE forecasts being one seed, the stored timings of Section 9 of the proposal
   (re-derived within 0.1 s: `cost_estimate.json`).
8. The original ASHRAE orchestrator holds a single-lane lock (`run_forward.lane_lock`, l. 200-206) and runs one fit at
   a time. The wrapper does not take that lock; with `PARALLEL=2` two fits run at once. LightGBM is deterministic here
   (`deterministic = true`, `force_col_wise = true`, fixed seeds), so results do not depend on it.
9. **The proposal's LightGBM cost (its Section 9) counts fewer refits than its own reporting plan needs.** It counts
   seven new selectors and three refits of the selected configuration per job ("about 4.3 CPU-hours", "96 selector
   fits and 36 refits" for CU-BEMS). Reporting all eight configurations at seed 20261009 (proposal Section 7, and
   phase C as specified for this task) needs a refit of every configuration: per job 8 refits at seed 20261009 plus 2
   to 4 at the other two seeds, i.e. 120 to 144 refits per data set. The projection of Section 9 below uses these
   counts. The proposal's "CPU-hours" are wall-clock hours of one 2-thread process.

## 4. Files read

Proposal and deep part (`R/enb_revision_r1/T2_4_deep_models/`): `TUNING_PROPOSAL.md` (complete), `score_deep.py`,
`t24_common.py`, `select_config.py`, `run_queue.sh`, `make_queue_plan.py`, `run_t24_chain.sh`, `tuning_grid.json`
(head), `run_deep.py` (first 80 lines), `CHANGES.md` (Sections 1-3 head, 10 tail, 11).

ASHRAE runner (`R/stage3/forward_validation_runner/`): `forward_core.py`, `preparation_adapter.py`,
`estimator_adapter.py`, `storage_adapter.py`, `run_forward.py` (all complete), `root_execution_binding_v1.json`,
`runs/run_v1/run.json`, `first_seed/completion_manifest.json`, the three `frozen_rounds.json`,
`continuation_supervisor_v1/events.jsonl`; of the stored fits `full_meter_lgb_standard_clock_context_cap9999` and
`full_clock_lgb255`: `fit_spec.json`, `receipt.json`, `frozen_rounds.json`, `training_curve.json`, `model.txt`,
`predictions.parquet` (LGB127 only, replay check); the stored prepared origins (through `load_prepared`; parquet
metadata for the row counts). Also `R/stage3/capacity_search/protocol.json`,
`R/stage3/local_calendar_temperature/release_v1.json`, `R/stage3/capacity_search_output_audit/audit_v1/audit.json`
(through `load_admission`).

CU-BEMS runner (`R/external_candidates/cu_bems/`): `external_estimator.py`, `run_external.py`,
`monthly_target_store.py`, `feature_adapter.py`, `external_metrics.py` (complete), `score_external.py` (l. 1-40,
`load_score_targets`), `external_supervision_v1/execution_binding.json`, `external_runs/run_v1/`
(`execution_binding_snapshot.json`, `manifest.json`, and under `<origin>/lgb_127_context/` and `lgb_255_context/` the
receipts, `fit_spec.json`, `fixed_rounds.json`, `training_curve.json`, `model.txt`, `seed<S>.csv.gz`;
`<origin>/reference.csv.gz`), `local_calendar_temperature_v1/release_v1.json`; through the original functions:
`features_2018_v1/contract.json`, `weather_2018_2019_v1/weather_calendar_context.csv.gz`, the target stores (fits:
partitions before the origin only; scorer test: `target_store_2019_v1`).

Scoring side: `R/stage4_time_series/score_sequence_family.py`, `panel.py` (l. 1-80),
`external_v1/prepare_external.py` (l. 15, 22, 38: load type -> meter index), the panels' `manifest.json` /
`future_mapping.parquet` (through `score_deep.py`), `two_dataset_comparisons_v1/20261009_225342/comparison.csv`.
Development truth, in the scorer test only and only through `score_deep.py`:
`R/data_cache/{train_month01_06, dev_month07_08, select_month09_10}.parquet`. The same three files are hashed by the
original pin verification of every ASHRAE fit. The sealed Nov-Dec cache was never opened or named; the directory
listing of `R/data_cache` was looked at once.

Other: `R/enb_revision_r1/F_multiseed/CHANGES.md` (to see whether ASHRAE L0 seeds 20261010 / 20261011 exist there:
no, that experiment is BDG2 2017); directory listings of `R/enb_revision_r1/`. `T1A_unseen` was not opened.

## 5. What was executed, and what came out

Executed (all logs under `logs/smoke/` and `logs/selftest/`):
- ASHRAE, job 2016-07-01 / meter 3 (the cheapest by the stored timings): L0 selector and L0 refit with seed 20261009
  (`smoke/`); L7 selector and refit with seed 20261009 (`smoke_grid_admission/`).
- CU-BEMS, origin 2019-01-01: L0 selectors of the three load types and L0 refits with the three seeds, run through
  `run_lgb_queue.sh` with `PARALLEL=2` from two test plans (`smoke/`); L7 selector and refit with seed 20261009 for
  Plug, the cheapest load type (`smoke_grid_admission/`). The two further load types were added to the replay
  because the stored CU-BEMS reference is a three-seed mean over a whole origin and because they cost seconds on a
  free machine; this is more than the one job asked for and is L0 only.
- `check_replay.py` on `smoke/`; `score_lgb_grid.py --test-mode --config L0` on `smoke/` (L0 predictions only, with
  the synthetic all-L0 selection file of the self-test); the two self-tests; `estimate_cost.py`; the queue checks of
  `verification/queue_final_checks.log` and `verification/state_handling_test.log`.
- L7 was chosen for the non-L0 smoke job because it changes all four factors. Its refit predictions exist under
  `smoke_grid_admission/` and were not scored; the scorer test was given another root and `--config L0`.
- NOT executed: the grid, `select_lgb_config.py` on any real selector output, scoring of any non-L0 prediction.
  (`run_lgb_queue.sh B` was started once while `runs/` did not exist, to confirm that phase B refuses: it found no
  selector, reported 192 as missing and wrote nothing.)

Generated by `write_verification_summary.py` at 2026-12-20T09:23:49+08:00.

### Replay check of L0 against the stored LGB127 fits (`smoke/replay_check/final/replay_check.csv`)

| data set | origin | meter / load type | phase | seed | rounds new | rounds stored | values compared | largest abs. difference | values differing | model.txt identical | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ASHRAE | 2016-07-01 | meter3 | refit | 20261009 | 113 | 113 | 214965 | 0.0 | 0 | True | exact |
| ASHRAE | 2016-07-01 | meter3 | selector | 20261009 | 113 | 113 | 173 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | AC | refit | 20261009 | 41 | 41 | 81840 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | AC | refit | 20261010 | 41 | 41 | 81840 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | AC | refit | 20261011 | 41 | 41 | 81840 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | AC | selector | 20261009 | 41 | 41 | 101 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | Light | refit | 20261009 | 113 | 113 | 49104 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | Light | refit | 20261010 | 113 | 113 | 49104 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | Light | refit | 20261011 | 113 | 113 | 49104 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | Light | selector | 20261009 | 113 | 113 | 173 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | Plug | refit | 20261009 | 70 | 70 | 47616 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | Plug | refit | 20261010 | 70 | 70 | 47616 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | Plug | refit | 20261011 | 70 | 70 | 47616 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | Plug | selector | 20261009 | 70 | 70 | 130 | 0.0 | 0 | True | exact |
| CU-BEMS | 2019-01-01 | AC | mean_of_3_seeds_vs_reference.csv.gz | mean_of_3_seeds |  |  | 81840 | 0.0 | 0 |  | exact |
| CU-BEMS | 2019-01-01 | Light | mean_of_3_seeds_vs_reference.csv.gz | mean_of_3_seeds |  |  | 49104 | 0.0 | 0 |  | exact |
| CU-BEMS | 2019-01-01 | Plug | mean_of_3_seeds_vs_reference.csv.gz | mean_of_3_seeds |  |  | 47616 | 0.0 | 0 |  | exact |

Comparisons: 17; verdicts: {'exact': 17}; largest absolute difference overall: 0.0; per data set: {"main": {"comparisons": 2, "largest_abs_difference": 0.0, "all_rounds_equal": true, "all_model_files_identical": true}, "external": {"comparisons": 15, "largest_abs_difference": 0.0, "all_rounds_equal": true, "all_model_files_identical": true}}.

### Grid parameters as recorded by LightGBM in model.txt (non-L0 smoke jobs, `smoke_grid_admission/`)

| data set | origin | meter / load type | config | phase | seed | keys changed vs frozen | num_leaves | learning_rate | min_data_in_leaf | feature_fraction | bagging_fraction | bagging_freq | lambda_l2 | lambda_l1 | rounds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ASHRAE | 2016-07-01 | meter3 | L7 | refit | 20261009 | colsample_bytree learning_rate min_child_samples num_leaves subsample | 255 | 0.02 | 20 | 0.7 | 0.7 | 1 | 2 | 0.1 | 310 |
| ASHRAE | 2016-07-01 | meter3 | L7 | selector | 20261009 | colsample_bytree learning_rate min_child_samples num_leaves subsample | 255 | 0.02 | 20 | 0.7 | 0.7 | 1 | 2 | 0.1 | 310 |
| CU-BEMS | 2019-01-01 | Plug | L7 | refit | 20261009 | colsample_bytree learning_rate min_child_samples num_leaves subsample | 255 | 0.02 | 20 | 0.7 | 0.7 | 1 | 2 | 0.1 | 244 |
| CU-BEMS | 2019-01-01 | Plug | L7 | selector | 20261009 | colsample_bytree learning_rate min_child_samples num_leaves subsample | 255 | 0.02 | 20 | 0.7 | 0.7 | 1 | 2 | 0.1 | 244 |

### Smoke timings (machine at full CPU load during the smoke test; `lgb_grid_result.json` of each job)

| tree | data set | origin | meter / load type | config | phase | seed | rounds | fit rows | fit call wall s | fit call CPU s (2 threads) | data load wall s (per process) | peak memory GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 / replay | ASHRAE | 2016-07-01 | meter3 | L0 | refit | 20261009 | 113 | 625967 | 313.399 | 116.438 | 90.514 | 8.4 |
| L0 / replay | ASHRAE | 2016-07-01 | meter3 | L0 | selector | 20261009 | 113 | 529232 | 238.921 | 109.5 | 81.059 | 8.4 |
| L0 / replay | CU-BEMS | 2019-01-01 | AC | L0 | refit | 20261009 | 41 | 222501 | 68.584 | 19.797 | 40.982 | 0.86 |
| L0 / replay | CU-BEMS | 2019-01-01 | AC | L0 | refit | 20261010 | 41 | 222501 | 20.285 | 12.859 | 40.982 | 0.86 |
| L0 / replay | CU-BEMS | 2019-01-01 | AC | L0 | refit | 20261011 | 41 | 222501 | 24.303 | 13.312 | 40.982 | 0.86 |
| L0 / replay | CU-BEMS | 2019-01-01 | AC | L0 | selector | 20261009 | 41 | 187764 | 47.53 | 23.453 | 24.371 | 0.86 |
| L0 / replay | CU-BEMS | 2019-01-01 | Light | L0 | refit | 20261009 | 113 | 128985 | 108.203 | 29.469 | 30.265 | 0.87 |
| L0 / replay | CU-BEMS | 2019-01-01 | Light | L0 | refit | 20261010 | 113 | 128985 | 51.279 | 22.359 | 30.265 | 0.87 |
| L0 / replay | CU-BEMS | 2019-01-01 | Light | L0 | refit | 20261011 | 113 | 128985 | 138.613 | 31.469 | 30.265 | 0.87 |
| L0 / replay | CU-BEMS | 2019-01-01 | Light | L0 | selector | 20261009 | 113 | 108924 | 148.177 | 36.906 | 19.308 | 0.87 |
| L0 / replay | CU-BEMS | 2019-01-01 | Plug | L0 | refit | 20261009 | 70 | 128643 | 102.447 | 21.234 | 23.966 | 0.87 |
| L0 / replay | CU-BEMS | 2019-01-01 | Plug | L0 | refit | 20261010 | 70 | 128643 | 68.346 | 21.594 | 23.966 | 0.87 |
| L0 / replay | CU-BEMS | 2019-01-01 | Plug | L0 | refit | 20261011 | 70 | 128643 | 45.398 | 17.062 | 23.966 | 0.87 |
| L0 / replay | CU-BEMS | 2019-01-01 | Plug | L0 | selector | 20261009 | 70 | 107817 | 179.731 | 27.328 | 36.619 | 0.86 |
| grid admission | ASHRAE | 2016-07-01 | meter3 | L7 | refit | 20261009 | 310 | 625967 | 349.426 | 266.5 | 52.774 | 9.94 |
| grid admission | ASHRAE | 2016-07-01 | meter3 | L7 | selector | 20261009 | 310 | 529232 | 480.379 | 259.125 | 50.63 | 8.4 |
| grid admission | CU-BEMS | 2019-01-01 | Plug | L7 | refit | 20261009 | 244 | 128643 | 230.749 | 75.375 | 16.903 | 0.86 |
| grid admission | CU-BEMS | 2019-01-01 | Plug | L7 | selector | 20261009 | 244 | 107817 | 338.967 | 72.172 | 26.851 | 0.87 |

### Scorer plumbing test, L0 only (`smoke/scores/plumbing_L0_only/`, status `SMOKE_PLUMBING_ONLY_NOT_A_RESULT`)

Selection file used: `selftest/select_20261220_084452/case_all_L0/lgb_tuning_selection.csv` (synthetic, all L0), sha256 `6cb1f030cbb199622e3bc4c693e233c860788eea9869da4251a61521f8e824c7`; configurations opened: ['L0']; refit jobs read: 10.

Stored LGB127 forecasts scored by `score_lgb_grid.py` against the LGB127 row of the manuscript table (`R/stage4_time_series/two_dataset_comparisons_v1/20261009_225342/comparison.csv`):

| data set | manuscript LGB127 equal-origin RMSLE | stored forecasts scored here | abs. difference |
|---|---|---|---|
| ASHRAE | 1.0864728170690932 | 1.0864728170690932 | 0.0 |
| CU-BEMS | 0.36422297824411637 | 0.36422297824411637 | 0.0 |

New L0 forecasts against the stored LGB127 forecasts on the same rows (`anchor_check.csv`; ASHRAE: seed 20261009; CU-BEMS: mean of the three L0 seeds, the convention of the stored reference):

| data set | origin | meter (all = pooled origin) | rows | RMSLE new L0 | RMSLE stored LGB127 | abs. difference |
|---|---|---|---|---|---|---|
| ASHRAE | 2016-07-01 | 3 | 214965 | 1.3758892582845854 | 1.3758892582845854 | 0.0 |
| CU-BEMS | 2019-01-01 | 0 | 67989 | 0.41367719202438963 | 0.41367719202438963 | 0.0 |
| CU-BEMS | 2019-01-01 | 1 | 42905 | 0.34660777659587705 | 0.34660777659587705 | 0.0 |
| CU-BEMS | 2019-01-01 | 2 | 43723 | 0.26606088956798235 | 0.26606088956798235 | 0.0 |
| CU-BEMS | 2019-01-01 | all | 154617 | 0.3586146260004894 | 0.3586146260004894 | 0.0 |

L0 on the one complete CU-BEMS origin of the smoke test, pooled over the three load types (`scores_tidy.csv`): each single seed against the mean of the three seeds' forecasts. The stored LGB127 reference of CU-BEMS, and therefore the LGB127 value of the manuscript, follows the second convention:

| origin | config | seed | source | rows | RMSLE |
|---|---|---|---|---|---|
| 2019-01-01 | L0 | mean_prediction_of_3_seeds | stored_LGB127_reference | 154617 | 0.3586146260004894 |
| 2019-01-01 | L0 | 20261009 | lgb_grid_run | 154617 | 0.3618939043067096 |
| 2019-01-01 | L0 | 20261010 | lgb_grid_run | 154617 | 0.3683394675307215 |
| 2019-01-01 | L0 | 20261011 | lgb_grid_run | 154617 | 0.3544397865556881 |
| 2019-01-01 | L0 | mean_prediction_of_3_seeds | seed_mean_prediction | 154617 | 0.3586146260004894 |

Equal-origin rows that the test could complete (`scores_equal_origin.csv`; partial rosters have no equal-origin value):

| data set | config | seed | source | origins scored | origins expected | equal-origin RMSLE |
|---|---|---|---|---|---|---|
| ASHRAE | L0 | 20261009 | stored_LGB127_reference | 3 | 3 | 1.0864728170690932 |
| CU-BEMS | L0 | mean_prediction_of_3_seeds | stored_LGB127_reference | 4 | 4 | 0.36422297824411637 |
| CU-BEMS | L0 | 20261009 | lgb_grid_run | 1 | 4 |  |
| CU-BEMS | tuned | 20261009 | tuned_selection | 1 | 4 |  |
| CU-BEMS | L0 | 20261010 | lgb_grid_run | 1 | 4 |  |
| CU-BEMS | tuned | 20261010 | tuned_selection | 1 | 4 |  |
| CU-BEMS | L0 | 20261011 | lgb_grid_run | 1 | 4 |  |
| CU-BEMS | tuned | 20261011 | tuned_selection | 1 | 4 |  |
| CU-BEMS | L0 | mean_prediction_of_3_seeds | seed_mean_prediction | 1 | 4 |  |
| CU-BEMS | tuned | mean_prediction_of_3_seeds | seed_mean_prediction | 1 | 4 |  |

### Time projection (`cost_estimate.json`)

| data set | stored L0 selectors, 12 jobs (s) | stored L0 refits, 12 jobs, one seed (s) | stored 255-leaf / 127-leaf, selectors | refits | smoke non-L0 / L0 CPU ratio, selector | refit | smoke L0 wall / stored L0 wall (selector / refit ...) | phase A fit seconds, low - high | phase C fit seconds, low - high |
|---|---|---|---|---|---|---|---|---|---|
| ASHRAE | 1461.7 | 1694.1 | 1.188 | 1.092 | 2.366 | 2.289 | 13.88 / 12.49 | 11693.0 - 25670.0 | 16941.0 - 39982.0 |
| CU-BEMS | 108.6 | 80.2 | 1.175 | 1.061 | 2.641 | 3.55 | 24.63 / 7.07 / 24.05 / 27.01 / 35.07 / 47.78 | 869.0 - 2117.0 | 802.0 - 2802.0 |

| phase | fit wall hours, one process, low | high | CPU core-hours (2 threads), low | high | data load wall hours at smoke speed |
|---|---|---|---|---|---|
| A | 3.49 | 7.72 | 6.98 | 15.44 | 0.39 |
| C | 4.93 | 11.88 | 9.86 | 23.77 | 0.39 |

Smoke pairs ASHRAE: [{"origin": "2016-07-01", "meter": 3, "phase": "refit", "seed": 20261009, "config": "L7", "rounds_L0": 113, "rounds_config": 310, "wall_L0": 313.399, "wall_config": 349.426, "cpu_L0": 116.438, "cpu_config": 266.5, "stored_L0_wall": 22.6, "ratio_wall": 1.115, "ratio_cpu": 2.289}, {"origin": "2016-07-01", "meter": 3, "phase": "selector", "seed": 20261009, "config": "L7", "rounds_L0": 113, "rounds_config": 310, "wall_L0": 238.921, "wall_config": 480.379, "cpu_L0": 109.5, "cpu_config": 259.125, "stored_L0_wall": 19.1, "ratio_wall": 2.011, "ratio_cpu": 2.366}]

Smoke pairs CU-BEMS: [{"origin": "2019-01-01", "meter": 2, "phase": "refit", "seed": 20261009, "config": "L7", "rounds_L0": 70, "rounds_config": 244, "wall_L0": 102.447, "wall_config": 230.749, "cpu_L0": 21.234, "cpu_config": 75.375, "stored_L0_wall": 2.9, "ratio_wall": 2.252, "ratio_cpu": 3.55}, {"origin": "2019-01-01", "meter": 2, "phase": "selector", "seed": 20261009, "config": "L7", "rounds_L0": 70, "rounds_config": 244, "wall_L0": 179.731, "wall_config": 338.967, "cpu_L0": 27.328, "cpu_config": 72.172, "stored_L0_wall": 3.8, "ratio_wall": 1.886, "ratio_cpu": 2.641}]

### Self-test of `select_lgb_config.py` on synthetic selector outputs (`selftest/select_20261220_084452/selftest_result.json`)

Status `ALL_PASS`, 15 checks:

| check | result |
|---|---|
| rules: exit code 0 and one row per job | PASS |
| rules: every job selects the configuration of the independent rule | PASS |
| rules: planted cases give L5, L2, L0, L0, L7, L3 | PASS |
| rules: tie counts and cap flag are reported | PASS |
| rules: metric written without rounding | PASS |
| rules: only selector files were opened | PASS |
| rules: a second run refuses to overwrite (exit 3) and leaves the file unchanged | PASS |
| refusal: real output name from a test root | PASS |
| refusal: test root without --out | PASS |
| refusal: output outside the test root | PASS |
| refusal: reader rejects a refit folder | PASS |
| refusal: reader rejects a prediction file name | PASS |
| missing selector: selection refused (exit 1), nothing written | PASS |
| missing selector: --allow-partial selects among the seven that exist | PASS |
| all-L0 case: every job selects L0 | PASS |

### Self-test of the aggregation tables of `score_lgb_grid.py` on synthetic values (`selftest/score_tables_20261220_092129/selftest_result.json`)

Status `ALL_PASS`, 9 checks:

| check | result |
|---|---|
| equal-origin RMSLE = plain mean of the pooled per-origin values (per-meter rows ignored) | PASS |
| incomplete origin roster: flagged, no equal-origin value | PASS |
| seed summary: mean and sd with n - 1 over the three seeds, for L0 and tuned only | PASS |
| tuned - L0: per seed, mean and sd (n - 1) of the paired differences | PASS |
| all eight configurations are present at the selection seed for both data sets | PASS |
| consistency: a selection file agrees with matching refit records | PASS |
| consistency: a selector metric that differs in the last place is detected | PASS |
| consistency: a choice that violates the rule is detected | PASS |
| consistency: a missing seed-20261009 refit is detected | PASS |

## 6. What was verified, and how

- **Replay is exact** (from file `smoke/replay_check/final/replay_check.json`): 17 comparisons, verdicts
  {'exact': 17}, largest absolute difference 0.0. ASHRAE: same rounds, byte-identical `model.txt` and
  `training_curve.json` for the selector, byte-identical `model.txt` and `predictions.parquet` for the refit.
  CU-BEMS: same rounds, identical model files (hash against the stored receipts) and identical predictions for all
  three load types and all three seeds; the mean of the three seeds equals the stored `reference.csv.gz`.
- **The grid parameters reach LightGBM**: for the four L7 jobs `fit_spec.json` of the original adapter and the
  parameter block that LightGBM writes into `model.txt` show 255 leaves, learning rate 0.02, `min_data_in_leaf` 20,
  feature and bagging fraction 0.7, and unchanged `bagging_freq`, `lambda_l2`, `lambda_l1` (second table of
  Section 5). `run_lgb_grid.py` asserts this for every job, and asserts that the set of changed keys is exactly the
  set in which the configuration differs from L0 (empty for L0).
- **The scorer reproduces the published LGB127 values** from the stored forecasts (difference 0.0 on both data sets)
  and gives the same RMSLE for the new L0 forecasts as for the stored ones on the same rows (Section 5).
- **Selection rule and refusals**: `selftest_select.py` (synthetic inputs): strict minimum, ties to the lower ID,
  a difference in the last place of a float, refusal to overwrite, refusal with a missing selector, refusal to write
  the real file from a test tree, refusal of the reader to open anything but a selector file; the list of opened
  files contains selector files only.
- **Aggregation**: `selftest_score_tables.py` (synthetic values): equal-origin mean, mean and sd (ddof = 1) over the
  three seeds, tuned - L0, and the check that ties the selection file to the selector metric and rounds recorded by
  the refits.
- **Scorer refusals** (`logs/smoke/score_refusal_tests.log`): without the selection file; without `--test-mode` on
  anything but the complete real run.
- **Queue** (`logs/smoke/queue_TEST_external_*.log`, `verification/queue_final_checks.log`,
  `verification/state_handling_test.log`): two processes at a time, finished jobs skipped on a second run, a job
  folder without completion marker reported and not run, phase B refused while selectors are missing (192 missing,
  nothing written), `PARALLEL=3` refused, dry run of the real phase A lists 192 jobs as TODO.
- **Nothing outside this folder changed; no `__pycache__` written** (`verification/outside_folder_check.txt`): a
  listing of the 76 `__pycache__` folders of the original trees before the first run and after the last is identical
  apart from the time stamp of the folder `T2_4_deep_models` itself (creating `lgb_grid/` in it changes that).
- All finished smoke jobs were produced by the final `run_lgb_grid.py` / `lgb_common.py`
  (`verification/smoke_jobs_wrapper_version_check.txt`).

## 7. What was not verified

- Configurations L1 to L6 were never run; L7 ran on one small job per data set. Nothing is known about the behaviour
  of the other configurations (rounds, cap reached, time, memory).
- ASHRAE replay covers one job of twelve (July, meter 3) and seed 20261009; the stored run has no seeds 20261010 /
  20261011 to compare with. CU-BEMS replay covers one origin of four. `check_replay.py --root runs` after the full run
  covers all 24 jobs.
- The scorer was run on partial rosters only. Its tables for complete rosters are tested on synthetic values, and the
  truth loaders are those of `../score_deep.py`, but a complete real scoring has not been executed.
- `run_lgb_queue.sh ALL` and the real phases A and C were only dry-run; the explicit-plan mode ran for real. The
  memory wait and the stop after `MAX_FAILED` failures were not triggered.
- Time and memory: see Section 9. The smoke test ran while the machine was at 100% CPU load from other jobs, so its
  wall times are not representative; the largest ASHRAE jobs (meter 0) and the August origin were not timed.
- The fallback of the original ASHRAE procedure for a meter type without early-stopping rows (`freeze_rounds`,
  earlier-origin median) is not implemented; the wrapper refuses such a job. All 12 stored jobs have early-stopping
  rows, and the rows do not depend on the configuration, so the case cannot occur in this grid.
- The LightGBM web documentation was not consulted (finding 6 of Section 3 uses the installed package).

## 8. Commands for the full run

From `R/enb_revision_r1/T2_4_deep_models/lgb_grid/` (Git Bash). The queue sets `PYTHONDONTWRITEBYTECODE=1` and
`CUDA_VISIBLE_DEVICES=-1` itself; the Python scripts set both again internally.

    DRY_RUN=1 bash run_lgb_queue.sh A                                   # optional: 192 selector jobs listed as TODO
    PARALLEL=2 bash run_lgb_queue.sh A  >> logs/queue_A.log 2>&1        # phase A: all selectors
    bash run_lgb_queue.sh B             >> logs/queue_B.log 2>&1        # phase B: selection; SHA-256 in the log
    PARALLEL=2 bash run_lgb_queue.sh C  >> logs/queue_C.log 2>&1        # phase C: refits
    PY=../../../.venv-stage2/Scripts/python.exe
    $PY -X utf8 -u check_replay.py --root runs                          # all L0 jobs against the stored fits
    $PY -X utf8 -u score_lgb_grid.py                                    # scoring, once, after phase C is complete

or in one go `PARALLEL=2 bash run_lgb_queue.sh ALL >> logs/queue_ALL.log 2>&1` (stops at the first incomplete
phase). `PARALLEL=1` is the default. Phase B alone is
`$PY -X utf8 -u select_lgb_config.py` (writes `lgb_tuning_selection.csv` and
`lgb_tuning_selection_opened_files.csv`, prints `SHA256 lgb_tuning_selection.csv <hash>`).

Things to know before launching:
- **Per-fit wall-clock guard.** Both original adapters stop a fit after 5,400 s (the budget frozen in the two
  bindings) and leave `failure.json`. On a free machine the largest stored L0 fit took under 600 s. During the smoke
  test the machine was so loaded that L0 fits took 12 to 14 times (ASHRAE) the stored wall time; at that speed
  the large meter-0 fits of the slower configurations would exceed the guard. Either run when the machine is free, or
  raise the guard: `BUDGET_SECONDS=43200 PARALLEL=2 bash run_lgb_queue.sh A` (the guard does not influence a finished
  fit; the value used is recorded in every result).
- A job that failed or was interrupted leaves a folder without `lgb_grid_result.json`. It is reported as
  NEEDS_INSPECTION and never re-run. After inspection, move that one job folder away by hand and start the queue again;
  finished jobs are skipped.
- Memory: an ASHRAE process peaked at 9.94 GB (July origin; from the smoke results). The queue starts a batch
  only while `MIN_FREE_GB` (default 24) of physical memory is free and waits otherwise.
- Disk: every fit keeps its `model.txt` (written by the original adapters); the 18 smoke jobs hold
  45 MB of models, and the largest stored LGB127 model has 28 MB. Expect several GB for the 432 to 480 fits.
- `score_lgb_grid.py` scores only the complete run. It writes `scores/<stamp>/`; the tables are listed in its
  docstring. Do not use `--test-mode` on results.
- If `lgb_grid.json`, `run_lgb_grid.py` or `lgb_common.py` is edited after review, the smoke trees no longer match the
  code; the real run is unaffected because `runs/` is empty, but a refit refuses a selector made with another
  `lgb_grid.json`.

## 9. Time estimate

From file `cost_estimate.json` (method in the docstring of `estimate_cost.py`; tables in Section 5). All figures
are for one process with 2 threads at the speed of the stored runs (a machine as free as on 2026-10-09):

- Phase A (192 selector fits): 3.49 to 7.72 hours of fitting, i.e. 6.98 to 15.44 CPU
  core-hours.
- Phase C (240 to 288 refits): 4.93 to 11.88 hours of fitting, i.e. 9.86 to 23.77 CPU
  core-hours.
- ASHRAE dominates; CU-BEMS stays well under one hour per phase (per-data-set seconds in the table of Section 5).
  Loading adds 0.39 hours per phase at the (loaded-machine) smoke speed.
  With `PARALLEL=2` the wall clock is about half if two cores per process are really free.

Low = every configuration as fast as L0. High = every non-L0 configuration costs as much relative to L0 as L7 did on
the smoke job (CPU-second ratios: ASHRAE selector 2.366, refit 2.289; CU-BEMS selector
2.641, refit 3.55). The high figure is not an upper bound: L7 uses the smaller sampling fractions
(0.7 / 0.7), while L3 combines 255 leaves and learning rate 0.02 with the larger ones (0.9 / 0.8) and can cost more
per round; nothing was timed for it. The stored 255-leaf fits (frozen other parameters) took 1.188 (selectors)
and 1.092 (refits) times the 127-leaf fits on ASHRAE.

On the machine as it was during the smoke test (100% CPU load from other jobs) the same fits ran 12 to 14 times
slower on ASHRAE and 7 to 48 times slower on CU-BEMS than the stored ones. At that load the full run would take
days, and the 5,400 s guard would be hit (Section 8).

## 10. Hashes of the delivered files (sha256sum at assembly time)

| file | sha256 |
|---|---|
| `assemble_changes.py` | `8463505ca039b3262631470f97c4b0ceb7033d459dbe064b2c1f6fc40c91dc67` |
| `CHANGES_template.md` | `1d2358d99e5798e45ae3c0d07b03ff4616d855d5d34c8847b261234a5766dcec` |
| `check_replay.py` | `614bb6bfaf397566b8aa97408015618a7dabc7971d8d5ec4d59daa9cd4cb0421` |
| `collect_stored_l0_facts.py` | `885c22c1261796bfa1e9cc19c0c24eb37b5f9814f73e6495f206034876eafb8e` |
| `cost_estimate.json` | `dc066b9020e1b0bb33c2b2b263bd00339ed861a4c38424d16e3e2b395bace20e` |
| `estimate_cost.py` | `187a4eb26526eecdcd8bac2231bec0e30ffa1851d851f7147a0b371d20b53983` |
| `lgb_common.py` | `21d17bc4db4b49cbf5ccb95bcceb23a4b4626b593203a1ef95b6b12e733c5d64` |
| `lgb_grid.json` | `77e1c7867de21684c5cd331c81ee509590e37058188c6348a2c9e44d3c35beaa` |
| `lgb_plan_A.csv` | `9c4e6b1024981e7c7942067b5c58df1abacb8460496bf7e792957007972a6645` |
| `lgb_plan_A_summary.json` | `79818986d3d81cd54d7b5c7fd01286102b07d26506ce6394f2432ccb39984d74` |
| `make_lgb_plan.py` | `923e9eb7d41efd8483453e29048aea388bef9b37ddf835ac9f39496711d25cda` |
| `run_lgb_grid.py` | `df162d4f1b77cb82d1d5d1a28d2f4e2ee050a669f62926d4c4287cf518204578` |
| `run_lgb_queue.sh` | `ff94f9f8103277a2502de547f7d77e99b3b0e63015f3a972922b49a351437eee` |
| `score_lgb_grid.py` | `ef2f514c150eb92f29b8e88ea6c9a6bcfbd3afd7547e9d1100d1269274cff1aa` |
| `select_lgb_config.py` | `f414d33cca9eb22c68ef03195a2c014a3244fb07cbbb04e973c68be5fdf1eed8` |
| `selftest_score_tables.py` | `c8b9f17abc0e86ddbc156d773fab6bd1b78a419d6fd7182f6f6fefa69502f2ea` |
| `selftest_select.py` | `b176eb0a1cb78247adcd801d47884c854818739d8c8eef72dc27cc793a19be71` |
| `write_verification_summary.py` | `4a0eb9dca50f548eea5afe1db132fb9cdfcbf655537c7de8c6ec0dd6a1e29ba4` |
| `verification/lightgbm_installed_defaults.txt` | `8c46ad4a8fa41ecfa9c378ef19899af343c2a8c3cac817d4d7aa47aa729cf691` |
| `verification/outside_folder_check.txt` | `6b3202fcfb9388109b6c3333e6846dd7516f6af2de088ebe7b65dd81711f282d` |
| `verification/queue_final_checks.log` | `60f38f9960c7357701dfcd96bf7a57ea471e462dace95f7f8bb02585789dea49` |
| `verification/smoke_jobs_wrapper_version_check.txt` | `87623f6eaa2b5e12fb7005535bdaabbf4f1a98b04c08f6d77479054c06d39c41` |
| `verification/smoke_summary.md` | `06b88542ec995ad069a32f713a60d4360057f01f0cb3f3ea240eca9a444142ff` |
| `verification/state_handling_test.log` | `fedecc0f226e9b2cd2db7805eb6009b397a438f98568a813b9baa0374602fe88` |
| `verification/stored_L0_facts.csv` | `7aa1071198be31f9f5bd9f6b81f201719cb503ec301180cc99466e4bd1032e24` |
| `verification/test_outputs_script_version_check.txt` | `680f3598f722143483a2c340bf04773b22625d77a2ce2df8c40e19e83a4538d8` |
