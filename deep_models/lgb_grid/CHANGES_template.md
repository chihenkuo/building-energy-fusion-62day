# CHANGES - T2-4 stage (b), LightGBM part: equal-budget grid L0..L7 (`lgb_grid/`)

Assembled @@DATE@@ by `assemble_changes.py` from `CHANGES_template.md` (time from the system clock; every number in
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

@@SUMMARY@@

## 6. What was verified, and how

- **Replay is exact** (from file `smoke/replay_check/final/replay_check.json`): @@N_REPLAY@@ comparisons, verdicts
  @@VERDICTS@@, largest absolute difference @@MAXDIFF@@. ASHRAE: same rounds, byte-identical `model.txt` and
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
  test the machine was so loaded that L0 fits took @@SLOW_MAIN@@ times (ASHRAE) the stored wall time; at that speed
  the large meter-0 fits of the slower configurations would exceed the guard. Either run when the machine is free, or
  raise the guard: `BUDGET_SECONDS=43200 PARALLEL=2 bash run_lgb_queue.sh A` (the guard does not influence a finished
  fit; the value used is recorded in every result).
- A job that failed or was interrupted leaves a folder without `lgb_grid_result.json`. It is reported as
  NEEDS_INSPECTION and never re-run. After inspection, move that one job folder away by hand and start the queue again;
  finished jobs are skipped.
- Memory: an ASHRAE process peaked at @@PEAK_GB@@ GB (July origin; from the smoke results). The queue starts a batch
  only while `MIN_FREE_GB` (default 24) of physical memory is free and waits otherwise.
- Disk: every fit keeps its `model.txt` (written by the original adapters); the @@N_SMOKE@@ smoke jobs hold
  @@MODEL_MB@@ MB of models, and the largest stored LGB127 model has 28 MB. Expect several GB for the 432 to 480 fits.
- `score_lgb_grid.py` scores only the complete run. It writes `scores/<stamp>/`; the tables are listed in its
  docstring. Do not use `--test-mode` on results.
- If `lgb_grid.json`, `run_lgb_grid.py` or `lgb_common.py` is edited after review, the smoke trees no longer match the
  code; the real run is unaffected because `runs/` is empty, but a refit refuses a selector made with another
  `lgb_grid.json`.

## 9. Time estimate

From file `cost_estimate.json` (method in the docstring of `estimate_cost.py`; tables in Section 5). All figures
are for one process with 2 threads at the speed of the stored runs (a machine as free as on 2026-10-09):

- Phase A (192 selector fits): @@A_LOW@@ to @@A_HIGH@@ hours of fitting, i.e. @@A_CPU_LOW@@ to @@A_CPU_HIGH@@ CPU
  core-hours.
- Phase C (240 to 288 refits): @@C_LOW@@ to @@C_HIGH@@ hours of fitting, i.e. @@C_CPU_LOW@@ to @@C_CPU_HIGH@@ CPU
  core-hours.
- ASHRAE dominates; CU-BEMS stays well under one hour per phase (per-data-set seconds in the table of Section 5).
  Loading adds @@LOAD_A@@ hours per phase at the (loaded-machine) smoke speed.
  With `PARALLEL=2` the wall clock is about half if two cores per process are really free.

Low = every configuration as fast as L0. High = every non-L0 configuration costs as much relative to L0 as L7 did on
the smoke job (CPU-second ratios: ASHRAE selector @@R_MAIN_SEL@@, refit @@R_MAIN_REF@@; CU-BEMS selector
@@R_EXT_SEL@@, refit @@R_EXT_REF@@). The high figure is not an upper bound: L7 uses the smaller sampling fractions
(0.7 / 0.7), while L3 combines 255 leaves and learning rate 0.02 with the larger ones (0.9 / 0.8) and can cost more
per round; nothing was timed for it. The stored 255-leaf fits (frozen other parameters) took @@R255_SEL@@ (selectors)
and @@R255_REF@@ (refits) times the 127-leaf fits on ASHRAE.

On the machine as it was during the smoke test (100% CPU load from other jobs) the same fits ran @@SLOW_MAIN@@ times
slower on ASHRAE and @@SLOW_EXT@@ times slower on CU-BEMS than the stored ones. At that load the full run would take
days, and the 5,400 s guard would be hit (Section 8).

## 10. Hashes of the delivered files (sha256sum at assembly time)

@@HASHES@@
