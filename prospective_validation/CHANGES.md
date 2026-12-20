# Experiment T1-A: sealed prospective test on unseen data (C22, OSL, BNC)

Protocol, hypothesis, rosters, contrast families and all dated amendments: `PROTOCOL.md` (hash log: `runner_hash_log.csv`).
Status at 2026-12-20 03:14 (UTC+8): CPU stages finished for all windows; foundation forecasts wait for the GPU;
nothing is sealed or scored; no forecast-window target has been decoded.

## Changes made
- `portfolio_runner.py`: the frozen COFACTOR 2021 recipe at a declared origin for COFACTOR Drammen (C22) and the Oslo
  schools (OSL). Stages: roster (Oslo, timestamps only), prepare, tree, hurdle, exante, foundation, assemble.
- `bnc_runner.py`: the frozen BDG2 2017 recipe for the BDG2 buildings outside the competition data (BNC), three seeds.
- `score_t1a.py`: `seal` (hash manifest of every forecast file) and `score` (decodes the targets once, per-stream
  aggregates only). `summarize_t1a.py`: paired cluster bootstrap, sign-flip test, strata, energy end points.
- `run_bnc_cpu.sh`, `run_gpu_queue.sh` (waits for the other training job and an idle GPU), `hash_cpu_experts.py`.

## Why these changes
The sealed pipelines of October 2026 are bound to their own file layouts and release hashes. The runners call the
same frozen functions (feature builders, `training_population_v1.prepare`, `tree_training_v1.fit`,
`hurdle_training_v1.fit`, `sequence_models_v2.foundation_predict`, `finalize`, `predict_history`) on new inputs.

## Checks that were run (all without reading a new target)
- Replay: `portfolio_runner.py` at origin 2021-01-01 reproduces the sealed LightGBM, L+S and hurdle forecasts exactly
  (`cofactor/logs/replay2021_check.txt`), and its assemble stage reproduces the six sealed fusions exactly when fed
  the sealed 2021 foundation forecasts (`logs/replay2021_assemble_check.txt`).
- Regression: the generalised runner reproduces the first script's 2022 CPU outputs file by file.
- BNC assemble: plumbing dry run in a scratch folder with placeholder foundation values (`dryrun_bnc_assemble.py`).
- `summarize_t1a.py --selftest`: the bootstrap reproduces the interval of the October analysis to 1e-9.
- Saved-model forecasts under the ex-ante weather setting: `../T1B_scenario/predict_cpu.py --check` (difference 0).

## How to run
    python portfolio_runner.py {prepare|tree|hurdle|exante|foundation|assemble} --dataset {cofactor|oslo} --origin YYYY-MM-DD
    python bnc_runner.py {roster|prepare|fit|exante|foundation|assemble} --origin YYYY-MM-DD
    python score_t1a.py seal      # after every forecast file exists
    python score_t1a.py score     # once
    python summarize_t1a.py
Smoke test used: BNC steam meters at the January origin (`fit --meters 2`, about 3 min on 2 CPU threads).

## Observed run times (CPU, 2 threads)
C22: tree 81 s, hurdle 141 s. OSL per origin: tree 48-80 s, hurdle 64-500 s. BNC per origin: 5-20 min for the
electricity meters with three seeds (`bnc/fit_receipts_summary.csv`).

## Deviations and declared fallbacks
See the amendments in `PROTOCOL.md`: hurdle fallback H = L on the three BNC steam meters at the January origin
(the frozen head stopped at its own check); negative readings treated as missing (none occurred in the histories);
three seeds for BNC; ex-ante weather as a third setting; TOWT and guarded arms from experiment T1-C.
