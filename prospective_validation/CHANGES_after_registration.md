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

## GitHub registration push (2026-12-21)
- Private repository `chihenkuo/building-energy-fusion-62day` created; commits 64ee888 and c1a68b8 pushed to `main`
  at 20:00 (GMT+8, the time GitHub records in the repository activity). `PROTOCOL.md` in the repository is
  byte-identical to this folder's copy (sha256 cf469b6f...); the four runners/scorers are identical too.
- Record: `logs/github_push_log.csv`. Still to come, in this order: arrival of the foundation forecasts from the second
  workstation, the assemble stages, `score_t1a.py seal`, commit + push of the forecast hash manifest, then
  `score_t1a.py score` once.

## Seal, push and the one scoring run (2026-12-21)
- 20:38-20:40 assemble stages (C22 1, OSL 4, BNC 4 origins), code hashes as registered; CPU expert files 120/120
  identical to the sealed list. 20:40:53 `score_t1a.py seal`: 495 forecast files, manifest sha256 29ef9ba7...
- 20:41 commit 9c3724e (manifest, seal, arrival hashes of the foundation forecasts) pushed to GitHub (private repo).
- 20:41:29-20:45:47 `score_t1a.py score`, the only decoding of the forecast windows; `summarize_t1a.py` afterwards.
  No negative or non-finite reading in any window. BNC: site Robin (one meter) has no reading in any of the four
  windows, so 12 site clusters (130 buildings) enter; the three new sites all have readings.
- Primary end points, observed weather (gain of the candidate over the control, 95% Bonferroni interval, sign-flip p):
  C22 January (26 buildings): E4 vs L +8.5% [-14.1, 28.2] p=0.32; L+S vs L +16.0% [1.9, 26.9]; L4 vs L +12.0%
  [-0.0, 21.6]; HA14 vs L +11.8% [-1.4, 23.0]; W vs L +26.7% [9.1, 41.8]; E5n vs E4 +8.7% [5.6, 11.2].
  OSL four origins (38 buildings): E4 vs L +2.0% [-12.1, 20.4] p=0.94; L4 vs L +9.7% [2.7, 18.1]; HA14 vs L +10.3%
  [2.8, 19.3]; HA14 vs L4 +0.7% [-0.1, 1.6]; T1-C arms not different from E4.
  BNC four origins (12 sites): E4 vs L +29.8% [5.2, 51.4] p<0.001; E3 vs L +27.3%; L+S vs L +21.4%; L4 vs L +18.4%;
  HA14 vs L +19.6%; HA14 vs E4 -14.6% [-46.0, -0.7]; E4 vs L+S +10.8% [3.8, 25.3]; E5n vs E4 -18.0% [-58.2, 1.0].
- Ex-ante weather gives the same pattern (L RMSLE +11% on C22, +3% on OSL, +1% on BNC relative to observed weather).
- Files: `scores/T1A_summary.txt`, `T1A_rmsle.csv`, `T1A_contrasts.csv`, `T1A_bnc_strata.csv`, `T1A_energy.csv`.
