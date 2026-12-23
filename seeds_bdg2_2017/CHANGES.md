# F / T2-3. Seed variation of the BDG2 2017 tree experts (registered 2026-12-20 before any run)

Reviewer 2 notes that the BDG2 results use one seed. The COFACTOR results already use seeds 20261009, 20261010 and
20261011. This experiment refits the BDG2 2017 LightGBM and hurdle models with the two further seeds of that fixed list.

- Nothing is re-selected: the boosting rounds stored in the sealed fit receipts are reused; the frozen training
  population, covariates, parameters (`source_parameters('lgb', 127, ...)`, hurdle head `stage3/matched_hurdle`) and
  forecast covariates are read from the sealed pipeline folders.
- Code check before the production run: the refit path is run with the ORIGINAL seed 20261009 on one meter type and must
  reproduce the sealed forecast (tolerance 1e-12).
- Read-outs: RMSLE of L, H and of every fusion with each single seed (mean and standard deviation over seeds) and with
  the three-seed mean, on the same sealed S, C and T forecasts; the seed-averaged numbers replace the single-seed
  numbers in the revised tables, and the single-seed numbers of the submitted version are kept for comparison.
- These are outcomes that have been seen (retrospective); no model, weight or rule is chosen from them.

## Run log
- 2026-12-20 02:55 (UTC+8): the first driver ran two origins in parallel; the two processes already held 13 and 16 GB
  after loading and would have approached the free memory of the machine during fitting. The April process was stopped
  before any forecast was written (nothing to clean) and the origins now run one at a time (run_seeds_sequential.sh).

## Result (2026-12-20 09:11 +0800; retrospective, outcomes already seen; scripts score_seeds.py, summarize_seeds.py; outputs/seed_*.csv, seed_summary.txt)
- Check: the fusions recomputed with seed 20261009 equal the sealed fusions (largest absolute difference 1.8e-15).
- All 32 refits finished (4 origins x 4 meter types x 2 further seeds for L and for both hurdle heads); the rounds of the
  sealed fits were reused, nothing was re-selected.
- RMSLE, observed weather, seeds 20261009 / 20261010 / 20261011 (mean, sd with ddof 1):
  January L 1.2048 / 1.2071 / 1.2136 (1.2085, 0.0046); E4 0.9580 / 0.9581 / 0.9595 (0.9585, 0.0008);
  four-origin L 1.1188 / 1.1177 / 1.1192 (1.1186, 0.0008); E4 0.9666 / 0.9664 / 0.9668 (0.9666, 0.0002);
  H4 0.9698 / 0.9704 / 0.9716; L4 0.9710 / 0.9703 / 0.9714; HA14 0.9563 / 0.9557 / 0.9568.
- Gain of E4 over the LightGBM of the same seed: January 20.49 / 20.63 / 20.94% (mean 20.69, sd 0.23); four-origin
  13.60 / 13.54 / 13.62% (mean 13.59, sd 0.04). Proxy weather: January mean 19.37% (sd 0.36), four-origin 12.20% (0.15).
- Three-seed mean models: L 1.1162 and E4 0.9664 (four-origin), gain 13.42%.
- Reading: seed variation of the tree experts is one to two orders of magnitude smaller than the differences between
  methods; no ranking among L, L+S, E3, E4 changes with the seed. H4 against L4 stays within 0.1% at the four-origin
  end point for every seed. Paired intervals by seed variant: outputs/seed_paired_intervals.csv (running at the time
  of writing).
