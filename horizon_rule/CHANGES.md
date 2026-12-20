# H. Horizon-aware fixed fusion rule (DRAFT registration, 2026-12-20; approved in principle by the author)

Status when this file was written: no energy value of COFACTOR 2022 and no meter reading of any BDG2 site outside the
16 competition sites has been decoded by any analysis. BDG2 raw files are being downloaded but are unread.

## Hypothesis (Tier 1)
If the fusion weight moves from the history-based experts (S, C, T) towards the weather-driven experts (L, H) as the
forecast distance grows, then the 62-day error is lower than that of both E4 and H4 in every portfolio, because the
information in the 672-h context decays with lead time while the error of the weather-driven experts is flat over the
horizon. Development evidence (available before the 2017/2021 tests): in ASHRAE 2016 the hurdle expert changed the
log-space MSE of E4 by +0.1% (days 1-7), -2.2% (days 8-28) and -6.2% (days 29-62).

## Constraints fixed now
- Fixed weights only (no learned gate, no fitting on target-year outcomes); at most one shape constant.
- The rule and its constant are chosen on DEVELOPMENT data only (ASHRAE 2016, CU-BEMS 2019, COFACTOR 2020) from a small
  candidate family declared before selection; BDG2 2017 and COFACTOR 2021 outcomes have already been seen, so results
  on them are reported as retrospective.
- Prospective test: COFACTOR January 2022 (26 buildings) and, if confirmed to exist, the BDG2 sites that are not part
  of the GEPIII competition data. The final rule is hash-sealed with its forecasts before those targets are read.
- Candidate family, selection criterion and final rule: to be completed after the literature review (2A, Q5) and
  before any untouched target is decoded.

## Candidate family and selection criterion (completed 2026-12-20, before `select_ha_dev.py` was first run and before any untouched target was decoded)
- Rule HA_D: f(h) = a(h) L + (1 - a(h)) mean(S, C, T) in log space, a(h) = 0.25 + 0.375 min(1, h / (24 D)), h = 0..1487.
  At h = 0 the rule equals E4 (weight 0.25 on LightGBM); from day D onwards it equals L4 = 1/2 L + 1/2 E4 (weight 0.625).
  The hurdle model is not used (experiment B: H4 and L4 are equivalent).
- Candidates: D in {7, 14, 28} days. No other shape, end point or expert subset is tried.
- Criterion: smallest mean over the three development datasets of RMSLE(HA_D) / RMSLE(E4), each RMSLE being the
  equal-origin mean under observed weather; ties go to the larger D.
- Development origins that have stored forecasts of all four experts: ASHRAE 2016-06-01, 07-01, 08-01; CU-BEMS 2019
  (four origins); COFACTOR 2020 (four origins).
- Demotion: after the literature review this rule is registered as Tier 2 (lead-time-dependent blending has precedent in
  solar forecasting; it is an ensemble strategy, not a new model).
- Prospective test (sealed protocol in `T1A_unseen/PROTOCOL.md`): HA_D against E4 and against L4 on the untouched data.
  Results on BDG2 2017 and COFACTOR 2021 are labelled retrospective.

## Selection result (2026-12-20, `select_ha_dev.py`, outputs in `outputs/`)
- Criterion values (mean ratio to E4): HA7 0.9677, HA14 0.9660, HA28 0.9663 (L4 0.9711). Selected D = 14 days.
- Development RMSLE (equal-origin mean, observed weather), E4 / L4 / HA14: ASHRAE 2016 0.9829 / 1.0076 / 1.0017;
  CU-BEMS 2019 0.3442 / 0.3434 / 0.3430; COFACTOR 2020 0.3518 / 0.3134 / 0.3104.
- Reading to report as is: HA14 was at least as accurate as L4 in all three development datasets, but it was less
  accurate than E4 on ASHRAE 2016 (+1.9%). The hypothesis "lower than both E4 and L4 in every portfolio" therefore
  already has one development exception; the prospective test below decides whether the rule is worth recommending.
- FINAL RULE (frozen): HA14, a(h) = 0.25 + 0.375 min(1, h / 336).
