# T1-C. Measurement-and-verification baseline (TOWT) as a native-unit expert, and fusion in native units

Registered 2026-12-20 (UTC+8) before any TOWT forecast was produced or scored.

## Hypothesis
If hourly use is modelled in native units with the time-of-week-and-temperature (TOWT) regression that M&V practice
uses as its baseline model, and the experts are averaged in native units, then the 62-day energy total and the
stream-level NMBE are closer to zero than with the log-space fusion E4, because least squares in native units estimates
a conditional mean, whereas exp(z) - 1 of a log-space forecast and a geometric mean both lean towards the median
(Gneiting 2011; Manning and Mullahy 2001). The expected price is a higher RMSLE.

## TOWT expert W (fixed; follows the LBNL RMV2.0 source `R/towt_baseline.R`, read on 2026-12-20)
- Interval 60 min: 168 time-of-week levels. Baseline period: the last 8,760 h before the origin (complete cases of load
  and air temperature). Temperature knots 40, 55, 65, 80, 90 degF (4.44, 12.78, 18.33, 26.67, 32.22 degC); the upper
  knot is dropped while fewer than 20 training temperatures exceed it and the lowest knot while fewer than 20 lie below
  it (at least one knot is kept). Basis: min(T, k1), clipped differences between knots, max(T - kn, 0).
- Occupancy: ordinary regression of load on min(T - 50 degF, 0) and max(T - 65 degF, 0); a time-of-week level is
  "occupied" if more than 65% of its residuals are positive; if at most two levels qualify, all are unoccupied.
- Separate regressions for occupied and unoccupied levels: one coefficient per time-of-week level plus the temperature
  basis, no intercept. Time weighting with timescale 14 days: centres spaced evenly from the first to the last training
  hour (ceil(span / 14 d) + 1 centres), weights 14^2 / (14^2 + d^2) with d in days; the forecast is the weighted average
  of the centre-specific predictions with the same weight function evaluated at the forecast time. Forecasts < 0 are
  set to 0.
- Declared details that the source leaves open: a forecast hour whose time-of-week level has no training data takes
  the training mean of that hour of day; a missing forecast temperature is interpolated linearly inside the window
  (if the whole window is missing, the training mean temperature of that hour of day is used); a stream with fewer
  than 672 complete training hours has no TOWT forecast and receives exp(L) - 1 (the same convention as the frozen
  fallback). Native history is recovered as exp(z) - 1 from the stored float32 log panels.

## Fusions in native units (fixed set)
- E4n = mean of exp(L)-1, exp(S)-1, exp(C)-1, exp(T)-1 (isolates the effect of the fusion space).
- E5n = mean of the same four and W.
- E3w = mean of exp(L)-1, exp(S)-1 and W (no foundation model, CPU only).
- W alone.
Controls already available: log-space E4 and L; ratio calibration (experiment D). A Tweedie-objective LightGBM is a
Tier 2 control and is not part of this registration.

## Read-outs
Portfolio energy bias, median stream NMBE, share of streams with |NMBE| <= 10%, share inside the Guideline 14 hourly
limits, median CV(RMSE); RMSLE of log1p(native forecast). Both weather settings.

## Evidence levels
- Retrospective (outcomes already seen): BDG2 2017 and COFACTOR 2021, four origins each.
- Prospective: C22, OSL and BNC, provided the four forecasts above are listed in the T1-A hash manifest before the
  scoring run (PROTOCOL.md, section 4).

## Retrospective result (2026-12-20; BDG2 2017 and COFACTOR 2021, outcomes already seen)
Files: `outputs/towt_retro_summary.txt`, `outputs/towt_retro_*.csv`. Observed weather, mean of four origins.
- TOWT alone (W): portfolio energy bias of BDG2 electricity -0.8% (E4 -9.1%, L -12.4%), steam +0.2% (E4 -18.3%),
  chilled water -2.5% (E4 -38.3%), hot water +19.2% (E4 -41.4%); COFACTOR +1.2% (E4 -9.1%). Share of streams with
  |NMBE| <= 10%: BDG2 electricity 70.2% (E4 58.8%, L 47.5%); COFACTOR 54.0% (E4 42.0%). RMSLE of W: BDG2 1.0852
  (E4 0.9666, L 1.1188); COFACTOR 0.3410 (E4 0.3273, L 0.3452). The hypothesis holds for W: totals are much closer to
  zero bias and the log-space error is higher than that of E4 (while still below L on BDG2).
- E3w (L, S, W in native units): BDG2 RMSLE 1.0467, electricity bias -5.0%; COFACTOR RMSLE 0.3200, bias -5.2%.
- E4n and E5n (native mean including the two foundation models): the stream-level read-outs improve (BDG2 median NMBE
  3.9 and 3.1 against 5.8 for E4; share within 10% 48.2 and 51.0 against 46.3), but the portfolio totals are destroyed
  by a few streams on which Chronos-2 or TimesFM 3.0 produce explosive long-horizon forecasts (13 to 72 streams per
  origin with a forecast total above 100 times the observed total). The log-space mean damps such values, the
  arithmetic mean does not. On COFACTOR no explosion occurs and E5n has the lowest RMSLE (0.3128).
- Under proxy weather W loses most of its advantage on COFACTOR (share within 10%: 8.5%), as expected for a
  temperature-driven model.
- Signed portfolio biases of different origins partly cancel; the mean absolute bias over origins is reported too.

## Addendum registered 2026-12-20 after the retrospective result and before any unseen target was read: guarded fusions
Finding above: rare explosive forecasts of a single expert dominate energy totals. Two guarded arms are added. They
are post hoc for BDG2 2017 and COFACTOR 2021 and prospective for C22, OSL and BNC.
- Cap of stream i: twice the largest hourly value observed in the last 8,760 h before the origin, cap_i = log1p(2 max y).
  Streams without any observation in that period have no cap.
- Guarded expert forecast: min(forecast, cap_i), applied to L, S, C, T (log space) and to W (native, 2 max y).
- E4g = log-space mean of the guarded L, S, C, T. E5g = native-unit mean of the guarded exp(L)-1, exp(S)-1, exp(C)-1,
  exp(T)-1 and W.
- Read-outs as above. RMSLE contrasts added to the T1-C family: E4g vs E4 and E5g vs E4 (family of six).

## Retrospective run of the guarded rules and characterisation of forecasts above the cap (started 2026-12-20 09:25 +0800)
Script `score_guard_retro.py` (post hoc for BDG2 2017 and COFACTOR 2021, as declared in the addendum). It applies the
registered cap to the sealed retrospective forecasts, writes E4g and E5g next to E4 and E5n, and lists for every
expert the streams with at least one forecast hour above the cap (number of hours, first hour, largest ratio to the
largest historical value). Purpose of the second part: find out where the explosive forecasts come from instead of
only guarding against them. Nothing is selected from these numbers; the cap constant stays as registered.

## Retrospective result of the guarded rules (2026-12-20 09:57 +0800; post hoc; outputs/guard_retro_summary.txt)
- RMSLE, four-origin mean, observed weather: BDG2 2017 E4 0.9666, E4g 0.9628, E5n 1.0533, E5g 1.0032 (W 1.0852, L 1.1188);
  COFACTOR 2021 E4 0.3273, E4g 0.3273, E5n 0.3128, E5g 0.3126. The guard never raised the RMSLE.
- Portfolio energy bias, observed weather, mean of four origins, E4 / E4g / E5g: BDG2 electricity -9.1 / -9.2 / -4.6%,
  steam -18.3 / -18.6 / -8.4%, chilled water -38.3 / -38.3 / -24.8%, hot water -41.4 / -41.6 / -18.0%; COFACTOR
  -9.1 / -9.1 / -5.0%. Without the guard the native-unit means E4n and E5n are useless as totals (bias of 1e7 % and
  more) because of very few streams.
- Under proxy weather the unguarded log-space E4 had an electricity bias of +1.6% with a mean absolute bias of 17.0%
  over the origins (one origin was distorted by a single stream); with the guard -8.1% and 8.1%.
- First look at the forecasts above the cap: they occur for Chronos-2 (5 to 21 BDG2 streams per origin), TimesFM 3.0
  (4 to 8), LightGBM (4 to 9) and, rarely, TOWT (3). The ratio statistics of the first run mixed two situations: a
  stream without any positive reading in the last 8,760 h has a cap of zero, so every positive forecast counts as
  "above the cap" (this is where LightGBM appears), and streams with positive history whose forecast is far beyond
  anything observed (the explosive forecasts of Chronos-2). The script now stores the historical maximum and the
  largest forecast, and the rerun separates the two (outputs/guard_retro_above_cap_classes.csv).

## Where the forecasts above the cap come from (2026-12-20 10:36 +0800; outputs/guard_retro_above_cap_classes.csv, guard_retro_summary.txt)
- Streams with positive history and a forecast above 1,000 times their historical maximum: Chronos-2 only, 9
  stream-origins under observed weather and 8 under the proxy, of 9,520 (four origins x 2,380 meters) in BDG2 2017;
  log forecasts up to 36.6 (observed) and 60.7 (proxy); they start between hour 0 and hour 202 and last 200 to 1,370 h;
  six of the nine observed-weather cases are electricity meters of one site (site 8). TimesFM 3.0: largest ratio 84;
  LightGBM: largest ratio 866 with a largest log forecast of 5.1 (small streams, not explosive); TOWT: 3.5.
  COFACTOR 2021: Chronos-2 only, ratios below 5.
- Streams without any positive reading in the last 8,760 h (cap = 0): 6 to 7 stream-origins per expert; their forecasts
  are small (LightGBM at most 2.1 in native units, Chronos-2 and TimesFM practically zero). These explain why
  LightGBM appeared in the first count.
- Consequence for the text: the guard is a protection against rare explosive Chronos-2 forecasts at this horizon, which
  a log-space mean damps (a log forecast of 36 still adds 9 to the log of E4 for that stream) and an arithmetic mean
  does not. Unified three-setting scoring (T1B_scenario/score_retro_all.py) reproduces all guarded numbers.
