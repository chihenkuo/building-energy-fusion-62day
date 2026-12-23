# J. Choice between the tree-weighted rule L4 and the equal-weight rule E4 (post hoc, 2026-12-23)

Question: when is E4 better than L4, and can the choice be made before the origin?

- Input: stored squared errors of the five validation data sets (17 origins, three weather settings). No forecast was
  changed and no rule was selected or tuned on these data. The analysis was made after all scores were known.
- Diagnostic: RMSLE of the weekly profile S divided by the RMSLE of LightGBM L, (a) in the scored window (descriptive)
  and (b) in the previous window of the same portfolio (known at the origin; April, July and October origins only).
- Observed weather, (a): L4 better at 9 of 9 origins with ratio >= 1, E4 better at 6 of 8 origins with ratio < 1.
  Observed weather, (b): the previous ratio points to the better rule in 8 of 12 cases (3 of 6 for E4, 5 of 6 for L4).
- Gain over L under observed weather: L4 positive at 17 of 17 origins (smallest 2.7%), E4 at 13 of 17 (smallest -12.0%).
  Ex-ante weather: 17 of 17 and 14 of 17. Proxy weather: L4 14 of 17 (smallest -1.8%), E4 12 of 17.
- Reading used in the manuscript (Section 5.3): L4 is the default because the previous window is a weak guide; the text
  states that the comparison across origins was made after scoring.
- Files: `choose_rule.py`, `outputs/by_window.csv`, `outputs/summary.txt`, `outputs/g14_bdg2017.csv`.
