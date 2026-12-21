# Amendments after the registration commit

## 2026-12-20 16:35 +0800: foundation stage on a second workstation

The foundation-model stage of the prospective validation (and two further GPU tasks) is executed on a second
workstation. The dated amendment is the last entry of `prospective_validation/PROTOCOL.md`. No forecast-window target
has been decoded at this commit, and no foundation forecast exists yet. The table of the README lists the hashes of
the registration commit; the files changed or added by this commit are:

| file | sha256 |
|---|---|
| `prospective_validation/PROTOCOL.md` | `cf469b6ff1b6bdfc08a80ce65b1730d7d11e192746cff6bfd523aef14fba6e0b` |
| `prospective_validation/runner_hash_log.csv` | `330f82a7e312d8fcd065322020d1eff7ef4e0c4f20db993d3994ce2dbe64b8fd` |
| `second_workstation/PACKAGE_INFO.json` | `ee1cdeadd758ee76e4b345e79c86c0bee63380cd51f2948af05e6d0e1ecd75a9` |
| `second_workstation/README_zh.md` | `f25deedd847d615c424734a80c53c751f4df15ec2701014ce56afb1702ef313e` |
| `second_workstation/build_package.py` | `4b4c61c4f80d46717791cf3b77221db776edadbcfbfa488b239dbea0a7411e77` |
| `second_workstation/collect_results.py` | `5467414847c934db81aa6c7c85248219006e0d1bfb9b06a9f4e84a0430cf6dc2` |
| `second_workstation/import_school_results.py` | `53e78777c80a73080af6146f4e137486dbb76966d2020f3e83c60c8fe82951c5` |
| `second_workstation/launch.py` | `95b1f812877e2074459323233bf9d313c9d5e82be2217636c929308fd85eb9bf` |
| `second_workstation/school_runner.py` | `74e5f36b56b43f521126ec0bf38dc454ab6aee677a179778459bf3e61643765d` |
| `second_workstation/setup_school.py` | `c111477fb8ad318b94d14784d6a4990e5c75b46a41b18a6e7e340432c8b53784` |

## 2026-12-21 20:40 (GMT+8) - forecast hash manifest sealed, before any forecast-window target is decoded
- The Chronos-2 / TimesFM 3.0 forecasts of C22, OSL and BNC came back from the second workstation (126 of 126 jobs,
  RTX 3090, no failure). Their hashes at arrival are in `prospective_validation/foundation_forecast_arrival_hashes.csv`.
- The CPU expert files were checked against `cpu_expert_hash_manifest_v2_with_exante.csv` (120 of 120 identical);
  the assemble stages were run unchanged (code hashes as registered).
- `score_t1a.py seal` listed 495 forecast files (C22 51, OSL 204, BNC 240):
  `prospective_validation/forecast_hash_manifest.csv` (sha256 29ef9ba7...), `prospective_validation/manifest_seal.json`.
- Scoring (`score_t1a.py score`) runs once, after this commit has been pushed.

## 2026-12-21 20:45 (GMT+8) - the one scoring run
- `score_t1a.py score` ran once, 20:41:29-20:45:47, after commit 9c3724e had been pushed. Receipt and summary tables:
  `prospective_validation/results/` (scoring_receipt.json, T1A_rmsle.csv, T1A_contrasts.csv, T1A_bnc_strata.csv,
  T1A_energy.csv). Nothing was changed after scoring.
