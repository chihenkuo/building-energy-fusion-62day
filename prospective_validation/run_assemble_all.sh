#!/bin/bash
# Assemble stages of T1-A after the foundation forecasts returned from the second workstation (2026-12-21).
# Reads history and forecasts only; writes outputs_*/sealed/ and outputs_*/forecast_hash_manifest.csv.
cd "$(dirname "$0")"
PY="../../.venv-stage2/Scripts/python.exe"
set -o pipefail
"$PY" -X utf8 -u portfolio_runner.py assemble --dataset cofactor --origin 2022-01-01 > logs/cofactor_2022-01-01_assemble.log 2>&1 || { echo "FAILED cofactor"; exit 1; }
tail -n 1 logs/cofactor_2022-01-01_assemble.log
for o in 2022-01-01 2022-04-01 2022-07-01 2022-10-01; do
  "$PY" -X utf8 -u portfolio_runner.py assemble --dataset oslo --origin $o > logs/oslo_${o}_assemble.log 2>&1 || { echo "FAILED oslo $o"; exit 1; }
  tail -n 1 logs/oslo_${o}_assemble.log
done
for o in 2017-01-01 2017-04-01 2017-07-01 2017-10-01; do
  "$PY" -X utf8 -u bnc_runner.py assemble --origin $o > logs/bnc_${o}_assemble.log 2>&1 || { echo "FAILED bnc $o"; exit 1; }
  tail -n 1 logs/bnc_${o}_assemble.log
done
echo ALL_ASSEMBLED
