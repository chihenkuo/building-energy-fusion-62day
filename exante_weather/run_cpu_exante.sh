#!/bin/bash
# Scenario-X forecasts of the CPU experts (saved LightGBM and hurdle models, TOWT). No refit, no target.
cd "$(dirname "$0")"
PY="../../.venv-stage2/Scripts/python.exe"
for spec in "cofactor2021 2021-01-01" "cofactor2021 2021-04-01" "cofactor2021 2021-07-01" "cofactor2021 2021-10-01" "C22 2022-01-01" \
            "OSL 2022-01-01" "OSL 2022-04-01" "OSL 2022-07-01" "OSL 2022-10-01" "BNC 2017-01-01" "BNC 2017-04-01" "BNC 2017-07-01" "BNC 2017-10-01" \
            "bdg2017 2017-01-01" "bdg2017 2017-04-01" "bdg2017 2017-07-01" "bdg2017 2017-10-01"; do
  "$PY" -X utf8 -u predict_cpu.py $spec 2>&1 | grep "WROTE\|Error\|Traceback" | cut -c1-200
  (cd ../T1C_towt && PYTHONIOENCODING=utf-8 python run_towt.py $spec --exante 2>&1 | tail -n 1 | cut -c1-150)
done
echo ALL_CPU_EXANTE_DONE
