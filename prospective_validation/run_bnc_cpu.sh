#!/bin/bash
# CPU stages of the BNC data set: prepare (history before each origin) and three-seed tree/hurdle fits.
cd "$(dirname "$0")"
PY="../../.venv-stage2/Scripts/python.exe"
run_fit () { "$PY" -X utf8 -u bnc_runner.py fit --origin "$1" --meters "$2" > "logs/bnc_$1_fit_m${2//,/}.log" 2>&1 || echo "FAILED fit $1 $2"; }
run_fit 2017-01-01 0 & run_fit 2017-01-01 1,3 & wait
echo "2017-01-01 fits: $(grep -h FIT_DONE logs/bnc_2017-01-01_fit_m*.log | wc -l) meter types done"
for o in 2017-04-01 2017-07-01 2017-10-01; do
  "$PY" -X utf8 -u bnc_runner.py prepare --origin $o > logs/bnc_${o}_prepare.log 2>&1 || { echo "FAILED prepare $o"; exit 1; }
  tail -n 1 logs/bnc_${o}_prepare.log
  run_fit $o 0 & run_fit $o 1,2,3 & wait
  echo "$o fits: $(grep -h FIT_DONE logs/bnc_${o}_fit_m*.log | wc -l) meter types done"
done
echo ALL_BNC_CPU_DONE
