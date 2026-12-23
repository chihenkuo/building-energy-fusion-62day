#!/bin/bash
# BDG2 2017 extra seeds, one origin at a time (two in parallel would need about 50 GB of memory).
cd "$(dirname "$0")"
PY="../../.venv-stage2/Scripts/python.exe"
# the January run started by the first driver is still alive; wait for it to end
while powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.Name -like 'python*' -and \$_.CommandLine -like '*run_bdg_seeds.py 2017-01-01*' }).Count" | tr -d '\r ' | grep -qv '^0$'; do sleep 120; done
echo "$(date '+%F %T') January process ended"
for o in 2017-01-01 2017-04-01 2017-07-01 2017-10-01; do
  "$PY" -X utf8 -u run_bdg_seeds.py $o >> "logs/seeds_$o.log" 2>&1 || echo "$(date '+%F %T') FAILED $o"
  echo "$(date '+%F %T') origin $o: $(ls bdg2017/$o/meter*_seed2026101[01].parquet 2>/dev/null | wc -l) of 8 files"
done
echo "$(date '+%F %T') ALL_SEEDS_DONE"
