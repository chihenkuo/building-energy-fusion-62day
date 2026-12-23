#!/bin/bash
# T2-4 chain (author's decision of 2026-12-20: option C, reproduction check first, start after the existing GPU queues).
# Order: wait for the T1-A queue and the scenario-X queue -> reproduction check (seed 20261009, one origin per data
# set) -> rule of CHANGES.md applied by judge_reproduction.py -> STOP if it fails -> extra seeds of all sixteen
# families -> tuning grid (LSTM, TSMixer, xLSTM, PatchTST) -> per-job selection on pre-origin validation loss ->
# two extra seeds of the selected configurations.  Nothing is scored on the tuning grid here; scoring is a separate,
# later step (score_deep.py), run by hand after the selection file exists.
cd "$(dirname "$0")" || exit 1
PY="../../.venv-timeseries/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1
log(){ echo "$(date '+%F %T') $*"; }
RETRO="../T1B_scenario/logs/gpu_retro_exante.log"
log "waiting for the scenario-X foundation queue (which itself waits for the T1-A queue and the other training job)"
until grep -q "ALL_RETRO_EXANTE_FOUNDATION_DONE\|FAILED" "$RETRO" 2>/dev/null; do sleep 180; done
log "earlier GPU queues have ended: $(tail -n 1 "$RETRO" | tr -d '\r')"

log "STEP 1 reproduction plan (112 jobs, about 2.3 GPU-hours)"
PLAN=queue_plan_repro.csv bash run_queue.sh; code=$?
[ $code -eq 0 ] || { log "CHAIN_STOPPED: reproduction queue ended with failures (exit $code)"; exit 1; }
"$PY" -X utf8 -u check_reproduction.py --save > logs/check_reproduction.log 2>&1 < /dev/null || { log "CHAIN_STOPPED: check_reproduction.py failed, see logs/check_reproduction.log"; exit 1; }
table=$(ls -t reproduction_checks/*.csv | head -n 1)
"$PY" -X utf8 -u judge_reproduction.py "$table" > logs/judge_reproduction.log 2>&1 < /dev/null
if [ $? -ne 0 ]; then log "CHAIN_STOPPED: REPRODUCTION_NEEDS_INSPECTION, see logs/judge_reproduction.log"; exit 1; fi
log "REPRODUCTION_PASSED ($table)"

log "STEP 2 extra seeds 20261010 and 20261011 of all sixteen families (768 jobs)"
PLAN=queue_plan.csv bash run_queue.sh; code=$?
[ $code -eq 0 ] || { log "CHAIN_STOPPED: extra-seed queue ended with failures or folders to inspect (exit $code)"; exit 1; }

log "STEP 3 tuning grid c1..c7 at the selection seed (672 jobs)"
[ -f queue_plan_grid.csv ] || { log "CHAIN_STOPPED: queue_plan_grid.csv missing"; exit 1; }
PLAN=queue_plan_grid.csv bash run_queue.sh; code=$?
[ $code -eq 0 ] || { log "CHAIN_STOPPED: grid queue ended with failures or folders to inspect (exit $code)"; exit 1; }

log "STEP 4 per-job selection on the pre-origin validation loss (no prediction, target or score is opened)"
"$PY" -X utf8 -u select_config.py --family LSTM TSMixer xLSTM_mLSTM PatchTST > logs/select_config.log 2>&1 < /dev/null || { log "CHAIN_STOPPED: select_config.py failed"; exit 1; }
sha256sum tuning_selection.csv >> logs/select_config.log
"$PY" -X utf8 -u make_queue_plan.py --stage tuned_seeds --selection tuning_selection.csv > logs/plan_tuned_seeds.log 2>&1 < /dev/null || { log "CHAIN_STOPPED: tuned-seed plan failed"; exit 1; }

log "STEP 5 two extra seeds of the selected configurations"
PLAN=queue_plan_tuned_seeds.csv bash run_queue.sh; code=$?
[ $code -eq 0 ] || { log "CHAIN_STOPPED: tuned-seed queue ended with failures or folders to inspect (exit $code)"; exit 1; }
log "T24_CHAIN_COMPLETE (predictions only; scoring not yet run)"
