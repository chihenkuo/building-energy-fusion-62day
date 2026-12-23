#!/bin/bash
# T2-4 stage (b), LightGBM part: CPU queue for the equal-budget grid L0..L7 (design ../TUNING_PROPOSAL.md, Sections 4-6).
#
#   bash run_lgb_queue.sh A        # phase A: all selectors (8 configurations, seed 20261009)      -> lgb_plan_A.csv
#   bash run_lgb_queue.sh B        # phase B: per-job selection on the pre-origin validation metric -> lgb_tuning_selection.csv
#   bash run_lgb_queue.sh C        # phase C: refits (all eight configurations at seed 20261009; seeds 20261010 and
#                                  #          20261011 for L0 and for the selected configuration)  -> lgb_plan_C.csv
#   bash run_lgb_queue.sh ALL      # A, then B, then C; stops at the first phase that is not complete
#   PLAN=file.csv bash run_lgb_queue.sh PLAN     # run the batches of an explicit plan (tests)
#
# Environment
#   PARALLEL=1|2     processes at a time (default 1; never more than 2).  Every process uses the frozen 2 threads.
#   DRY_RUN=1        list the state of every job (FINISHED / TODO / NEEDS_INSPECTION / BLOCKED_NO_SELECTOR); fits nothing
#   MIN_FREE_GB=24   a batch is started only while at least this much physical memory is free (0 = no check);
#                    one ASHRAE process peaks at roughly 8-12 GB while it loads a prepared origin
#   MAX_FAILED=3     no new batch is started after this many failed batches
#   BUDGET_SECONDS   wall-clock guard per fit passed to run_lgb_grid.py; unset = the original 5,400 s of both bindings.
#                    A fit that exceeds it is stopped by the original adapter (failure.json, folder then needs inspection).
#                    The guard has no effect on a finished fit; raise it if the machine is busy (see CHANGES.md).
#
# Behaviour
#   * one batch = one process = one (data set, origin, meter type); its jobs run one after another in that process;
#   * finished jobs (lgb_grid_result.json exists) are skipped; a job folder without that file is never re-run or
#     overwritten: it is reported as NEEDS_INSPECTION and left untouched;
#   * phase B never overwrites lgb_tuning_selection.csv and logs its SHA-256; it refuses unless phase A is complete;
#   * CPU only: CUDA_VISIBLE_DEVICES=-1; nothing here scores a prediction (score_lgb_grid.py is run by hand afterwards).
cd "$(dirname "$0")" || exit 1
PY="../../../.venv-stage2/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1      # never create __pycache__ files next to the original sources
export CUDA_VISIBLE_DEVICES=-1        # the GPU belongs to other jobs
PHASE="${1:-}"
PARALLEL="${PARALLEL:-1}"
MIN_FREE_GB="${MIN_FREE_GB:-24}"
MAX_FAILED="${MAX_FAILED:-3}"
mkdir -p logs
log(){ echo "$(date '+%F %T') $*"; }
case "$PARALLEL" in 1|2) ;; *) log "PARALLEL must be 1 or 2"; exit 2;; esac
case "$PHASE" in A|B|C|ALL|PLAN) ;; *) log "usage: bash run_lgb_queue.sh A|B|C|ALL   (or PLAN=file.csv bash run_lgb_queue.sh PLAN)"; exit 2;; esac

free_gb(){ powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)" < /dev/null 2>/dev/null | tr -d '\r '; }
wait_for_memory(){
  [ "$MIN_FREE_GB" = "0" ] && return 0
  local told=0 f
  while true; do
    f=$(free_gb)
    [ "${f:-0}" -ge "$MIN_FREE_GB" ] && return 0
    [ $told -eq 0 ] && { log "waiting: ${f:-?} GB physical memory free, need $MIN_FREE_GB GB before the next batch"; told=1; }
    sleep 60
  done
}

run_batch(){    # batch_id stage dataset origin meter root job...
  local batch_id="$1" stage="$2" dataset="$3" origin="$4" meter="$5" root="$6"; shift 6
  local name="${batch_id}_${stage}_${dataset}_${origin}_meter${meter}" code
  local args=("$stage" --dataset "$dataset" --origin "$origin" --meter "$meter" --root "$root")
  if [ "$stage" = "selector" ]; then args+=(--config "$@"); else args+=(--pair "$@"); fi
  [ -n "${BUDGET_SECONDS:-}" ] && args+=(--budget-seconds "$BUDGET_SECONDS")
  log "START $name jobs=$#"
  "$PY" -X utf8 -u run_lgb_grid.py "${args[@]}" >> "logs/$name.log" 2>&1 < /dev/null
  code=$?
  log "END $name exit=$code (0 finished, 1 failed, 3 needs inspection, 4 no selector) log=logs/$name.log"
  return $code
}

run_plan(){     # plan file
  local plan="$1" total=0 started=0 skipped=0 failed=0 inspect=0 running=0 code state
  [ -f "$plan" ] || { log "no plan file $plan"; return 1; }
  log "PLAN $plan sha256=$(sha256sum "$plan" | cut -c1-64) parallel=$PARALLEL dry_run=${DRY_RUN:-0}"
  reap(){ wait -n; code=$?; running=$((running-1)); if [ $code -eq 3 ]; then inspect=$((inspect+1)); elif [ $code -ne 0 ]; then failed=$((failed+1)); fi; }
  local lines line
  mapfile -t lines < <(tail -n +2 "$plan" | tr -d '\r')      # read the whole plan first: no reader process is alive during the batches
  for line in "${lines[@]}"; do
    IFS=, read -r batch_id phase stage dataset origin meter group n_jobs root jobs <<< "$line"
    total=$((total+1))
    read -r -a tokens <<< "$jobs"
    args=("$stage" --dataset "$dataset" --origin "$origin" --meter "$meter" --root "$root")
    if [ "$stage" = "selector" ]; then args+=(--config "${tokens[@]}"); else args+=(--pair "${tokens[@]}"); fi
    state=$("$PY" -X utf8 run_lgb_grid.py "${args[@]}" --dry-run < /dev/null 2>&1)
    n_todo=$(grep -c '| TODO ' <<< "$state"); n_bad=$(grep -c -E '\| (NEEDS_INSPECTION|BLOCKED_NO_SELECTOR) ' <<< "$state")
    n_done=$(grep -c '| FINISHED ' <<< "$state")
    if [ $((n_todo+n_bad+n_done)) -ne "${#tokens[@]}" ]; then failed=$((failed+1)); log "PLAN_ROW_REJECTED $batch_id: $(tail -n 1 <<< "$state")"; continue; fi
    if [ "${DRY_RUN:-0}" = "1" ]; then log "DRY $batch_id $stage $dataset $origin meter$meter: finished=$n_done todo=$n_todo blocked_or_inspect=$n_bad"; continue; fi
    if [ "$n_bad" -gt 0 ]; then inspect=$((inspect+1)); log "NEEDS_INSPECTION $batch_id $stage $dataset $origin meter$meter: $n_bad job(s) not runnable (folder without result, or no selector); see --dry-run"; fi
    if [ "$n_todo" -eq 0 ]; then [ "$n_bad" -eq 0 ] && skipped=$((skipped+1)); continue; fi
    if [ $failed -ge "$MAX_FAILED" ]; then log "STOPPING: $failed failed batches; inspect before any restart"; break; fi
    while [ $running -ge "$PARALLEL" ]; do reap; done
    wait_for_memory
    run_batch "$batch_id" "$stage" "$dataset" "$origin" "$meter" "$root" "${tokens[@]}" &
    running=$((running+1)); started=$((started+1))
    [ "$PARALLEL" -gt 1 ] && sleep 20     # let the first process pass its loading peak before the second one starts
  done
  while [ $running -gt 0 ]; do reap; done
  log "PLAN_END $plan batches=$total started=$started skipped_finished=$skipped failed=$failed needs_inspection=$inspect (predictions only; nothing scored)"
  [ $failed -eq 0 ] && [ $inspect -eq 0 ]
}

phase_A(){
  "$PY" -X utf8 make_lgb_plan.py --phase A >> logs/make_lgb_plan.log 2>&1 < /dev/null || { log "PLAN_A_FAILED see logs/make_lgb_plan.log"; return 1; }
  run_plan lgb_plan_A.csv
}
phase_B(){
  if [ "${DRY_RUN:-0}" = "1" ]; then log "DRY phase B: would run select_lgb_config.py (exists already: $([ -f lgb_tuning_selection.csv ] && echo yes || echo no))"; return 0; fi
  if [ -f lgb_tuning_selection.csv ]; then log "SELECTION_EXISTS not overwritten sha256=$(sha256sum lgb_tuning_selection.csv | cut -c1-64)"; return 0; fi
  log "phase B: selection from selector outputs only (no prediction, target or score is opened)"
  "$PY" -X utf8 -u select_lgb_config.py >> logs/select_lgb_config.log 2>&1 < /dev/null || { log "SELECTION_REFUSED_OR_FAILED see logs/select_lgb_config.log"; return 1; }
  log "SELECTION_WRITTEN sha256=$(sha256sum lgb_tuning_selection.csv | cut -c1-64)"
}
phase_C(){
  [ -f lgb_tuning_selection.csv ] || { log "phase C needs lgb_tuning_selection.csv (phase B)"; return 1; }
  "$PY" -X utf8 make_lgb_plan.py --phase C >> logs/make_lgb_plan.log 2>&1 < /dev/null || { log "PLAN_C_FAILED see logs/make_lgb_plan.log"; return 1; }
  run_plan lgb_plan_C.csv
}

if [ "${DRY_RUN:-0}" != "1" ]; then
  mkdir queue.lock 2>/dev/null || { log "queue.lock exists: another run_lgb_queue.sh is active (or crashed; remove queue.lock after checking)"; exit 1; }
  trap 'rmdir queue.lock 2>/dev/null' EXIT
fi
log "QUEUE_START phase=$PHASE parallel=$PARALLEL threads_per_process=2 min_free_gb=$MIN_FREE_GB budget_seconds=${BUDGET_SECONDS:-original} free_gb=$(free_gb) python=$("$PY" -X utf8 -c 'import lightgbm, pandas; print(lightgbm.__version__, pandas.__version__)' < /dev/null 2>&1)"
case "$PHASE" in
  A) phase_A; code=$? ;;
  B) phase_B; code=$? ;;
  C) phase_C; code=$? ;;
  PLAN) run_plan "${PLAN:?set PLAN=file.csv}"; code=$? ;;
  ALL) phase_A && phase_B && phase_C; code=$? ;;
esac
log "QUEUE_END phase=$PHASE exit=$code"
exit $code
