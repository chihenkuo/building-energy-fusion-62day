# -*- coding: utf-8 -*-
r"""Runner for the three GPU tasks of the ENB-D-26-09157 revision on a second workstation.

    <venv python> school_runner.py A        prospective validation: Chronos-2 / TimesFM 3.0 forecasts (about 2 GPU-hours)
    <venv python> school_runner.py B        retrospective sets under ex-ante weather (about 3 GPU-hours)
    <venv python> school_runner.py C        deep baselines: reproduction check, seeds, tuning grid (about 26-43 GPU-hours)
    <venv python> school_runner.py status   what is finished, what is left

Every task only PRODUCES FORECASTS.  Nothing here reads a target of a prospective forecast window, and no score of
the prospective validation is computed on this machine.  The commands are exactly those of the queues that were
prepared on the author's workstation (T1A_unseen/run_gpu_queue.sh, T1B_scenario/run_gpu_queue_retro_exante.sh,
T2_4_deep_models/run_queue.sh and run_t24_chain.sh), executed one job at a time on the single GPU.

Rules kept from those queues: a finished job is skipped; an output folder without its completion file is never
overwritten or re-run (it is reported as NEEDS_INSPECTION); the deep-model queue stops after three failed jobs in a
row; the reproduction rule of T2_4_deep_models/CHANGES.md (section 11) decides whether task C continues.
"""
import csv
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

R = Path('F:/chatgpt/基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測/research_20261009')
REV = R / 'enb_revision_r1'
PY = R / '.venv-timeseries' / 'Scripts' / 'python.exe'
TASK = Path(__file__).resolve().parents[1]
LOGS = TASK / 'logs'
FAMILIES = ['Chronos2', 'TimesFM3']
SCENARIOS = ['observed_weather', 'past_weather_proxy', 'exante_weather']      # order of ALL_SCENARIOS in the runners
JOB_TIMEOUT = 5400                                                           # seconds per deep-model job, as originally


def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def log(task, *parts):
    LOGS.mkdir(exist_ok=True)
    line = now() + ' ' + ' '.join(str(p) for p in parts)
    print(line, flush=True)
    with (LOGS / f'task_{task}.log').open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def call(args, cwd, logfile, env=None, timeout=None):
    """Run one command, append its output to logfile, return the exit code (124 = wall limit)."""
    e = dict(os.environ); e.update({'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUTF8': '1', 'HF_HUB_OFFLINE': '1'}); e.update(env or {})
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open('a', encoding='utf-8', errors='replace') as f:
        f.write(f'\n===== {now()} :: {" ".join(str(a) for a in args)}\n'); f.flush()
        try:
            return subprocess.run([str(a) for a in args], cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            f.write(f'\n===== {now()} :: stopped at the wall limit of {timeout} s\n')
            return 124


def gpu_line():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,driver_version', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else 'nvidia-smi gave no answer'
    except Exception as exc:                                       # noqa: BLE001
        return f'nvidia-smi failed: {exc}'


def check_ready(task):
    if Path(sys.executable).resolve() != PY.resolve() and Path(sys.executable).parent.parent.name != '.venv-timeseries':
        log(task, 'NOTE: this runner is not started with the project environment; jobs are still launched with', PY)
    if not PY.exists():
        log(task, 'STOP: environment not found:', PY, '(run 00_setup first)'); sys.exit(2)
    if not REV.exists():
        log(task, 'STOP: project folder not found:', REV, '(drive F: is not mounted; run 00_setup or mount_F)'); sys.exit(2)
    log(task, 'GPU:', gpu_line())


# ------------------------------------------------------------------------------------------------ task A
def jobs_a():
    """[(label, cwd, args, done_file, out_dir)] in the order of T1A_unseen/run_gpu_queue.sh."""
    import pandas as pd
    t1a = REV / 'T1A_unseen'; out = []
    for ds, origins in [('cofactor', ['2022-01-01']), ('oslo', ['2022-01-01', '2022-04-01', '2022-07-01', '2022-10-01'])]:
        for o in origins:
            i = 0
            for fam in FAMILIES:
                for scen in SCENARIOS:
                    d = t1a / ds / f'outputs_{o}' / 'foundation' / scen / fam
                    out.append((f'A_{ds}_{o}_{fam}_{scen}', t1a, ['portfolio_runner.py', 'worker', '--dataset', ds, '--origin', o, '--job', str(i)], d / 'result.json', d)); i += 1
    for o in ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01']:
        cat = pd.read_parquet(t1a / 'bnc' / f'outputs_{o}' / 'panel' / 'observed_weather' / 'catalog.parquet')
        meters = [int(m) for m in sorted(cat.loc[cat.sequence_eligible, 'meter'].unique())]
        i = 0
        for fam in FAMILIES:
            for scen in SCENARIOS:
                for m in meters:
                    d = t1a / 'bnc' / f'outputs_{o}' / 'foundation' / scen / fam / f'meter{m}'
                    out.append((f'A_bnc_{o}_{fam}_{scen}_meter{m}', t1a, ['bnc_runner.py', 'worker', '--origin', o, '--job', str(i)], d / 'result.json', d)); i += 1
    return out


def jobs_b():
    """Order of T1B_scenario/run_gpu_queue_retro_exante.sh."""
    t1b = REV / 'T1B_scenario'; out = []
    specs = [('cofactor2021', o) for o in ['2021-01-01', '2021-04-01', '2021-07-01', '2021-10-01']] + [('bdg2017', o) for o in ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01']]
    for ds, o in specs:
        for fam in FAMILIES:
            done = t1b / 'forecasts' / ds / o / f'exante_weather_{fam}.parquet'
            out.append((f'B_{ds}_{o}_{fam}', t1b, ['foundation_exante.py', ds, o, fam], done, t1b / 'foundation_raw' / ds / o / fam))
    return out


def run_simple(task, jobs):
    done = failed = inspect = skipped = 0
    for label, cwd, args, done_file, out_dir in jobs:
        if done_file.exists():
            skipped += 1; continue
        if out_dir.exists() and any(out_dir.rglob('*')):
            inspect += 1; log(task, 'NEEDS_INSPECTION', label, ':', out_dir, 'exists without its completion file; not re-run'); continue
        log(task, 'START', label)
        code = call([PY, '-X', 'utf8', '-u'] + args, cwd, LOGS / f'{label}.log')
        if code == 0 and done_file.exists():
            done += 1; log(task, 'DONE', label)
        else:
            failed += 1; log(task, 'FAILED', label, 'exit', code, 'see logs/' + label + '.log')
            if failed >= 3:
                log(task, 'STOPPING: three failed jobs; send the logs folder back before any restart'); break
    left = sum(1 for j in jobs if not j[3].exists())
    log(task, f'TASK_{task}_END jobs={len(jobs)} done_now={done} finished_before={skipped} failed={failed} needs_inspection={inspect} still_missing={left}')
    return left == 0


# ------------------------------------------------------------------------------------------------ task C
T24 = REV / 'T2_4_deep_models'


def run_plan(plan_name):
    """Python port of T2_4_deep_models/run_queue.sh for one plan CSV.  Returns True when no job failed or needs inspection."""
    plan = T24 / plan_name
    if not plan.exists():
        log('C', 'STOP: plan file missing:', plan); return False
    with plan.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    done = skipped = failed = inspect = consecutive = 0
    for r in rows:
        out_dir = T24 / r['output_dir']
        name = f"{r['job_id']}_{r['dataset']}_{r['family']}_{r['origin']}_meter{r['meter']}_seed{r['seed']}_{r['config']}"
        if (out_dir / 'result.json').exists():
            skipped += 1; continue
        if out_dir.exists():
            inspect += 1; log('C', 'NEEDS_INSPECTION', name, ':', out_dir, 'exists without result.json; not re-run'); continue
        args = ['run_deep.py', '--family', r['family'], '--dataset', r['dataset'], '--origin', r['origin'], '--meter', r['meter'], '--seed', r['seed']]
        if r['config'] != 'default':
            args += ['--config', r['config']]
        log('C', 'START', name, 'est_seconds=' + r['est_seconds'])
        code = call([PY, '-X', 'utf8', '-u'] + args, T24, T24 / 'logs' / f'{name}.log', env={'T2_4_ALLOW_GPU': '1'}, timeout=JOB_TIMEOUT)
        if code == 0 and (out_dir / 'result.json').exists():
            done += 1; consecutive = 0; log('C', 'DONE', name)
        else:
            failed += 1; consecutive += 1; log('C', 'FAILED', name, 'exit', code, '(124 = wall limit) see T2_4_deep_models/logs/' + name + '.log')
            if consecutive >= 3:
                log('C', 'STOPPING: three consecutive failed jobs; send the logs back before any restart'); break
    log('C', f'QUEUE_END plan={plan_name} rows={len(rows)} done_now={done} finished_before={skipped} failed={failed} needs_inspection={inspect}')
    return failed == 0 and inspect == 0


def tool(script, args, logname):
    return call([PY, '-X', 'utf8', '-u', script] + args, T24, T24 / 'logs' / logname)


def task_c():
    cpu = {'CUDA_VISIBLE_DEVICES': '-1'}
    log('C', 'preflight (CPU): pinned sources, package versions, panels')
    if call([PY, '-X', 'utf8', '-u', 'preflight.py', '--plan', 'queue_plan.csv'], T24, T24 / 'logs' / 'preflight.log', env=cpu) != 0:
        log('C', 'STOP: PREFLIGHT_FAILED, see T2_4_deep_models/logs/preflight.log'); return False
    verdict = T24 / 'reproduction_checks' / 'reproduction_verdict.json'
    if not verdict.exists():
        log('C', 'STEP 1 reproduction plan (112 jobs, about 2.3 GPU-hours on an RTX 3090)')
        if not run_plan('queue_plan_repro.csv'):
            log('C', 'CHAIN_STOPPED: the reproduction queue ended with failures'); return False
        if tool('check_reproduction.py', ['--save'], 'check_reproduction.log') != 0:
            log('C', 'CHAIN_STOPPED: check_reproduction.py failed, see T2_4_deep_models/logs/check_reproduction.log'); return False
        tables = sorted((T24 / 'reproduction_checks').glob('*.csv'), key=lambda p: p.stat().st_mtime)
        tool('judge_reproduction.py', [str(tables[-1])], 'judge_reproduction.log')
    if not verdict.exists():
        log('C', 'CHAIN_STOPPED: no reproduction verdict was written'); return False
    v = json.loads(verdict.read_text(encoding='utf-8'))
    gpu = gpu_line()
    same_model = 'RTX 3090' in gpu                       # the stored original runs were made on an RTX 3090
    if v['passed']:
        log('C', 'REPRODUCTION_PASSED')
    elif same_model:
        log('C', 'CHAIN_STOPPED: REPRODUCTION_NEEDS_INSPECTION. The rule written before the run was not met:')
        for p in v['problems']:
            log('C', '   ', p)
        log('C', 'Send back T2_4_deep_models/reproduction_checks and logs (04_collect_results); do not continue by hand.')
        return False
    else:
        # Amendment of T2_4_deep_models/CHANGES.md, section 13 (written before any GPU job): on another GPU model exact
        # repetition cannot be expected, so the classes are recorded here and the rule is applied on the author's
        # workstation before any seed result is used.  Jobs that crash still stop the chain (run_plan).
        log('C', 'REPRODUCTION_CLASSES_RECORDED on a different GPU model (' + gpu + '); the chain continues as declared. Points noted by the rule:')
        for p in v['problems']:
            log('C', '   ', p)
    if not same_model:
        log('C', 'STEP 1b remaining origins of seed 20261009 (272 jobs, about 5 GPU-hours): on another GPU model all three seeds come from this machine')
        if not run_plan('queue_plan_seed20261009_rest.csv'):
            log('C', 'CHAIN_STOPPED: the queue of the remaining seed-20261009 jobs ended with failures or folders to inspect'); return False
    log('C', 'STEP 2 extra seeds 20261010 and 20261011 of the sixteen families (768 jobs, about 14 GPU-hours)')
    if not run_plan('queue_plan.csv'):
        log('C', 'CHAIN_STOPPED: the extra-seed queue ended with failures or folders to inspect'); return False
    log('C', 'STEP 3 tuning grid c1..c7 at the selection seed (672 jobs)')
    if not run_plan('queue_plan_grid.csv'):
        log('C', 'CHAIN_STOPPED: the grid queue ended with failures or folders to inspect'); return False
    selection = T24 / 'tuning_selection.csv'
    if not selection.exists():
        log('C', 'STEP 4 per-job selection on the pre-origin validation loss (no prediction, target or score is opened)')
        if tool('select_config.py', ['--family', 'LSTM', 'TSMixer', 'xLSTM_mLSTM', 'PatchTST'], 'select_config.log') != 0 or not selection.exists():
            log('C', 'CHAIN_STOPPED: select_config.py failed'); return False
    if not (T24 / 'queue_plan_tuned_seeds.csv').exists():
        if tool('make_queue_plan.py', ['--stage', 'tuned_seeds', '--selection', 'tuning_selection.csv'], 'plan_tuned_seeds.log') != 0:
            log('C', 'CHAIN_STOPPED: the tuned-seed plan could not be written'); return False
    log('C', 'STEP 5 two extra seeds of the selected configurations')
    if not run_plan('queue_plan_tuned_seeds.csv'):
        log('C', 'CHAIN_STOPPED: the tuned-seed queue ended with failures or folders to inspect'); return False
    log('C', 'T24_CHAIN_COMPLETE (predictions only; the final scoring is done on the author\'s workstation)')
    return True


def status():
    for task, jobs in [('A', jobs_a()), ('B', jobs_b())]:
        n = sum(1 for j in jobs if j[3].exists())
        print(f'task {task}: {n} of {len(jobs)} jobs finished')
    for plan in ['queue_plan_repro.csv', 'queue_plan_seed20261009_rest.csv', 'queue_plan.csv', 'queue_plan_grid.csv', 'queue_plan_tuned_seeds.csv']:
        p = T24 / plan
        if not p.exists():
            print(f'task C, {plan}: not written yet'); continue
        with p.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        n = sum(1 for r in rows if (T24 / r['output_dir'] / 'result.json').exists())
        print(f'task C, {plan}: {n} of {len(rows)} jobs finished')
    v = T24 / 'reproduction_checks' / 'reproduction_verdict.json'
    print('task C, reproduction verdict:', (json.loads(v.read_text(encoding='utf-8'))['passed'] if v.exists() else 'not yet'))


def main():
    what = sys.argv[1].upper() if len(sys.argv) > 1 else ''
    if what == 'STATUS':
        return status()
    if what not in ('A', 'B', 'C'):
        print(__doc__); return 2
    check_ready(what)
    if what == 'A':
        ok = run_simple('A', jobs_a())
    elif what == 'B':
        ok = run_simple('B', jobs_b())
    else:
        ok = task_c()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
