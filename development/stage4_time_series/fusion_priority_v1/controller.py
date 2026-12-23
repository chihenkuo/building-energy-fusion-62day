"""Prioritize frozen fusion dependencies without changing model configurations.

The idle fine-tuning dispatcher is suspended while conditioning finishes and
nested foundation / COFACTOR forecasts run. Actual training is never suspended.
The original foundation dispatcher is retired only after its 96 jobs complete.
"""
import os
os.environ['PYTHONUTF8'] = '1'
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[k] = '1'
import sys, time, datetime, subprocess, importlib.metadata, shutil
from pathlib import Path
import psutil
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from panel import read, write, sha, verify, need
TS = ROOT.parent
FOUND = TS / 'learned_hybrid_v1'
CO = TS.parent / 'external_candidates/cofactor_drammen/foundation_v1'
RELEASE_HASH = '93d59dc2db8519c86f2fea81bca4f3ae25fcf1d747ac80ef95d764429c354dc5'
IDENTITIES = {'conditioning': (44732, 1791547935.5431175),
              'finetuning': (22392, 1791548922.333032),
              'foundation': (14756, 1791559800.4772198),
              'cofactor': (58768, 1791563774.5330927)}
WAIT_FILES = {'finetuning': (TS/'fine_tuning_v1/events_v1.jsonl', 'WAITING_FOR_CONDITIONING_GPU'),
              'foundation': (FOUND/'foundation_events.jsonl', 'WAITING_FOR_AUTOTIMES_GPU'),
              'cofactor': (CO/'events_v2.jsonl', 'WAITING_FOR_NESTED_FOUNDATION_GPU')}


def event(state, **kw):
    import json
    row = dict(time=datetime.datetime.now().astimezone().isoformat(), pid=os.getpid(), state=state, **kw)
    with (ROOT/'events.jsonl').open('a', encoding='utf8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(row, flush=True)


def handle(role, required=True):
    pid, created = IDENTITIES[role]
    try:
        p = psutil.Process(pid)
        need(abs(p.create_time() - created) < .01, 'PID reused: ' + role)
        return p
    except psutil.NoSuchProcess:
        need(not required, 'Missing required process: ' + role)
        return None


def idle(role):
    import json
    p = handle(role)
    need(not p.children(recursive=True), 'Dispatcher already has workers: ' + role)
    path, expected = WAIT_FILES[role]
    rows = [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]
    need(len(rows) == 1 and rows[0]['state'] == expected, 'Dispatcher no longer waiting: ' + role)
    return p


def wait_role(role):
    # An observation timeout never restarts or terminates a live worker.
    while handle(role, required=False) is not None:
        time.sleep(15)


def normalized_receipt(r):
    need(r['status'] == 'COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING', 'Incomplete receipt')
    need(r['outer_target_values_read'] is False and r['final_test_read'] is False, 'Unsafe receipt')
    if 'outer_targets_read' in r:
        need(r['outer_targets_read'] is False, 'Conflicting target flags')
    return dict(r, outer_targets_read=False,
        receipt_schema_note='Alias of original outer_target_values_read for frozen gate reader; no model, prediction or target-access change.')


def freeze():
    need(not (ROOT/'plan.json').exists(), 'Existing plan')
    need(sha(FOUND/'foundation_release_v1.json') == RELEASE_HASH, 'Changed foundation release')
    r = read(FOUND/'foundation_release_v1.json')
    verify(r['pins'])
    for k, v in r['versions'].items():
        need(importlib.metadata.version(k) == v, 'Changed package: ' + k)
    for role in WAIT_FILES:
        idle(role)
    handle('conditioning')
    need(not (FOUND/'foundation_runs').exists() and not (FOUND/'foundation_completion_v1.json').exists(), 'Forecasts already started')
    probes = []
    for family in ['Chronos2', 'TimesFM3']:
        p = TS/'runs/run_v2'/f'2016-06-01_{family}_meter0/result.json'
        original = read(p)
        amended = normalized_receipt(original)
        need(all(amended[k] == v for k, v in original.items()), 'Normalization changes original fields')
        probes.append(dict(path=str(p), sha256=sha(p), original_target_flag=original['outer_target_values_read'], normalized_flag=amended['outer_targets_read']))
    rejected = False
    try:
        normalized_receipt(dict(original, outer_target_values_read=True))
    except ValueError:
        rejected = True
    need(rejected, 'Unsafe receipt accepted')
    write(ROOT/'checks.json', dict(status='PASS_TWO_ACTUAL_RECEIPT_SCHEMAS_AND_UNSAFE_FLAG_REJECTION', probes=probes))
    write(ROOT/'plan.json', dict(status='FROZEN_SCHEDULING_ONLY_PRIORITY_AND_RECEIPT_COMPATIBILITY',
        source_release_sha256=RELEASE_HASH, identities=IDENTITIES,
        pins={str(p): sha(p) for p in [Path(__file__), ROOT/'checks.json', ROOT/'guardian.py', FOUND/'foundation_release_v1.json', TS/'fine_tuning_v1/run_finetuning.py', CO/'controller_v2.py']},
        jobs=96, scientific_design_changed=False,
        order=['finish live conditioning', '96 frozen historical foundation forecasts', 'existing16 COFACTOR foundation jobs', 'resume existing fine-tuning and remaining serial queues'],
        method='Suspend only verified idle fine-tuning dispatcher; retire only verified idle old foundation dispatcher after all96 forecasts and their completion receipt are verified.',
        receipt_fix='Preserve result_worker_original.json byte-for-byte; add outer_targets_read alias required by the existing gate reader, derived only from verified false outer_target_values_read.',
        recovery='Preserve partial results. Resume idle fine-tuning only after any priority worker and started COFACTOR controller finish. Guardian handles coordinator exit. No live training interrupted.'))
    print('FROZEN', sha(ROOT/'plan.json'), flush=True)


def run(digest):
    need(sha(ROOT/'plan.json') == digest, 'Changed scheduling plan')
    plan = read(ROOT/'plan.json'); verify(plan['pins'])
    need(not (ROOT/'launch.json').exists(), 'Existing coordinator')
    p = idle('finetuning'); idle('foundation'); idle('cofactor'); handle('conditioning')
    need(not (FOUND/'foundation_runs').exists(), 'Existing forecast outputs')
    write(ROOT/'launch.json', dict(pid=os.getpid(), created=psutil.Process().create_time(), plan_sha256=digest))
    suspended = False; worker = None; co_started = False
    try:
        p.suspend(); suspended = True
        need(not p.children(recursive=True), 'Race: dispatcher spawned a worker')
        need(p.status() == psutil.STATUS_STOPPED, 'Dispatcher suspension unconfirmed')
        event('IDLE_FINETUNING_DISPATCHER_SUSPENDED', process=p.pid, created=p.create_time())
        with (ROOT/'guardian.log').open('x', encoding='utf8') as log:
            guard = subprocess.Popen([sys.executable, '-u', str(ROOT/'guardian.py')], stdout=log, stderr=subprocess.STDOUT)
        event('GUARDIAN_STARTED', guardian_pid=guard.pid)
        event('WAITING_FOR_RUNNING_CONDITIONING', predecessor=IDENTITIES['conditioning'][0])
        wait_role('conditioning')
        need(read(TS/'conditioning_v1/summary.json')['status'] == 'COMPLETE_CONDITIONING_ABLATION', 'Conditioning incomplete')
        r = read(FOUND/'foundation_release_v1.json'); verify(r['pins'])
        for k, v in r['versions'].items():
            need(importlib.metadata.version(k) == v, 'Changed package: ' + k)
        idle('foundation')
        dest = FOUND/'foundation_runs'; dest.mkdir(exist_ok=False)
        results = []
        for job in r['jobs']:
            name = f"{job['dataset']}_{job['outer_origin']}_prior{job['offset_days']}d_{job['family']}_meter{job['meter']}"
            out = dest/name; started = time.perf_counter()
            with (dest/(name+'.log')).open('x', encoding='utf8') as log:
                worker = subprocess.Popen([sys.executable, '-u', r['worker'], '--family', job['family'], '--meter', str(job['meter']), '--panel', job['panel'], '--output', str(out)], stdout=log, stderr=subprocess.STDOUT)
                event('WORKER_STARTED', worker_pid=worker.pid, worker_created=psutil.Process(worker.pid).create_time(), **job)
                code = worker.wait()
            need(code == 0, 'Priority forecast failed; preserve outputs')
            raw_path = out/'result.json'; raw = read(raw_path); amended = normalized_receipt(raw)
            need(raw['family'] == job['family'] and raw['meter'] == job['meter'], 'Wrong forecast identity')
            need(raw['origin'] == read(Path(job['panel'])/'manifest.json')['origin'], 'Wrong forecast origin')
            need(sha(out/'predictions_with_fallback_required.parquet') == raw['prediction_sha256'], 'Changed prediction')
            saved = out/'result_worker_original.json'; shutil.copy2(raw_path, saved)
            amended['original_worker_receipt_sha256'] = sha(saved)
            amended['scheduling_plan_sha256'] = digest
            temp = out/'result_compatible.json'; write(temp, amended); temp.replace(raw_path)
            results.append(dict(**job, status='COMPLETE', returncode=code, seconds=time.perf_counter()-started, path=str(out), receipt_sha256=sha(raw_path)))
            event('INNER_FORECAST_TERMINAL', completed=len(results), planned=len(r['jobs']), **job)
        need(len(results) == 96, 'Incomplete priority forecasts')
        write(FOUND/'foundation_completion_v1.json', dict(status='COMPLETE96_NESTED_FOUNDATION_FORECASTS', completed_jobs=96, planned_jobs=96,
            results=results, release_sha256=RELEASE_HASH, calibration_outcomes_read=False, outer_targets_read=False, gate_fits=0,
            scheduling_plan_sha256=digest, controller_source_sha256=sha(Path(__file__))))
        old = idle('foundation')
        write(ROOT/'dispatcher_supersession.json', dict(pid=old.pid, created=old.create_time(), reason='All96 originally scheduled jobs executed and verified by priority coordinator',
            completion_sha256=sha(FOUND/'foundation_completion_v1.json'), original_command=old.cmdline(), active_workers=[]))
        old.terminate(); old.wait(timeout=30)
        co_started = True
        event('OLD_IDLE_FOUNDATION_DISPATCHER_RETIRED_AND_COFACTOR_RELEASED')
        wait_role('cofactor')
        event('COFACTOR_CONTROLLER_TERMINAL')
        write(ROOT/'completion.json', dict(status='COMPLETE_PRIORITY96_FORECASTS_AND_COFACTOR_WAIT', plan_sha256=digest,
            foundation_completion_sha256=sha(FOUND/'foundation_completion_v1.json'), note='COFACTOR scientific completion is recorded by its own scorer.'))
    except BaseException as e:
        event('FAILED_PRESERVE_OUTPUTS', error=repr(e))
        raise
    finally:
        if worker is not None and worker.poll() is None:
            worker.wait()
        if co_started:
            wait_role('cofactor')
        if suspended:
            p = handle('finetuning', required=False)
            if p is not None and p.status() == psutil.STATUS_STOPPED:
                p.resume(); event('ORIGINAL_FINETUNING_DISPATCHER_RESUMED', process=p.pid)


if __name__ == '__main__':
    if sys.argv[1] == 'freeze':
        freeze()
    else:
        run(sys.argv[2])
