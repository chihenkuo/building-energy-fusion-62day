"""Sequential fixed controls after the actual external supervisor exits.

Default verifies sources only. --execute is admitted only after both predecessor
sequences terminate, the fit lane is empty, and the frozen source snapshot matches.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGE3 = HERE.parent
RESEARCH = STAGE3.parent
ALIGNED = STAGE3 / 'aligned_current_weather_ablation'
HURDLE = STAGE3 / 'matched_hurdle'
WORK = HERE / 'supervision_v1'
TAG = 'run_v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def event(state, **detail):
    row = dict(time_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), state=state, **detail)
    with (WORK / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


def source_files():
    # Shared trainer imports backends but code_sources only hashes code/small JSON.
    sys.path.insert(0, str(STAGE3 / 'capacity_search'))
    import run_capacity_search as engine
    sources = engine.code_sources()
    paths = [Path(__file__), HERE / 'continue_controls.ps1', HERE / 'backend_smoke.py',
             ALIGNED / 'run_ablation.py', ALIGNED / 'audit_ablation.py', ALIGNED / 'project_features.py',
             ALIGNED / 'protocol_v1.json', STAGE3 / 'capacity_search_output_audit/audit_capacity.py',
             HURDLE / 'run_control.py', HURDLE / 'score_control.py', HURDLE / 'estimator.py',
             HURDLE / 'protocol_v1.json', STAGE3 / 'forward_validation_scoring/score_forward.py']
    paths += [STAGE3 / 'forward_validation_runner' / name for name in
              ('forward_core.py', 'preparation_adapter.py', 'storage_adapter.py')]
    sources.update({str(p.resolve()): sha(p) for p in paths})
    return sources


def verify_snapshot(path, digest):
    need(sha(path) == digest, 'Control source snapshot changed')
    snapshot = read(path)
    need(snapshot['status'] == 'FROZEN_FIXED_CONTROLS_SOURCE_ONLY_NOT_STARTED', 'Wrong snapshot')
    need(snapshot['sources'] == source_files(), 'Reviewed source or backend changed while waiting')
    return snapshot


def terminal_states():
    paths = [STAGE3 / 'forward_validation_runner/runs/run_v1/continuation_supervisor_v1/events.jsonl',
             RESEARCH / 'external_candidates/cu_bems/external_supervision_v1/events.jsonl']
    events = [json.loads(p.read_text(encoding='utf-8-sig').strip().splitlines()[-1]) for p in paths]
    need(events[0]['state'] in ('COMPLETE_ADMITTED_FORWARD_SEQUENCE', 'STOPPED_SCIENTIFIC_GATE'),
         'Forward sequence has not completed its admitted work')
    need(events[1]['state'] == 'COMPLETE_EXTERNAL_REPLICATION', 'External sequence not complete')
    return [{'path': str(p), 'sha256': sha(p), 'terminal': e} for p, e in zip(paths, events)]


def fit_lane_empty():
    sys.path.insert(0, str(HURDLE))
    from run_control import busy_process_ids
    code = "Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|pythonw|pwsh|powershell)(\\.exe)?$' } | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
    result = subprocess.run(['pwsh', '-NoProfile', '-Command', code], check=True, capture_output=True, text=True)
    entries = json.loads(result.stdout) if result.stdout.strip() else []
    if isinstance(entries, dict):
        entries = [entries]
    busy = busy_process_ids(entries, os.getpid())
    need(not busy, 'Competing fit or predecessor supervisor is still live: ' + str(busy))


def command(name, args, timeout):
    event('RUNNING_COMMAND', command=name)
    with (WORK / (name + '.log')).open('x', encoding='utf-8') as log:
        child = subprocess.Popen([sys.executable, '-u', *map(str, args)], stdout=log, stderr=subprocess.STDOUT)
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], check=False,
                           stdout=log, stderr=subprocess.STDOUT)
            raise RuntimeError(f'{name} exceeded its wall budget; launched process tree stopped')
    need(code == 0, f'{name} exited {code}; preserve failure, no automatic restart')
    event('COMMAND_COMPLETE', command=name)


def aligned_control(snapshot):
    audit = STAGE3 / 'capacity_search_output_audit/audit_v1/audit.json'
    capacity = STAGE3 / 'capacity_search/run_v1/manifest.json'
    release = {'status': 'ADMITTED_FIXED_ALIGNED_CURRENT37_ABLATION', 'allow_model_fit': True,
               'prior_fit_lanes_released': True, 'capacity_process_exit_code': 0,
               'allow_primary_selection': False, 'source_sha256': snapshot['sources'],
               'capacity_manifest_sha256': sha(capacity), 'capacity_audit_path': str(audit),
               'capacity_audit_sha256': sha(audit), 'predecessor_receipt': str(WORK / 'execution_started.json')}
    release_path = WORK / 'aligned_fit_release.json'
    write(release_path, release)
    command('aligned_fit', [ALIGNED / 'run_ablation.py', '--release', release_path,
                           '--release-sha256', sha(release_path), '--tag', TAG], 45000)
    manifest = ALIGNED / TAG / 'manifest.json'
    completed = read(manifest)
    need(completed['status'] == 'COMPLETED_FIXED_ABLATION_PENDING_INDEPENDENT_OUTPUT_AUDIT'
         and completed['new_model_fits'] == 4 and completed['completed_meters'] == [0, 1, 2, 3],
         'Aligned-weather control incomplete')
    audit_release = WORK / 'aligned_audit_release.json'
    write(audit_release, {'status': 'ADMITTED_COMPLETED_ALIGNED37_OUTPUT_AUDIT',
                         'allow_prediction_read': True, 'auditor_sha256': sha(ALIGNED / 'audit_ablation.py'),
                         'completed_manifest_sha256': sha(manifest)})
    command('aligned_audit', [ALIGNED / 'audit_ablation.py', '--run-tag', TAG, '--tag', 'audit_v1',
                             '--release', audit_release, '--release-sha256', sha(audit_release)], 7200)
    need(read(ALIGNED / 'audit_v1/audit.json')['status'] == 'PASS_COMPLETED_FIXED_ALIGNED37_OUTPUT_AUDIT',
         'Aligned-weather independent audit failed')
    return manifest


def hurdle_control(manifest):
    fit_lane_empty()
    command('hurdle_backend_smoke', [HERE / 'backend_smoke.py', '--aligned-manifest', manifest,
                                   '--aligned-sha256', sha(manifest), '--output', HURDLE / 'backend_smoke_v1'], 2700)
    smoke = read(HURDLE / 'backend_smoke_v1/receipt.json')
    need(smoke['status'] == 'PASS_FOUR_REAL_SYNTHETIC_HURDLE_BACKEND_FITS' and smoke['real_fits'] == 4,
         'Hurdle classifier/regressor backend smoke incomplete')
    command('hurdle_predictions', [HURDLE / 'run_control.py', '--execute', '--aligned-manifest', manifest,
                                  '--aligned-sha256', sha(manifest), '--output', HURDLE / 'runs' / TAG], 90000)
    completion = HURDLE / 'runs' / TAG / 'completion.json'
    command('hurdle_scoring', [HURDLE / 'score_control.py', '--completion', completion,
                              '--sha256', sha(completion), '--output', HURDLE / 'scoring_v1'], 7200)
    need(read(HURDLE / 'scoring_v1/scoring_receipt.json')['status'] == 'PASS_COMPLETED_MATCHED_HURDLE_DEVELOPMENT_SCORING',
         'Hurdle independent scoring failed')


def run(snapshot_path, digest):
    need(not (WORK / 'execution_started.json').exists(), 'Control sequence already started')
    terminal = terminal_states()
    fit_lane_empty()
    snapshot = verify_snapshot(snapshot_path, digest)
    write(WORK / 'execution_started.json', {'predecessors': terminal, 'source_snapshot_sha256': digest,
           'cpu_threads': 2, 'GPU': False, 'expected_control_fits': 20, 'synthetic_backend_smoke_fits': 4,
           'scope': 'Two fixed previously exposed development controls; no primary reselection or sealed targets'})
    manifest = aligned_control(snapshot)
    verify_snapshot(snapshot_path, digest)
    hurdle_control(manifest)
    verify_snapshot(snapshot_path, digest)
    event('COMPLETE_FIXED_DEVELOPMENT_CONTROLS', aligned_audit=str(ALIGNED / 'audit_v1/audit.json'),
          hurdle_score=str(HURDLE / 'scoring_v1/scoring_receipt.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        verify_snapshot(args.snapshot, args.sha256)
        print(json.dumps({'status': 'PASS_FROZEN_CONTROL_SOURCES_NO_FITS', 'model_fits': 0}))
    else:
        try:
            run(Path(args.snapshot), args.sha256)
        except Exception as error:
            event('FAILED_NO_AUTOMATIC_RESTART', error=repr(error))
            raise
