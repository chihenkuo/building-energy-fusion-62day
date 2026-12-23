"""Immutable inputs and CPU-lane checks for the exploratory local baseline."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
RUN = HERE.parent/'forward_validation_runner/runs/run_v1'
ORIGINS = ('2016-06-01', '2016-07-01', '2016-08-01')
ARMS = ('local_calendar', 'local_temperature')
REFERENCE = 'full_meter_lgb_standard_clock_context_cap9999'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
FEATURES = ['hour_of_week', 'air_temperature']
SCORE_SHA = '65f3ceebdc7e29e5d33030214a5d7edda72e150401b5262e929ac96441d5e35d'
METRIC_SHA = 'b25b098f1421a52561e9c8602eb527d1f36e644aeea0175e51fd12d4e177439e'


def need(ok, message):
    if not ok: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def dump(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def checked(path, digest):
    need(sha(path) == digest, 'Changed input: '+str(path))
    return Path(path)


def child(root, relative):
    root = Path(root).resolve(); p = (root/relative).resolve()
    need(not Path(relative).is_absolute() and p.is_relative_to(root) and p != root, 'Escaping artifact')
    return p


def record(path, root):
    path = Path(path)
    return {'path':path.relative_to(root).as_posix(), 'sha256':sha(path), 'bytes':path.stat().st_size}


def verify(pins):
    for p, h in pins.items(): checked(p, h)


def load_release(path, digest):
    packet = read(checked(path, digest))
    need(packet['status'] == 'FROZEN_LOCAL_CALENDAR_TEMPERATURE_RELEASE' and
         packet['origins'] == list(ORIGINS) and packet['arms'] == list(ARMS), 'Unexpected release')
    need(packet['primary'] == 'local_temperature' and not packet['final_test_authorized'], 'Changed scientific scope')
    verify(packet['source_sha256'])
    verify(packet['input_sha256'])
    return packet


def lane_ready():
    need(os.name == 'nt', 'Windows lane inspection required')
    events = HERE.parent/'validation_support_control/supervision_v1/events.jsonl'
    last = json.loads(events.read_text(encoding='utf-8-sig').strip().splitlines()[-1])
    need(last['state'] == 'COMPLETE_VALIDATION_SUPPORT_CONTROL', 'Validation-support predecessor not normally complete')
    command = "Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|pythonw|pwsh|powershell)(\\.exe)?$' } | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
    r = subprocess.run(['pwsh', '-NoProfile', '-Command', command], check=True, capture_output=True, text=True)
    entries = json.loads(r.stdout); entries = entries if isinstance(entries, list) else [entries]
    indexed = {x['ProcessId']:x for x in entries}; ancestors = {os.getpid()}; current = os.getpid()
    while current in indexed:
        parent = indexed[current].get('ParentProcessId')
        if not parent or parent in ancestors: break
        ancestors.add(parent); current = parent
    markers = ('run_forward.py', 'run_external.py', 'run_ablation.py', 'run_control.py',
               'run_backend_smoke.py', 'run_backend_smoke_2018.py', 'continue_controls.ps1',
               'continue_controls.py', 'continue_control.ps1', 'continue_external_sequence_v1',
               'local_calendar_temperature')
    busy = [x['ProcessId'] for x in entries if x['ProcessId'] not in ancestors and
            any(s in (x.get('CommandLine') or '') for s in markers)]
    need(not busy, 'Fitting lane occupied: '+str(busy))
    return {'validation_control_last_event':last, 'event_file_sha256':sha(events), 'other_fit_processes':busy}
