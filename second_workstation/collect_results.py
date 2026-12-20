# -*- coding: utf-8 -*-
r"""Pack what the three tasks produced into <task folder>\results\results_<task>.zip for the way back.

    <python> tools\collect_results.py            # all tasks that have produced something

Only forecasts, receipts and logs are packed.  Model checkpoints (several GB for the deep baselines) stay on F:,
because the scoring on the author's workstation needs the prediction files and their receipts only.  Every archive
carries its own manifest (path, bytes, SHA-256), which is checked on arrival.
"""
import csv
import datetime
import hashlib
import io
import sys
import zipfile
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
R = Path('F:/chatgpt/基於結合超參數搜尋方法與輕型梯度提升機的建築能耗預測/research_20261009')
REV = R / 'enb_revision_r1'
SMALL = {'.json', '.jsonl', '.parquet', '.csv', '.txt', '.log', '.md'}
LIMIT = 300 * 2 ** 20                       # nothing above 300 MB (checkpoints) is packed


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def wanted(p):
    return p.is_file() and p.suffix.lower() in SMALL and p.stat().st_size <= LIMIT


def files_a():
    t = REV / 'T1A_unseen'
    return [p for ds in ('cofactor', 'oslo', 'bnc') for p in (t / ds).glob('outputs_*/foundation/**/*') if p.is_file() and p.stat().st_size <= LIMIT]


def files_b():
    t = REV / 'T1B_scenario'
    out = [p for p in (t / 'forecasts').glob('*/*/exante_weather_*') if p.is_file() and ('Chronos2' in p.name or 'TimesFM3' in p.name)]
    return out + [p for p in (t / 'foundation_raw').rglob('*') if p.is_file() and p.stat().st_size <= LIMIT]


def files_c():
    t = REV / 'T2_4_deep_models'
    out = [p for p in (t / 'runs').rglob('*') if wanted(p)] if (t / 'runs').exists() else []
    for sub in ('reproduction_checks', 'logs'):
        out += [p for p in (t / sub).rglob('*') if wanted(p)] if (t / sub).exists() else []
    out += [p for p in t.glob('tuning_selection*.csv')] + [p for p in t.glob('queue_plan_tuned_seeds*')]
    return out


def pack(name, files, extra=()):
    files = sorted(set(files))
    if not files:
        print(f'task {name}: nothing to pack yet'); return
    out = TASK / 'results'; out.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    target = out / f'results_{name}_{stamp}.zip'
    rows = []
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k, p in enumerate(files, 1):
            rel = p.relative_to(R).as_posix()
            z.write(p, 'research_20261009/' + rel, compress_type=zipfile.ZIP_STORED if p.suffix.lower() == '.parquet' else zipfile.ZIP_DEFLATED)
            rows.append((rel, p.stat().st_size, sha256(p)))
            if k % 1000 == 0:
                print(f'   task {name}: {k} of {len(files)} files')
        for p in extra:
            if p.is_file():
                z.write(p, 'task_logs/' + p.name)
        buf = io.StringIO(); w = csv.writer(buf, lineterminator='\n'); w.writerow(['path', 'bytes', 'sha256']); w.writerows(rows)
        z.writestr('results_manifest.csv', buf.getvalue())
    print(f'task {name}: {len(files)} files, {target.stat().st_size / 2 ** 20:.0f} MB -> {target}')


def main():
    if not REV.exists():
        print('Drive F: with the project folder is not available; mount it first (tools\\launch.py mount).'); return 1
    logs = sorted((TASK / 'logs').glob('*')) if (TASK / 'logs').exists() else []
    pack('A', files_a(), [p for p in logs if p.name.startswith(('task_A', 'A_'))])
    pack('B', files_b(), [p for p in logs if p.name.startswith(('task_B', 'B_'))])
    pack('C', files_c(), [p for p in logs if p.name.startswith('task_C')])
    print('Upload the folder "results" back to the cloud.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
