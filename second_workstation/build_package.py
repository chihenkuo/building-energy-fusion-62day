# -*- coding: utf-8 -*-
r"""Build the task folder for the second workstation (tasks A, B and C of school_runner.py).

    python build_package.py --list      # collect the file list, print a summary, write file_list.csv (no archive)
    python build_package.py             # also write payload_*.zip, the manifest, the tools and the README

Sources of the file list
  pins      every file pinned by the six frozen releases of the deep baselines (code, vendored sources, panels, weights)
  traces    every file that the traced CPU test runs opened (traces/*.files; scoring scripts, stored original runs,
            development targets), without their own outputs and without the Python environment
  explicit  the foundation runners of tasks A and B with their history panels and the tree forecasts used as fallback,
            the foundation weights, the scripts and plans of T2_4_deep_models, the prediction files of the stored
            original deep-model runs (no checkpoints)
What is deliberately NOT packed: any raw data set, the sealed October evaluation, scores, the LightGBM grid, the
Python environment (it is rebuilt from requirements_frozen.txt).  The check at the end refuses a file list that
contains a raw data folder or a scoring folder of the prospective validation.
"""
import argparse
import csv
import datetime
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parent
R = REV.parent
OUT = R.parent / 'ENB_school_task'
T1A, T1B, T24, S4 = REV / 'T1A_unseen', REV / 'T1B_scenario', REV / 'T2_4_deep_models', R / 'stage4_time_series'
ZIPS = {'common': 'payload_0_common.zip', 'A': 'payload_A_prospective_foundation.zip', 'B': 'payload_B_exante_foundation.zip', 'C': 'payload_C_deep_models.zip'}
FORBIDDEN = ['external_candidates/bdg2_full/', 'external_candidates/cofactor_sbhub_oslo/', 'external_candidates/cofactor_drammen/raw',
             'enb_revision_r1/T1A_unseen/scores', 'independent_validation_design_20261010/final_evaluation', '/sealed/']
# the six files of a panel folder that foundation_predict and the workers read (history before the origin, masks,
# calendar and weather covariates, row mapping); the other files of a panel folder are not needed and stay here
PANEL_FILES = {'manifest.json', 'catalog.parquet', 'future_mapping.parquet', 'past_log.npy', 'past_mask.npy', 'calendar_weather.npy'}
files = {}                 # relative posix path -> (tag, reason)


def add(p, tag, reason):
    p = Path(p)
    if not p.is_file():
        return False
    rel = p.resolve().relative_to(R).as_posix()
    if rel not in files or (files[rel][0] != 'common' and tag == 'common'):
        files[rel] = (tag, reason)
    return True


def add_tree(d, tag, reason, skip=lambda p: False):
    n = 0
    for p in sorted(Path(d).rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and not skip(p):
            n += add(p, tag, reason)
    return n


def collect():
    notes = []
    # ---- common: foundation code and weights
    for p in [S4 / 'panel.py', S4 / 'sequence_models_v2.py', R / 'independent_january_preparation_v1/cofactor_foundation_finalize_v1.py',
              R / 'independent_validation_design_20261010/calendar_policy.py']:
        assert add(p, 'common', 'foundation code'), p
    for w in ['chronos2', 'timesfm3']:
        assert add_tree(S4 / 'weights' / w, 'common', 'foundation weights') > 0
    # ---- task A
    for p in [T1A / 'portfolio_runner.py', T1A / 'bnc_runner.py', T1A / 'PROTOCOL.md']:
        assert add(p, 'A', 'runner'), p
    for ds, origins in [('cofactor', ['2022-01-01']), ('oslo', ['2022-01-01', '2022-04-01', '2022-07-01', '2022-10-01']), ('bnc', ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01'])]:
        for o in origins:
            base = T1A / ds / f'outputs_{o}'
            n = add_tree(base / 'panel', 'A', 'history panel and weather covariates', skip=lambda q: q.name not in PANEL_FILES)
            assert n == 3 * len(PANEL_FILES), (base, n)
            m = json.loads((base / 'panel/observed_weather/manifest.json').read_text(encoding='utf-8-sig'))
            notes.append(f'A {ds} {o}: {n} panel files; outer_target_values_stored = {m.get("outer_target_values_stored")}')
            if ds != 'bnc':
                for scen in ['observed_weather', 'past_weather_proxy', 'exante_weather']:
                    assert add(base / 'tree' / f'{scen}_lgb127.parquet', 'A', 'LightGBM forecast (fallback of ineligible streams)'), (base, scen)
    # ---- task B
    assert add(T1B / 'foundation_exante.py', 'B', 'runner')
    for ds, origins in [('cofactor2021', ['2021-01-01', '2021-04-01', '2021-07-01', '2021-10-01']), ('bdg2017', ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01'])]:
        for o in origins:
            assert add_tree(T1B / 'panels' / ds / o / 'exante_weather', 'B', 'ex-ante panel', skip=lambda q: q.name not in PANEL_FILES) == len(PANEL_FILES), (ds, o)
            assert add(T1B / 'forecasts' / ds / o / 'exante_weather_L_H.parquet', 'B', 'LightGBM forecast under ex-ante weather'), (ds, o)
    # ---- task C: scripts and plans
    for p in sorted(T24.iterdir()):
        if p.is_file() and p.suffix in ('.py', '.json', '.csv', '.md', '.sh'):
            add(p, 'C', 'T2-4 script or plan')
    # ---- task C: development targets of CU-BEMS used by the scorer of the reproduction check (whole store, 2019)
    assert add_tree(R / 'external_candidates/cu_bems/target_store_2019_v1', 'C', 'CU-BEMS development targets (2019)') > 0
    # ---- task C: pins of the six releases
    releases = [S4 / 'release_v2.json', S4 / 'external_v1/release_v1.json'] + [S4 / b / 'release_v1.json' for b in ['additional_sequence_v1', 'tslib_expansion_v1', 'paper_models_v1', 'autotimes_v1']]
    outside = []
    for rel in releases:
        assert add(rel, 'C', 'release file'), rel
        pins = json.loads(rel.read_text(encoding='utf-8-sig'))['pins']
        for path in pins:
            p = Path(path)
            try:
                p.resolve().relative_to(R)
            except ValueError:
                outside.append(path); continue
            if '.venv-' in path:
                continue
            if not add(p, 'C', 'pinned by ' + rel.parent.name + '/' + rel.name):
                notes.append(f'PINNED FILE MISSING: {path}')
    notes.append(f'pins outside the research folder: {len(outside)} {outside[:3]}')
    # ---- task C: stored original runs (predictions and receipts, no checkpoints)
    with (T24 / 'family_facts_jobs.csv').open(encoding='utf-8', newline='') as f:
        jobs = list(csv.DictReader(f))
    n_runs = 0
    for j in jobs:
        d = R / Path(j['result_json'][2:]).parent
        assert d.is_dir(), d
        for p in d.iterdir():
            if p.is_file():
                add(p, 'C', 'stored original run (no checkpoint)')
        n_runs += 1
    notes.append(f'stored original runs: {n_runs}')
    # ---- traced files
    skip_prefix = ('.venv-', 'enb_revision_r1/school_task_build/', 'enb_revision_r1/T2_4_deep_models/smoke/', 'enb_revision_r1/T2_4_deep_models/logs/',
                   'enb_revision_r1/T2_4_deep_models/__pycache__/')
    traced = set()
    for t in sorted((HERE / 'traces').glob('*.files')):
        for line in t.read_text(encoding='utf-8').splitlines():
            if line.strip():
                traced.add(line.strip())
    n_tr = 0
    for line in sorted(traced):
        p = Path(line)
        try:
            rel = p.resolve().relative_to(R).as_posix()
        except ValueError:
            continue
        if rel.startswith(skip_prefix):
            continue
        if '__pycache__' in p.parts and p.suffix == '.pyc':
            p = p.parent.parent / (p.name.split('.')[0] + '.py')
        if '/model/' in rel or not p.is_file():
            continue
        tag = 'C' if not rel.startswith(('enb_revision_r1/T1A_unseen/', 'enb_revision_r1/T1B_scenario/')) else ('A' if 'T1A_unseen' in rel else 'B')
        if p.resolve().relative_to(R).as_posix() not in files:
            n_tr += add(p, tag, 'opened by a traced test run')
    notes.append(f'traced files added beyond pins and explicit lists: {n_tr}')
    return notes


def summary(notes):
    bad = [rel for rel in files if any(x in rel for x in FORBIDDEN)]
    by = {}
    for rel, (tag, reason) in files.items():
        size = (R / rel).stat().st_size
        top = '/'.join(rel.split('/')[:2])
        k = (tag, top); by.setdefault(k, [0, 0]); by[k][0] += 1; by[k][1] += size
    print('\n'.join(notes))
    print(f'\n{"zip":7s} {"folder":58s} {"files":>7s} {"MB":>9s}')
    for (tag, top), (n, size) in sorted(by.items()):
        print(f'{tag:7s} {top:58s} {n:7d} {size / 2 ** 20:9.1f}')
    for tag in ZIPS:
        n = sum(1 for v in files.values() if v[0] == tag); size = sum((R / rel).stat().st_size for rel, v in files.items() if v[0] == tag)
        print(f'TOTAL {tag:7s} {n:7d} files {size / 2 ** 30:7.2f} GB')
    longest = max(files, key=len)
    print('longest relative path:', len(longest), 'characters')
    with (HERE / 'file_list.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f); w.writerow(['path', 'zip', 'reason', 'bytes'])
        for rel, (tag, reason) in sorted(files.items()):
            w.writerow([rel, tag, reason, (R / rel).stat().st_size])
    if bad:
        print('\nFORBIDDEN PATHS IN THE LIST:'); print('\n'.join(bad[:40])); sys.exit('The file list contains raw data or scoring folders; nothing was packed.')
    print('\nno raw data set, sealed evaluation folder or prospective score is in the list')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def requirements():
    local = (HERE / 'pip_freeze_local.txt').read_text(encoding='utf-8').splitlines()
    pins = {}
    for line in local:
        m = re.match(r'^([A-Za-z0-9_.\-]+)==(.+)$', line.strip())
        if m:
            pins[m.group(1).lower().replace('_', '-')] = (m.group(1), m.group(2))
    extra = {}
    for t in sorted((HERE / 'traces').glob('*.dists')):
        for line in t.read_text(encoding='utf-8').splitlines():
            m = re.match(r'^([A-Za-z0-9_.\-]+)==(.+)$', line.strip())
            if m and m.group(1).lower().replace('_', '-') not in pins:
                extra[m.group(1).lower().replace('_', '-')] = (m.group(1), m.group(2))
    # distributions that only appear because setuptools carries its own copies of them are not requirements
    drop = {'pip', 'setuptools', 'wheel', 'backports.tarfile', 'backports-tarfile', 'jaraco.context', 'jaraco-context', 'jaraco.functools', 'jaraco-functools',
            'jaraco.text', 'jaraco-text', 'more-itertools'}
    lines = ['# Pinned environment of the ENB-D-26-09157 deep-model and foundation-model runs (Python 3.12).',
             '# Source: pip freeze --local of .venv-timeseries plus the imported distributions that came from the base installation.',
             '--extra-index-url https://download.pytorch.org/whl/cu128']
    for key, (name, ver) in sorted({**pins, **extra}.items()):
        if key not in drop:
            lines.append(f'{name}=={ver}')
    return '\n'.join(lines) + '\n', sorted(extra)


def build():
    OUT.mkdir(exist_ok=True)
    (OUT / 'tools').mkdir(exist_ok=True)
    prefix = 'chatgpt/' + R.parent.name + '/' + R.name + '/'
    rows = []
    for tag, zname in ZIPS.items():
        members = sorted(rel for rel, v in files.items() if v[0] == tag)
        target = OUT / zname
        print(f'writing {zname}: {len(members)} files', flush=True)
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for k, rel in enumerate(members, 1):
                p = R / rel
                stored = p.suffix.lower() in ('.safetensors', '.parquet', '.zip', '.gz', '.pt', '.pth', '.bin', '.ckpt')
                z.write(p, prefix + rel, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
                rows.append((prefix + rel, p.stat().st_size, sha256(p), zname))
                if k % 1000 == 0:
                    print(f'   {k} of {len(members)}', flush=True)
        print(f'   {target.stat().st_size / 2 ** 30:.2f} GB', flush=True)
    with (OUT / 'tools' / 'payload_manifest.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['path', 'bytes', 'sha256', 'zip']); w.writerows(rows)
    req, extra = requirements()
    (OUT / 'tools' / 'requirements_frozen.txt').write_text(req, encoding='utf-8', newline='\n')
    for name in ['setup_school.py', 'school_runner.py', 'collect_results.py', 'launch.py']:
        shutil.copy2(HERE / 'tools' / name, OUT / 'tools' / name)
    for p in sorted((HERE / 'task_folder_files').glob('*')):
        shutil.copy2(p, OUT / p.name)
    info = {'built_at': datetime.datetime.now().astimezone().isoformat(), 'files': len(rows), 'bytes': sum(r[1] for r in rows),
            'manifest_sha256': sha256(OUT / 'tools' / 'payload_manifest.csv'),
            'archives': {z: {'bytes': (OUT / z).stat().st_size, 'sha256': sha256(OUT / z)} for z in ZIPS.values()},
            'distributions_taken_from_the_base_installation': extra,
            'note': 'No raw data set, no sealed evaluation file and no score of the prospective validation is in this package.'}
    (OUT / 'tools' / 'PACKAGE_INFO.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    (HERE / 'PACKAGE_INFO.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    print(json.dumps(info, indent=1)[:1500])


def main():
    a = argparse.ArgumentParser(); a.add_argument('--list', action='store_true'); x = a.parse_args()
    notes = collect(); summary(notes)
    if not x.list:
        build()


if __name__ == '__main__':
    main()
