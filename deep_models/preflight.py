"""T2-4 preflight (CPU only, no torch import): can the jobs of a plan be reproduced from the files present?

    python preflight.py [--plan queue_plan.csv] [--skip-weights]

Checks, for every original batch that the plan touches:
  * every file pinned in the original frozen release still exists with the pinned SHA-256 (code, vendored
    third-party sources, prepared panels, GPT-2 weights; the Chronos-2 / TimesFM weights are pinned in the same
    releases but are not used by any trainable family and are skipped);
  * the installed package versions equal the versions frozen in the release;
  * the prepared panel and the stored original run of every planned job exist; the planned output is free or finished.
Exit code 0 only if everything passes.  Writes nothing.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
import csv
import importlib.metadata as metadata
import sys
from pathlib import Path

import t24_common as C
from t24_common import log

UNUSED_WEIGHTS = ('weights' + os.sep + 'chronos2' + os.sep, 'weights' + os.sep + 'timesfm3' + os.sep)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--plan', type=Path, default=C.HERE / 'queue_plan.csv')
    a.add_argument('--skip-weights', action='store_true', help='do not hash model.safetensors files (faster)')
    x = a.parse_args(argv)
    with x.plan.open(encoding='utf-8', newline='') as f:
        jobs = list(csv.DictReader(f))
    problems = []; releases = {}
    for j in jobs:
        try:
            family = C.check_job(j['dataset'], j['family'], j['origin'], int(j['meter']))
            C.config_spec(family, j['config'])
        except ValueError as e:
            problems.append(f"job {j['job_id']}: {e}"); continue
        batch = C.FAMILIES[family]['batch']
        releases[str(C.BATCHES[batch]['release'][j['dataset']])] = C.BATCHES[batch]['release'][j['dataset']]
        if not (C.panel_dir(j['dataset'], j['origin']) / 'manifest.json').exists():
            problems.append(f"job {j['job_id']}: missing panel")
        if not (C.original_run_dir(j['dataset'], family, j['origin'], int(j['meter'])) / 'result.json').exists():
            problems.append(f"job {j['job_id']}: missing stored original run")
        out = C.HERE / j['output_dir']
        expected = C.new_run_dir(C.HERE / 'runs', j['dataset'], family, j['origin'], int(j['meter']), int(j['seed']), j['config'])
        if out.resolve() != expected.resolve():
            problems.append(f"job {j['job_id']}: output_dir does not match run_deep.py layout")
        if out.exists() and not (out / 'result.json').exists():
            problems.append(f"job {j['job_id']}: {out} exists without result.json (inspect; it will not be re-run)")
    log('PLAN', x.plan.name, 'jobs', len(jobs), 'releases', len(releases))
    hashed = {}
    for name, path in releases.items():
        release = C.read_json(path); ok = skipped = 0
        for file, expected in release['pins'].items():
            if any(part in file for part in UNUSED_WEIGHTS) or (x.skip_weights and file.endswith('.safetensors')):
                skipped += 1; continue
            p = Path(file)
            if not p.exists():
                problems.append(f'{path.name}: missing {file}'); continue
            if file not in hashed:
                hashed[file] = C.sha256(p)
            if hashed[file] != expected:
                problems.append(f'{path.name}: changed {file}')
            else:
                ok += 1
        for package, version in release['package_versions'].items():
            try:
                installed = metadata.version(package)
            except metadata.PackageNotFoundError:
                installed = None
            if installed != version:
                problems.append(f'{path.name}: package {package} is {installed}, release froze {version}')
        log('RELEASE', name.replace(str(C.RESEARCH), 'R'), 'pins', len(release['pins']), 'verified', ok, 'skipped', skipped)
    if Path(sys.executable).resolve().parent.parent.name != '.venv-timeseries':
        problems.append(f'interpreter is {sys.executable}, expected R/.venv-timeseries')
    for p in problems[:50]:
        log('PROBLEM', p)
    log('PREFLIGHT_OK' if not problems else f'PREFLIGHT_FAILED ({len(problems)} problems)')
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
