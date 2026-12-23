"""Validate complete, hash-bound forecast artifacts before target scoring.

This module has no target reader. Passing this gate establishes artifact coverage,
not proof of historical non-exposure, preregistration, or model superiority.
The caller must retain the expected release digest independently before fitting.
"""
from pathlib import Path
import hashlib
import io
import json
import numpy as np
import pandas as pd
from calendar_policy import schedule
from score_kernel import META, UNITS, need, validate_grid, align
import history_cleaning_v1 as history_cleaning


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def blob(record, root):
    """Read/hash the same immutable snapshot subsequently parsed by the caller."""
    need(set(record) == {'path', 'sha256'}, 'Exact artifact binding required')
    path = (root / record['path']).resolve()
    need(path.is_relative_to(root), 'Artifact escapes isolated evaluation directory')
    raw = path.read_bytes()
    need(digest(raw) == record['sha256'], 'Artifact hash mismatch')
    return raw


def verify(release_path, *, expected_release_sha256, inventory_path):
    release_path = Path(release_path).resolve()
    root = release_path.parent
    raw = release_path.read_bytes()
    need(digest(raw) == expected_release_sha256, 'Release differs from pre-fit commitment')
    release = json.loads(raw)
    need(release['schema'] == 'independent_prediction_barrier_v2', 'Unsupported schema')
    need(release['status'] == 'frozen', 'Draft release cannot unlock evaluation')
    need(release['target_units'] == UNITS, 'Target-unit bindings differ')
    # These are required declarations; external review must establish their meaning.
    for name in ['primary_contrast', 'weather_policy', 'adaptation_policy',
                 'missing_target_policy', 'uncertainty_and_multiplicity_policy']:
        need(isinstance(release.get(name), str) and release[name].strip(), 'Missing protocol declaration: ' + name)
    need(release.get('history_cleaning_policy') == history_cleaning.contract(), 'Historical cleaning policy differs or is missing')
    need('history_cleaning_implementation' in release, 'Historical cleaning implementation is missing')
    policy_code = blob(release['history_cleaning_implementation'], root)
    need(digest(policy_code) == digest(Path(history_cleaning.__file__).read_bytes()),
         'Historical cleaning implementation differs from verified module')
    models = release['models']
    need(isinstance(models, list) and len(models) >= 2, 'Candidate and control required')
    names = [m['name'] for m in models]
    need(all(isinstance(n, str) and n.strip() for n in names) and len(set(names)) == len(names), 'Duplicate/empty model name')
    need([m['role'] for m in models].count('candidate') == 1 and
         all(m['role'] in {'candidate', 'control'} for m in models), 'One primary candidate required')
    for model in models:
        need(model['artifacts'], 'Missing pinned model/code/config artifacts')
        for item in model['artifacts']:
            blob(item, root)
    required = {(w['dataset'], str(w['origin'].date())) for w in schedule()}
    windows = release['windows']
    need(len(windows) == len(required) and {(w['dataset'], w['origin']) for w in windows} == required,
         'Incomplete or duplicate eight-window schedule')
    inventory_raw = Path(inventory_path).read_bytes()
    inventory = json.loads(inventory_raw)
    need(inventory['release_sha256'] == expected_release_sha256, 'Inventory binds another release')
    forecasts = inventory['forecasts']
    expected = {(ds, origin, name) for ds, origin in required for name in names}
    keys = [(x['dataset'], x['origin'], x['model']) for x in forecasts]
    need(len(keys) == len(expected) and set(keys) == expected, 'Incomplete/duplicate/unregistered forecast roster')
    lookup = {k: x for k, x in zip(keys, forecasts)}
    reports = []
    # Work one window at a time to avoid keeping all large panels in memory.
    for w in windows:
        ds, origin = w['dataset'], w['origin']
        ledger = pd.read_parquet(io.BytesIO(blob(w['ledger'], root)))
        ledger = validate_grid(ledger, ds, origin)
        need(len(ledger) == w['expected_metadata_rows'], 'Ledger population differs from frozen metadata count')
        for name in names:
            item = lookup[(ds, origin, name)]
            receipt = json.loads(blob(item['receipt'], root))
            need(receipt['release_sha256'] == expected_release_sha256 and receipt['state'] == 'PREDICTIONS_COMPLETE',
                 'Receipt incomplete or bound to another release')
            need((receipt['dataset'], receipt['origin'], receipt['model']) == (ds, origin, name), 'Receipt identity differs')
            need(receipt['prediction'] == item['prediction'], 'Receipt and inventory disagree on prediction artifact')
            frame = pd.read_parquet(io.BytesIO(blob(item['prediction'], root)))
            values = align(frame, ledger, 'prediction_log')
            need(np.isfinite(values).all() and (values >= 0).all(), 'Missing/invalid forecast before truth filtering')
            reports.append(dict(dataset=ds, origin=origin, model=name, metadata_rows=len(ledger),
                                prediction_sha256=item['prediction']['sha256']))
    return dict(status='PASS_COMPLETE_FORECAST_ARTIFACT_BARRIER',
                release_sha256=expected_release_sha256, inventory_sha256=digest(inventory_raw),
                windows=len(required), models=len(names), forecasts=reports,
                targets_read=False, history_cleaning_implementation_sha256=digest(policy_code),
                limitation='The scoring orchestrator must enforce this gate and preserve the independent pre-fit commitment. '
                           'Artifact consistency alone does not prove absence of earlier outcome inspection.')
