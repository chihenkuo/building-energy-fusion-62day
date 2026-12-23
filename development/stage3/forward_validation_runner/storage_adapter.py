"""Immutable prepared-origin and target-free prediction storage (no model imports)."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import forward_core as core
import preparation_adapter as prep

ROLES = ('inner_fit', 'inner_es', 'full_refit', 'score_raw')
SPLITS = ('inner_fit', 'inner_es', 'full_refit', 'score_raw', 'inner_es_raw')


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def relative_file(root, name):
    root = Path(root).resolve(); candidate = (root/name).resolve()
    core.need(isinstance(name, str) and candidate.is_relative_to(root) and candidate != root,
              'Artifact path escapes its immutable directory')
    return candidate


def parquet_write(frame, path):
    import pyarrow as pa
    pa.set_cpu_count(2); pa.set_io_thread_count(2)
    core.need(not Path(path).exists(), 'Artifact overwrite forbidden')
    frame.to_parquet(path, index=False, engine='pyarrow')
    with Path(path).open('r+b') as f: os.fsync(f.fileno())


def parquet_read(path, *, columns=None):
    import pyarrow as pa
    pa.set_cpu_count(2); pa.set_io_thread_count(2)
    return pd.read_parquet(path, columns=columns, engine='pyarrow')


def record(path, root):
    path = Path(path)
    return {'path': path.relative_to(root).as_posix(), 'sha256': prep.file_sha(path), 'bytes': path.stat().st_size}


def verify_artifact(root, artifact):
    p = relative_file(root, artifact['path'])
    core.need(p.is_file() and p.stat().st_size == artifact['bytes'] and prep.file_sha(p) == artifact['sha256'],
              'Artifact hash/size mismatch: ' + artifact['path'])
    return p


def validate_prepared(prepared, binding):
    prep.require_binding(binding)
    core.need(prepared.binding_sha256 == binding.release_sha256 and prepared.origin in core.ORIGINS,
              'Prepared identity differs from binding/origin')
    core.need(set(prepared.roles) == set(ROLES) and set(prepared.splits) == set(SPLITS) | {'_origin'}, 'Wrong role roster')
    # The excluded early legacy rows are unnecessary to reconstruct these roles.
    union = pd.concat([prepared.splits[n] for n in ('inner_fit', 'inner_es_raw', 'score_raw')], ignore_index=True)
    expected = core.split_metadata(union, prepared.origin)
    for name in SPLITS:
        pd.testing.assert_frame_equal(prepared.splits[name], expected[name], check_exact=True)
    core.need(prepared.splits['_origin'] == prepared.origin and len(prepared.contract['columns']) == 67, 'Wrong feature/origin contract')
    dtypes = None
    for name in ROLES:
        role = prepared.roles[name]
        pd.testing.assert_frame_equal(role.metadata, prepared.splits[name], check_exact=True)
        core.need(len(role.features) == len(role.metadata) and prep.feature_contract(role.features) == prepared.contract,
                  'Prepared feature/metadata contract differs')
        current = {c: str(role.features[c].dtype) for c in role.features}
        if dtypes is None: dtypes = current
        core.need(current == dtypes, 'Feature dtypes differ between roles')
        if name == 'score_raw': core.need(role.target_log is None, 'Outer targets forbidden in storage')
        else:
            y = np.asarray(role.target_log)
            core.need(y.shape == (len(role.metadata),) and y.dtype == np.dtype('float32') and np.isfinite(y).all()
                      and (y >= 0).all(), 'Invalid native prior target array')
    core.need(tuple(prepared.contract['categoricals']['primary_use']['values']) == prepared.public_primary_use_values,
              'Public dictionary changed')
    return dtypes


def save_prepared(prepared, destination, binding, source_pins, *, mock_only=False, writer=parquet_write):
    dtypes = validate_prepared(prepared, binding)
    dest = Path(destination); dest.mkdir(parents=True, exist_ok=False)
    artifacts = []; splits = {}; roles = {}
    for name in SPLITS:
        p = dest/(name + '_metadata.parquet'); writer(prepared.splits[name], p)
        splits[name] = record(p, dest); artifacts.append(splits[name])
    for name in ROLES:
        role = prepared.roles[name]; x = role.features.copy()
        # Integer categories are explicitly encoded and restored from the full
        # public dictionary; Parquet's pandas integer-category handling varies.
        for col in prepared.contract['categoricals']: x[col] = x[col].cat.codes.astype('int32')
        p = dest/(name + '_features.parquet'); writer(x, p)
        row = {'metadata': splits[name], 'features': record(p, dest), 'target': None, 'rows': len(x)}
        artifacts.append(row['features'])
        if name != 'score_raw':
            p = dest/(name + '_target_log.npy')
            with p.open('xb') as f:
                np.save(f, role.target_log, allow_pickle=False); f.flush(); os.fsync(f.fileno())
            row['target'] = record(p, dest); artifacts.append(row['target'])
        roles[name] = row
    manifest = {'schema_version': 1, 'status': ('MOCK_ONLY_' if mock_only else '') + 'COMPLETE_PREPARED_ORIGIN',
        'origin': prepared.origin, 'binding_sha256': binding.release_sha256, 'capacity_audit_sha256': binding.audit_sha256,
        'feature_contract': prepared.contract, 'feature_dtypes': dtypes, 'public_primary_use_values': list(prepared.public_primary_use_values),
        'splits': splits, 'roles': roles, 'artifacts': artifacts, 'source_sha256': source_pins,
        'outer_targets_stored': False, 'complete': True, 'mock_only': mock_only}
    for a in artifacts: verify_artifact(dest, a)
    write_json(dest/'manifest.json', manifest)  # Last write is the completion marker.
    return {'origin': prepared.origin, 'manifest_path': str((dest/'manifest.json').resolve()),
            'manifest_sha256': prep.file_sha(dest/'manifest.json')}


def load_prepared(manifest_path, expected_sha256, binding, source_pins, *, mock_only=False, reader=parquet_read):
    prep.require_binding(binding); path = Path(manifest_path); dest = path.parent
    core.need(prep.file_sha(path) == expected_sha256, 'Prepared manifest not externally pinned')
    m = read_json(path)
    core.need(m['status'] == ('MOCK_ONLY_' if mock_only else '') + 'COMPLETE_PREPARED_ORIGIN' and m['complete'] is True,
              'Prepared origin incomplete/wrong execution mode')
    core.need(m['binding_sha256'] == binding.release_sha256 and m['capacity_audit_sha256'] == binding.audit_sha256
              and m['source_sha256'] == source_pins and m['outer_targets_stored'] is False, 'Prepared source identity changed')
    core.need(set(m['splits']) == set(SPLITS) and set(m['roles']) == set(ROLES), 'Wrong stored roles')
    expected_names = {n+'_metadata.parquet' for n in SPLITS} | {n+'_features.parquet' for n in ROLES} | {
        n+'_target_log.npy' for n in ROLES if n != 'score_raw'}
    core.need({a['path'] for a in m['artifacts']} == expected_names and len(m['artifacts']) == len(expected_names), 'Artifact roster differs')
    indexed = {a['path']: a for a in m['artifacts']}
    for a in m['artifacts']: verify_artifact(dest, a)  # All hashes before any array/table decode.
    splits = {}
    for name in SPLITS:
        a = m['splits'][name]
        core.need(a == indexed[name+'_metadata.parquet'], 'Split artifact differs from inventory')
        splits[name] = reader(relative_file(dest, a['path']))
    splits['_origin'] = m['origin']; roles = {}
    for name in ROLES:
        row = m['roles'][name]
        core.need(row['metadata'] == m['splits'][name] and row['features'] == indexed[name+'_features.parquet'], 'Role artifact mismatch')
        x = reader(relative_file(dest, row['features']['path']))
        core.need(list(x.columns) == m['feature_contract']['columns'], 'Stored feature columns changed')
        for col, cat in m['feature_contract']['categoricals'].items():
            codes = x[col].to_numpy()
            core.need(codes.dtype == np.dtype('int32') and (codes >= -1).all() and (codes < len(cat['values'])).all(), 'Invalid stored category code')
            x[col] = pd.Categorical.from_codes(codes, categories=cat['values'], ordered=cat['ordered'])
        target = None
        if name == 'score_raw': core.need(row['target'] is None, 'Stored outer target is forbidden')
        else:
            core.need(row['target'] == indexed[name+'_target_log.npy'], 'Prior target artifact mismatch')
            target = np.load(relative_file(dest, row['target']['path']), allow_pickle=False)
        core.need(len(x) == row['rows'], 'Stored role row count changed')
        roles[name] = prep.RoleData(splits[name].copy(), x, target)
    result = prep.PreparedOrigin(m['origin'], binding.release_sha256, splits, roles, m['feature_contract'], tuple(m['public_primary_use_values']))
    core.need(validate_prepared(result, binding) == m['feature_dtypes'], 'Stored feature dtypes changed')
    for a in m['artifacts']: verify_artifact(dest, a)
    core.need(prep.file_sha(path) == expected_sha256, 'Prepared manifest changed while reading')
    return result


def save_prediction(frame, expected_metadata, destination, *, writer=parquet_write):
    core.need(list(frame.columns) == prep.META + ['prediction_log'], 'Prediction output must be target-free')
    pd.testing.assert_frame_equal(frame[prep.META], expected_metadata.reset_index(drop=True), check_exact=True)
    p = frame.prediction_log.to_numpy()
    core.need(p.dtype == np.dtype('float32') and np.isfinite(p).all() and (p >= 0).all(), 'Invalid clipped native prediction')
    path = Path(destination); writer(frame, path)
    return {'path': str(path.resolve()), 'sha256': prep.file_sha(path), 'bytes': path.stat().st_size, 'rows': len(frame)}
