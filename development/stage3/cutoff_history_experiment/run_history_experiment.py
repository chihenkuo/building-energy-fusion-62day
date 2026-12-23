"""Three matched cutoff/history arms; real target features and fits require admission.

--preflight decodes only five metadata columns and immutable assignment arrays.
--prepare-snapshots additionally requires explicit admission; never reads Jul-Aug
targets. Each --family requires the completed actual feature-alignment receipt.
"""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse, contextlib, gc, hashlib, importlib.metadata, json, time, traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import lightgbm as lgb
pa.set_cpu_count(2)
pa.set_io_thread_count(2)
HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
PREP = RESEARCH / 'stage3' / 'cutoff_history_preparation' / 'run_v2'
CACHE = RESEARCH / 'data_cache'
EXP = RESEARCH / 'experiments'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
ARRAY_NAMES = [f'{part}_{name}.npy' for part in ['train', 'dev']
               for name in ['row_ids', 'origin_index', 'horizon_hours', 'eligible_prior_row_count']]
sys.path.insert(0, str(EXP))
from run_screen import features, enrich, metrics, rmsle


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.writing')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def raw_sha(values):
    return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()


def matrix_sha(frame):
    h = hashlib.sha256()
    h.update(json.dumps(list(frame.columns)).encode('utf-8'))
    for start in range(0, len(frame), 100000):
        h.update(pd.util.hash_pandas_object(frame.iloc[start:start + 100000], index=True).to_numpy(dtype='<u8').tobytes())
    return h.hexdigest()


def log(text): print(time.strftime('%Y-%m-%d %H:%M:%S'), text, flush=True)


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, text):
        for stream in self.streams: stream.write(text); stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()


def versions():
    mods = {'numpy': np, 'pandas': pd, 'pyarrow': pa, 'lightgbm': lgb}
    result = {'python': sys.version, 'executable': sys.executable,
              'modules': {k: {'version': v.__version__, 'file': v.__file__,
                             'distribution': importlib.metadata.version(k)} for k, v in mods.items()}}
    environment = read(RESEARCH / 'stage2' / 'environment.json')
    for name, module in mods.items():
        assert module.__version__ == environment['modules'][name]['version'], name
        assert result['modules'][name]['distribution'] == module.__version__, name
    return result


def new_directory(tag):
    if not tag or Path(tag).name != tag: raise ValueError('A local tag is required')
    dest = HERE / tag
    if dest.exists(): raise FileExistsError(f'Refusing existing directory {dest}; use a new tag to retry')
    dest.mkdir()
    return dest


def history_api(cfg):
    from history_features import build_snapshots, attach_snapshots, CUTOFF_COLUMNS, LEVEL_COLUMNS, STATE_COLUMNS
    assert list(CUTOFF_COLUMNS) == cfg['cutoff_columns']
    assert list(LEVEL_COLUMNS) == cfg['level_columns']
    assert list(STATE_COLUMNS) == cfg['state_columns']
    return build_snapshots, attach_snapshots


def source_paths():
    return [Path(__file__), HERE / 'runner_config.json', HERE / 'proposed_protocol.json', HERE / 'history_features.py',
            EXP / 'run_screen.py', RESEARCH / 'stage3' / 'full_data_v1' / 'manifest.json',
            RESEARCH / 'stage3' / 'preparation' / 'full_clean_train_row_ids.npy',
            RESEARCH / 'stage2' / 'environment.json', RESEARCH / 'stage2' / 'requirements.lock.txt',
            RESEARCH.parent / 'building_metadata.csv', PREP / 'manifest.json', PREP / 'audit_invariants.json',
            EXP / 'meter_models_v1' / 'early_stop_row_ids.npy', *[PREP / name for name in ARRAY_NAMES]]


def admission_check(path, cfg, family=None):
    if not path: raise PermissionError('Explicit root admission JSON is required before real history generation or fit')
    path = Path(path).resolve()
    admission = read(path)
    assert admission['status'] == cfg['admission_status_required']
    assert set(admission['allowed_families']) == set(cfg['arms'])
    if family is not None: assert family in admission['allowed_families']
    admitted = admission['source_sha256']
    for p in source_paths(): assert admitted[str(p.resolve())] == sha(p), str(p)
    # Root records the reviewed synthetic receipt and pins every test source.
    receipt = Path(admission['synthetic_test_receipt']).resolve()
    assert sha(receipt) == admission['synthetic_test_receipt_sha256']
    synthetic = read(receipt)
    assert synthetic['status'] == 'passed_synthetic_only'
    assert synthetic['production_data_files_read'] == [] and synthetic['base_models_fitted'] == 0
    assert synthetic['real_target_feature_generation'] is False
    assert all(value is True for value in synthetic['checks'].values())
    for filename, digest in synthetic['source_sha256'].items():
        assert sha(receipt.parent / filename) == digest, filename
    assert admission['synthetic_tests_passed'] is True
    assert admission['metadata_preflight_reviewed'] is True
    assert admission['state_evidence_and_prior_art_reviewed'] is True
    for name, digest in admission['test_source_sha256'].items(): assert sha(name) == digest
    assert len(admission['test_source_sha256']) > 0
    return path, admission


def load_arrays(cfg):
    pm = read(PREP / 'manifest.json')
    assert pm['status'] == 'completed_metadata_only'
    assert pm['target_columns_decoded'] == []
    arrays = {}
    for name in ARRAY_NAMES:
        assert sha(PREP / name) == pm['artifacts_sha256'][name], name
        arrays[name[:-4]] = np.load(PREP / name, allow_pickle=False)
    for part, expected in [('train', cfg['expected_train_rows']), ('dev', cfg['expected_dev_rows'])]:
        ids = arrays[part + '_row_ids']
        assert len(ids) == expected and np.all(np.diff(ids) > 0)
        for key in ['origin_index', 'horizon_hours', 'eligible_prior_row_count']:
            assert len(arrays[part + '_' + key]) == len(ids)
        h = arrays[part + '_horizon_hours']
        assert np.all((h >= 0) & (h < 1488))
    assert np.isin(arrays['train_origin_index'], np.arange(6)).all()
    assert np.all(arrays['dev_origin_index'] == 6)
    assert not np.isin(arrays['train_row_ids'], arrays['dev_row_ids']).any()
    assert np.array_equal(arrays['train_row_ids'], np.load(RESEARCH / 'stage3' / 'preparation' / 'full_clean_train_row_ids.npy'))
    origins = {i: timestamp for i, timestamp in enumerate(pm['origin_index_to_timestamp'])}
    assert origins == {i: f'2016-{i + 1:02d}-01' for i in range(7)}
    return arrays, origins


def select_order(frame, ids):
    assert frame.original_row_id.is_unique
    pos = pd.Index(frame.original_row_id).get_indexer(ids)
    assert (pos >= 0).all()
    frame = frame.iloc[pos].copy().reset_index(drop=True)
    assert np.array_equal(frame.original_row_id.to_numpy(), ids)
    return frame


def verify_row_alignment(frame, part, arrays, origins):
    assert np.array_equal(frame.original_row_id.to_numpy(), arrays[part + '_row_ids'])
    origin_hours = np.array([np.datetime64(origins[i], 'h').astype('int64') for i in range(7)])
    target_hours = frame.timestamp.to_numpy(dtype='datetime64[h]').astype('int64')
    horizon = target_hours - origin_hours[arrays[part + '_origin_index']]
    assert np.array_equal(horizon, arrays[part + '_horizon_hours'])
    assert np.all((horizon >= 0) & (horizon < 1488))


def metadata_preflight(dest, cfg):
    runtime = versions()
    assert cfg['parameters'] == read(RESEARCH / 'stage3' / 'full_data_v1' / 'manifest.json')['parameters']
    arrays, origins = load_arrays(cfg)
    train = pd.read_parquet(CACHE / 'train_month01_06.parquet', columns=META)
    bad = train.building_id.eq(1099) | (train.building_id.le(104) & train.meter.eq(0) & train.timestamp.lt(pd.Timestamp('2016-05-20')))
    expected = train.loc[~bad].sort_values('original_row_id').original_row_id.to_numpy()
    assert np.array_equal(expected, arrays['train_row_ids'])
    train = select_order(train, arrays['train_row_ids'])
    dev = pd.read_parquet(CACHE / 'dev_month07_08.parquet', columns=META)
    assert np.array_equal(dev.original_row_id.to_numpy(), arrays['dev_row_ids'])
    for part, frame in [('train', train), ('dev', dev)]: verify_row_alignment(frame, part, arrays, origins)
    early_ids = np.load(EXP / 'meter_models_v1' / 'early_stop_row_ids.npy')
    early = pd.Index(arrays['dev_row_ids']).get_indexer(early_ids)
    assert len(early) == cfg['expected_early_rows'] and (early >= 0).all()
    by_meter = {}
    for meter in range(4):
        ti = np.flatnonzero(train.meter.to_numpy() == meter)
        vi = np.flatnonzero(dev.meter.to_numpy() == meter)
        eg = early[dev.meter.to_numpy()[early] == meter]
        el = np.searchsorted(vi, eg)
        assert np.array_equal(vi[el], eg)
        by_meter[str(meter)] = {'train_rows': len(ti), 'dev_rows': len(vi), 'early_rows': len(el),
            'train_ids_raw_sha256': raw_sha(arrays['train_row_ids'][ti]),
            'dev_ids_raw_sha256': raw_sha(arrays['dev_row_ids'][vi]),
            'empty_history_train_rows': int((arrays['train_eligible_prior_row_count'][ti] == 0).sum()),
            'empty_history_dev_rows': int((arrays['dev_eligible_prior_row_count'][vi] == 0).sum()),
            'train_horizon_min': int(arrays['train_horizon_hours'][ti].min()),
            'train_horizon_max': int(arrays['train_horizon_hours'][ti].max()),
            'dev_horizon_min': int(arrays['dev_horizon_hours'][vi].min()),
            'dev_horizon_max': int(arrays['dev_horizon_hours'][vi].max())}
    report = {'status': 'PASS_METADATA_ONLY_NOT_ADMITTED', 'versions': runtime,
              'train_rows': len(train), 'dev_rows': len(dev), 'early_rows': len(early), 'by_meter': by_meter,
              'expected_feature_counts': cfg['expected_feature_counts'], 'exact_fullclean_ids_once': True,
              'exact_origin_horizon_row_alignment': True, 'per_meter_early_alignment': True,
              'development_origin_july1_fixed': True, 'parameters_match_full_native': True,
              'columns_decoded': META, 'target_columns_decoded': [], 'real_snapshots_generated': False,
              'actual_history_feature_matrix_checked': False, 'base_models_fitted': 0,
              'sealed_sources_accessed': False, 'immutable_preparation_manifest_sha256': sha(PREP / 'manifest.json'),
              'script_sha256': sha(Path(__file__)), 'config_sha256': sha(HERE / 'runner_config.json')}
    write(dest / 'metadata_preflight.json', report)
    paths = source_paths()
    requirements = {'status': 'NOT_ADMITTED_REQUIRES_ROOT_REVIEW', 'required_status': cfg['admission_status_required'],
                    'allowed_families': cfg['arms'], 'source_sha256': {str(p.resolve()): sha(p) for p in paths if p.exists()},
                    'missing_sources': [str(p) for p in paths if not p.exists()],
                    'required_additional_fields': ['synthetic_test_receipt', 'synthetic_test_receipt_sha256',
                        'test_source_sha256', 'synthetic_tests_passed', 'metadata_preflight_reviewed', 'state_evidence_and_prior_art_reviewed']}
    write(dest / 'admission_requirements.json', requirements)
    log(json.dumps(report))


def load_frames(arrays, include_dev_target):
    train = select_order(pd.read_parquet(CACHE / 'train_month01_06.parquet'), arrays['train_row_ids'])
    if include_dev_target:
        dev = pd.read_parquet(CACHE / 'dev_month07_08.parquet')
    else:
        cols = [c for c in pq.read_schema(CACHE / 'dev_month07_08.parquet').names if c != 'meter_reading']
        dev = pd.read_parquet(CACHE / 'dev_month07_08.parquet', columns=cols)
        assert 'meter_reading' not in dev
    assert np.array_equal(dev.original_row_id.to_numpy(), arrays['dev_row_ids'])
    assert train.timestamp.max() < pd.Timestamp('2016-07-01')
    assert dev.timestamp.min() >= pd.Timestamp('2016-07-01') and dev.timestamp.max() < pd.Timestamp('2016-09-01')
    return train, dev


def make_matrix(frame, origin, horizon, snapshots, family, cfg, attach):
    native = enrich(features(frame), frame)
    assert len(native.columns) == 37 and native.index.equals(frame.index)
    assert not {'target', 'target_log', 'meter_reading', 'timestamp', 'original_row_id', 'row_id'}.intersection(native.columns)
    engineered = attach(frame[META], origin, horizon, snapshots)
    assert engineered.index.equals(frame.index)
    assert list(engineered.columns) == cfg['cutoff_columns'] + cfg['level_columns'] + cfg['state_columns']
    assert np.array_equal(engineered.forecast_horizon_hours.to_numpy(), horizon)
    assert np.array_equal(engineered.cutoff_month.to_numpy(), origin.astype('int64') + 1)
    assert not np.isinf(engineered.to_numpy()).any()
    columns = cfg['cutoff_columns'].copy()
    if family in ['cutoff_level', 'cutoff_state']: columns += cfg['level_columns']
    if family == 'cutoff_state': columns += cfg['state_columns']
    for col in columns: native[col] = engineered[col].to_numpy(copy=False)
    assert len(native.columns) == cfg['expected_feature_counts'][family]
    return native, engineered


def current_freeze(admission_path, admission):
    frozen = dict(admission['source_sha256'])
    frozen[str(admission_path)] = sha(admission_path)
    frozen.update(admission['test_source_sha256'])
    frozen[str(Path(admission['synthetic_test_receipt']).resolve())] = admission['synthetic_test_receipt_sha256']
    for name in ['train_month01_06.parquet', 'dev_month07_08.parquet']:
        frozen[str(CACHE / name)] = sha(CACHE / name)
    return frozen


def verify_freeze(frozen):
    for path, digest in frozen.items(): assert sha(path) == digest, path


def prepare_snapshots(dest, cfg, admission_path):
    admission_path, admission = admission_check(admission_path, cfg)
    runtime = versions()
    build, attach = history_api(cfg)
    frozen = current_freeze(admission_path, admission)
    write(dest / 'freeze_before_real_features.json', frozen)
    arrays, origins = load_arrays(cfg)
    train, dev = load_frames(arrays, include_dev_target=False)
    for part, frame in [('train', train), ('dev', dev)]: verify_row_alignment(frame, part, arrays, origins)
    history = train[META + ['meter_reading']]
    pairs = pd.concat([train[['building_id', 'meter']], dev[['building_id', 'meter']]], ignore_index=True).drop_duplicates().sort_values(['building_id', 'meter']).reset_index(drop=True)
    log('Build strict-cutoff snapshot table from fullclean Jan-Jun only; no Jul-Aug target decode')
    start = time.perf_counter()
    snapshots = build(history, pairs, origins)
    assert len(snapshots) == len(pairs) * len(origins)
    snapshots.to_parquet(dest / 'history_snapshots.parquet', index=False)
    # Real-data subset guard complements the helper's broader synthetic oracles.
    chosen = pairs.groupby('meter', sort=True).head(8)
    key = history.building_id.to_numpy(dtype='int64') * 4 + history.meter.to_numpy(dtype='int64')
    subset_keys = chosen.building_id.to_numpy(dtype='int64') * 4 + chosen.meter.to_numpy(dtype='int64')
    subset = history.loc[np.isin(key, subset_keys)].copy()
    perturbation = []
    for origin in [1, 3, 5]:
        cutoff = pd.Timestamp(origins[origin])
        reference = build(subset, chosen, {origin: origins[origin]})
        poisoned = subset.copy()
        future = poisoned.timestamp.ge(cutoff)
        poisoned.loc[future, 'meter_reading'] = poisoned.loc[future, 'meter_reading'] * 7 + 123.0
        changed = build(poisoned, chosen, {origin: origins[origin]})
        pd.testing.assert_frame_equal(reference, changed, check_exact=True)
        assert int(future.sum()) > 0
        perturbation.append({'origin': str(cutoff), 'future_rows_perturbed': int(future.sum()), 'unchanged_snapshots': True})
    del subset, poisoned, history, key
    gc.collect()
    alignment = {}
    for part, frame in [('train', train), ('dev', dev)]:
        alignment[part] = {}
        for meter in range(4):
            positions = np.flatnonzero(frame.meter.to_numpy() == meter)
            fm = frame.iloc[positions]
            origin, horizon = arrays[part + '_origin_index'][positions], arrays[part + '_horizon_hours'][positions]
            state, engineered = make_matrix(fm, origin, horizon, snapshots, 'cutoff_state', cfg, attach)
            assert np.array_equal(engineered.history_missing.to_numpy() == 1, arrays[part + '_eligible_prior_row_count'][positions] == 0)
            values = {}
            for family in cfg['arms']:
                matrix = state.iloc[:, :cfg['expected_feature_counts'][family]]
                values[family] = {'columns': list(matrix.columns), 'matrix_sha256_with_index': matrix_sha(matrix)}
            alignment[part][str(meter)] = {'rows': len(fm), 'row_ids_raw_sha256': raw_sha(fm.original_row_id.to_numpy()),
                                         'matrices': values, 'missing_history_matches_metadata_support': True}
            del fm, state, engineered
            gc.collect()
    verify_freeze(frozen)
    receipt = {'status': 'PASS_ACTUAL_FEATURE_ALIGNMENT', 'by_split_meter': alignment,
               'all_fullclean_train_rows_checked': len(train), 'all_raw_dev_covariate_rows_checked': len(dev),
               'matrix_prefixes_matched': True, 'actual_subset_future_target_perturbations': perturbation,
               'real_subset_guard_scope': '32 or fewer metadata-selected pairs; helper synthetic tests provide additional semantic oracles',
               'jul_aug_target_columns_decoded': [], 'history_source_cutoff': '2016-07-01 exclusive',
               'snapshot_sha256': sha(dest / 'history_snapshots.parquet')}
    write(dest / 'actual_feature_preflight.json', receipt)
    write(dest / 'manifest.json', {'status': 'completed_actual_feature_preflight', 'versions': runtime,
          'source_sha256': frozen, 'snapshot_sha256': receipt['snapshot_sha256'],
          'actual_preflight_sha256': sha(dest / 'actual_feature_preflight.json'),
          'rows_in_snapshot_table': len(snapshots), 'pair_count': len(pairs),
          'history_train_ids_sha256': sha(PREP / 'train_row_ids.npy'),
          'history_native_rows': len(train), 'jul_aug_targets_read': False,
          'base_models_fitted': 0, 'sealed_sources_read': False, 'elapsed_seconds': time.perf_counter() - start})
    log('ACTUAL FEATURE PREFLIGHT PASS; no models fitted')


def run_family(dest, family, cfg, admission_path, snapshot_tag):
    started = time.perf_counter()
    admission_path, admission = admission_check(admission_path, cfg, family)
    runtime = versions()
    _, attach = history_api(cfg)
    if Path(snapshot_tag).name != snapshot_tag: raise ValueError('Snapshots must use a local tag')
    sd = HERE / snapshot_tag
    sm = read(sd / 'manifest.json')
    assert sm['status'] == 'completed_actual_feature_preflight' and sm['jul_aug_targets_read'] is False
    verify_freeze(sm['source_sha256'])
    assert sha(sd / 'history_snapshots.parquet') == sm['snapshot_sha256']
    assert sha(sd / 'actual_feature_preflight.json') == sm['actual_preflight_sha256']
    actual = read(sd / 'actual_feature_preflight.json')
    assert actual['status'] == 'PASS_ACTUAL_FEATURE_ALIGNMENT'
    frozen = current_freeze(admission_path, admission)
    for p in [sd / 'manifest.json', sd / 'history_snapshots.parquet', sd / 'actual_feature_preflight.json']:
        frozen[str(p)] = sha(p)
    write(dest / 'freeze_before_fit.json', frozen)
    write(dest / 'config_before_fit.json', cfg)
    arrays, origins = load_arrays(cfg)
    snapshots = pd.read_parquet(sd / 'history_snapshots.parquet')
    train, dev = load_frames(arrays, include_dev_target=True)
    for part, frame in [('train', train), ('dev', dev)]: verify_row_alignment(frame, part, arrays, origins)
    y = np.log1p(train.meter_reading.to_numpy(dtype='float32'))
    vy = np.log1p(dev.meter_reading.to_numpy(dtype='float32'))
    assert np.isfinite(y).all() and np.isfinite(vy).all()
    early_ids = np.load(EXP / 'meter_models_v1' / 'early_stop_row_ids.npy')
    early = pd.Index(arrays['dev_row_ids']).get_indexer(early_ids)
    assert len(early) == cfg['expected_early_rows'] and (early >= 0).all()
    np.save(dest / 'train_row_ids.npy', arrays['train_row_ids'])
    np.save(dest / 'early_stop_row_ids.npy', early_ids)
    np.save(dest / 'development_row_ids.npy', arrays['dev_row_ids'])
    manifest = {'status': 'running', 'model': family, 'versions': runtime, 'parameters': cfg['parameters'],
                'train_rows': len(train), 'development_rows': len(dev), 'early_rows': len(early),
                'origin_horizon_array_sha256': {name: sha(PREP / name) for name in ARRAY_NAMES},
                'source_sha256': frozen, 'completed_meters': [], 'sealed_labels_accessed': False,
                'thread_ceiling': 2, 'gpu_use': False, 'snapshot_preparation': str(sd),
                'evaluation_scope': 'Previously exposed Jul-Aug development; fixed July1 origin and no energy feedback',
                'runtime_scope': cfg['runtime_scope']}
    write(dest / 'manifest.json', manifest)
    pred, raw_pred = np.full(len(dev), np.nan, dtype='float32'), np.full(len(dev), np.nan, dtype='float32')
    records = []
    for meter in range(4):
        ti, vi = np.flatnonzero(train.meter.to_numpy() == meter), np.flatnonzero(dev.meter.to_numpy() == meter)
        eg = early[dev.meter.to_numpy()[early] == meter]
        el = np.searchsorted(vi, eg)
        assert np.array_equal(vi[el], eg)
        tm, vm = train.iloc[ti], dev.iloc[vi]
        fs = time.perf_counter()
        tx, _ = make_matrix(tm, arrays['train_origin_index'][ti], arrays['train_horizon_hours'][ti], snapshots, family, cfg, attach)
        vx, _ = make_matrix(vm, arrays['dev_origin_index'][vi], arrays['dev_horizon_hours'][vi], snapshots, family, cfg, attach)
        for part, matrix, frame in [('train', tx, tm), ('dev', vx, vm)]:
            matched = actual['by_split_meter'][part][str(meter)]
            assert raw_sha(frame.original_row_id.to_numpy()) == matched['row_ids_raw_sha256']
            assert list(matrix.columns) == matched['matrices'][family]['columns']
            assert matrix_sha(matrix) == matched['matrices'][family]['matrix_sha256_with_index']
        assert list(tx.columns) == list(vx.columns)
        cats = [c for c in tx if isinstance(tx[c].dtype, pd.CategoricalDtype)]
        for c in cats: assert np.array_equal(tx[c].cat.categories, vx[c].cat.categories)
        feature_seconds = time.perf_counter() - fs
        write(dest / f'meter{meter}_features.json', {'names': list(tx.columns), 'categorical': cats,
              'category_mapping': {c: [str(v) for v in tx[c].cat.categories] for c in cats},
              'actual_preflight_matrix_hashes_matched': True})
        np.save(dest / f'train_meter{meter}_row_ids.npy', arrays['train_row_ids'][ti])
        np.save(dest / f'early_meter{meter}_row_ids.npy', arrays['dev_row_ids'][eg])
        verify_freeze(frozen)
        model = lgb.LGBMRegressor(**cfg['parameters'])
        log(f'FIT {family} meter={meter} train={len(ti):,} early={len(el):,} features={len(tx.columns)}')
        start = time.perf_counter()
        model.fit(tx, y[ti], eval_set=[(vx.iloc[el], vy[eg])],
                  eval_metric=lambda yt, yp: ('rmsle_clipped_unweighted', rmsle(yt, yp), False),
                  callbacks=[lgb.early_stopping(cfg['early_stopping_rounds'], first_metric_only=True, verbose=False), lgb.log_evaluation(100)])
        fit_seconds = time.perf_counter() - start
        mp = dest / f'meter{meter}.txt'
        mp.write_text(model.booster_.model_to_string(), encoding='utf-8')
        restored = lgb.Booster(model_str=mp.read_text(encoding='utf-8'))
        check = vx.iloc[:128]
        np.testing.assert_allclose(model.predict(check, num_threads=2), restored.predict(check, num_threads=2), rtol=0, atol=1e-12)
        start = time.perf_counter()
        raw = restored.predict(vx, num_threads=2).astype('float32')
        assert np.isfinite(raw).all()
        p = np.maximum(raw, 0)
        prediction_seconds = time.perf_counter() - start
        pred[vi], raw_pred[vi] = p, raw
        frame = vm[META].copy()
        frame['target_log'], frame[family], frame['raw_prediction_log'] = vy[vi], p, raw
        frame['forecast_horizon_hours'] = arrays['dev_horizon_hours'][vi]
        frame.to_parquet(dest / f'dev_meter{meter}_predictions.parquet', index=False)
        rec = {'model': family, 'meter': meter, 'train_rows': len(ti), 'early_rows': len(el),
               **metrics(vm, vy[vi], p), 'best_iteration': model.best_iteration_, 'train_seconds': fit_seconds,
               'prediction_seconds': prediction_seconds, 'feature_seconds': feature_seconds,
               'serialized_prediction_roundtrip_passed': True, 'model_sha256': sha(mp),
               'prediction_sha256': sha(dest / f'dev_meter{meter}_predictions.parquet')}
        records.append(rec)
        write(dest / 'meter_results.json', records)
        write(dest / f'meter{meter}_training_curve.json', model.evals_result_)
        manifest['completed_meters'].append(meter)
        write(dest / 'manifest.json', manifest)
        log(json.dumps(rec))
        del tx, vx, tm, vm, model, restored, frame
        gc.collect()
    assert np.isfinite(pred).all() and np.isfinite(raw_pred).all()
    assert np.array_equal(pred, np.maximum(raw_pred, 0))
    final = dev[META].copy()
    final['target_log'], final[family], final['raw_prediction_log'] = vy, pred, raw_pred
    final['forecast_horizon_hours'], final['origin_index'] = arrays['dev_horizon_hours'], arrays['dev_origin_index']
    final.to_parquet(dest / 'dev_predictions.parquet', index=False)
    # Whole saved-prediction arithmetic check before declaring completion.
    saved = pd.read_parquet(dest / 'dev_predictions.parquet')
    assert np.array_equal(saved.original_row_id.to_numpy(), arrays['dev_row_ids'])
    assert np.array_equal(saved.target_log.to_numpy(), vy)
    assert np.array_equal(saved[family].to_numpy(), np.maximum(saved.raw_prediction_log.to_numpy(), 0))
    overall = metrics(dev, vy, pred)
    recomputed = float(np.sqrt(np.mean((saved.target_log.to_numpy(dtype='float64') - saved[family].to_numpy(dtype='float64')) ** 2)))
    assert abs(overall['rmsle'] - recomputed) < 1e-12
    for rec in records: assert abs(overall['by_meter'][str(rec['meter'])] - rec['rmsle']) < 1e-12
    result = {'model': family, **overall, 'train_seconds': sum(r['train_seconds'] for r in records),
              'prediction_seconds': sum(r['prediction_seconds'] for r in records),
              'feature_seconds': sum(r['feature_seconds'] for r in records),
              'best_iterations_by_meter': {str(r['meter']): r['best_iteration'] for r in records},
              'all_model_roundtrips_passed': True, 'saved_prediction_formula_passed': True,
              'predictions_sha256': sha(dest / 'dev_predictions.parquet')}
    verify_freeze(frozen)
    write(dest / 'results.json', [result])
    manifest.update(status='completed', end_to_end_seconds=time.perf_counter() - started,
                    source_freeze_rechecked_after_fit=True, predictions_sha256=result['predictions_sha256'])
    write(dest / 'manifest.json', manifest)
    log('COMPLETE ' + json.dumps(result))


def main():
    ap = argparse.ArgumentParser()
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument('--preflight', action='store_true')
    choice.add_argument('--prepare-snapshots', action='store_true')
    choice.add_argument('--family', choices=['cutoff_direct', 'cutoff_level', 'cutoff_state'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--admission')
    ap.add_argument('--snapshots-tag')
    args = ap.parse_args()
    cfg = read(HERE / 'runner_config.json')
    # Reject unauthorized real-data work before creating a run directory.
    if not args.preflight: admission_check(args.admission, cfg, args.family)
    if args.family and not args.snapshots_tag: ap.error('--snapshots-tag is required for fits')
    dest = new_directory(args.tag)
    with (dest / 'run.log').open('w', encoding='utf-8') as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
            try:
                if args.preflight: metadata_preflight(dest, cfg)
                elif args.prepare_snapshots: prepare_snapshots(dest, cfg, args.admission)
                else: run_family(dest, args.family, cfg, args.admission, args.snapshots_tag)
            except Exception as err:
                traceback.print_exc()
                write(dest / 'failure.json', {'error': repr(err), 'when_utc': pd.Timestamp.now(tz='UTC').isoformat()})
                raise


if __name__ == '__main__': main()
