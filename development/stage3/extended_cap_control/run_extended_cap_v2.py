"""Two fixed meter1 refits with a higher cap; original other-meter bytes are reused."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse, contextlib, gc, hashlib, json, re, shutil, time, traceback, uuid
import numpy as np
import pandas as pd
import pyarrow as pa
import lightgbm as lgb
pa.set_cpu_count(2); pa.set_io_thread_count(2)
HERE = Path(__file__).resolve().parent
STAGE3 = HERE.parent
RESEARCH = STAGE3.parent
OLD = STAGE3 / 'full_data_v1'
CACHE = RESEARCH / 'data_cache'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
FAMILIES = ['full_meter_lgb_native', 'full_meter_lgb_standard_clock_context']
sys.path.insert(0, str(STAGE3))
from run_full_data import features, enrich, metrics, rmsle, attach, make_weather_context, STANDARD_OFFSETS


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def dump(p, value):
    temp = Path(p).with_suffix(Path(p).suffix + '.writing')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def rawsha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def matrix_sha(x):
    schema = {'columns': list(x.columns), 'dtypes': [str(x[c].dtype) for c in x],
              'categories': {c: x[c].cat.categories.tolist() for c in x if isinstance(x[c].dtype, pd.CategoricalDtype)}}
    h = hashlib.sha256(json.dumps(schema, sort_keys=True, default=str).encode())
    for start in range(0, len(x), 100000):
        h.update(pd.util.hash_pandas_object(x.iloc[start:start + 100000], index=False).to_numpy(dtype='<u8').tobytes())
    return h.hexdigest()


def category_schema(x):
    """Persist vocabulary/index type/order/codes because numeric categories may decode as numbers."""
    result = {'schema_version': 1, 'columns': list(x.columns), 'rows': len(x),
              'dtypes': {c: str(x[c].dtype) for c in x}, 'categoricals': {}}
    for column in x:
        if not isinstance(x[column].dtype, pd.CategoricalDtype): continue
        index = x[column].cat.categories
        dtype = {'name': str(index.dtype)}
        if isinstance(index.dtype, pd.StringDtype):
            dtype.update(storage=index.dtype.storage, na_value='pd.NA' if index.dtype.na_value is pd.NA else 'nan')
        meta = {'index_type': type(index).__name__, 'index_name': index.name, 'dtype': dtype,
            'values': index.tolist(), 'ordered': bool(x[column].cat.ordered),
            'codes_int64_sha256': rawsha(x[column].cat.codes.to_numpy(dtype='int64')),
            'missing_mask_sha256': rawsha(x[column].isna().to_numpy(dtype='bool'))}
        if isinstance(index, pd.RangeIndex): meta.update(start=index.start, stop=index.stop, step=index.step)
        result['categoricals'][column] = meta
    return result


def restore_categories(frame, schema):
    assert schema['schema_version'] == 1 and list(frame.columns) == schema['columns'] and len(frame) == schema['rows']
    result = frame.copy()
    for column, meta in schema['categoricals'].items():
        if meta['index_type'] == 'RangeIndex':
            index = pd.RangeIndex(meta['start'], meta['stop'], meta['step'], name=meta['index_name'])
        else:
            dtype = meta['dtype']['name']
            if 'storage' in meta['dtype']:
                dtype = pd.StringDtype(storage=meta['dtype']['storage'],
                    na_value=pd.NA if meta['dtype']['na_value'] == 'pd.NA' else np.nan)
            index = pd.Index(meta['values'], dtype=dtype, name=meta['index_name'])
        assert index.tolist() == meta['values']
        # Unknown decoded values must fail instead of silently becoming a missing category.
        missing_before = result[column].isna().to_numpy(dtype='bool')
        assert result.loc[~missing_before, column].isin(index).all(), 'Decoded value outside frozen category vocabulary'
        result[column] = pd.Categorical(result[column], categories=index, ordered=meta['ordered'])
        np.testing.assert_array_equal(result[column].isna().to_numpy(dtype='bool'), missing_before)
        assert rawsha(result[column].cat.codes.to_numpy(dtype='int64')) == meta['codes_int64_sha256']
        assert rawsha(result[column].isna().to_numpy(dtype='bool')) == meta['missing_mask_sha256']
        assert result[column].cat.ordered == meta['ordered']
    assert {c: str(result[c].dtype) for c in result} == schema['dtypes']
    return result


def write_matrix(frame, path):
    dump(path.with_suffix('.schema.json'), category_schema(frame))
    frame.to_parquet(path, index=False)


def read_matrix(path):
    return restore_categories(pd.read_parquet(path), read(path.with_suffix('.schema.json')))


def check_category_roundtrip():
    # Real Parquet codec, entirely synthetic rows; keep the small artifacts for inspection.
    folder = HERE / ('synthetic_category_v2_' + uuid.uuid4().hex[:12]); folder.mkdir()
    original = pd.DataFrame({
        'numeric_no_missing': pd.Categorical([0, 3, 1, 1, 3], categories=pd.RangeIndex(0, 8), ordered=False),
        'numeric_range': pd.Categorical([0, 3, None, 1, 3], categories=pd.RangeIndex(0, 8), ordered=False),
        'numeric_nonconsecutive': pd.Categorical([-3, 7, None, 2, -3], categories=[99, -3, 7, 2, 500], ordered=True),
        'string_category': pd.Categorical(['school', None, 'office', 'school', 'office'],
            categories=['unused', 'office', 'school', 'other_unused'], ordered=True),
        'value': np.array([1., 2., np.nan, 4., 5.], dtype='float32')}, index=[9, 2, 9, 0, 4])
    path = folder / 'matrix.parquet'; write_matrix(original, path)
    decoded = pd.read_parquet(path); restored = read_matrix(path)
    pd.testing.assert_frame_equal(restored, original.reset_index(drop=True), check_exact=True)
    assert matrix_sha(restored) == matrix_sha(original)
    assert isinstance(restored.numeric_range.cat.categories, pd.RangeIndex)
    assert str(decoded.numeric_no_missing.dtype) == 'int64'
    assert restored.numeric_nonconsecutive.cat.categories.tolist() == [99, -3, 7, 2, 500]
    assert restored.string_category.cat.categories.tolist() == ['unused', 'office', 'school', 'other_unused']
    tampered = decoded.copy(); tampered['numeric_nonconsecutive'] = tampered.numeric_nonconsecutive.astype('float64')
    tampered.loc[0, 'numeric_nonconsecutive'] = 12345
    try: restore_categories(tampered, read(path.with_suffix('.schema.json')))
    except AssertionError: pass
    else: raise AssertionError('Unexpected decoded category was silently admitted')
    return {'status': 'PASS_SYNTHETIC_PARQUET_ROUNDTRIP', 'rows': len(original),
        'decoded_dtypes_before_restoration': {c: str(decoded[c].dtype) for c in decoded},
        'numeric_range_unused_levels_preserved': True, 'nonconsecutive_numeric_vocabulary_and_order_preserved': True,
        'original_failure_int64_decode_case_covered': True,
        'string_vocabulary_and_order_preserved': True, 'missing_values_and_category_codes_exact': True,
        'unknown_decoded_category_rejected': True, 'artifacts_sha256': {str(p.resolve()): sha(p) for p in folder.iterdir()}}


def log(value): print(time.strftime('%Y-%m-%d %H:%M:%S'), value, flush=True)


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, value):
        for stream in self.streams: stream.write(value); stream.flush()
        return len(value)
    def flush(self):
        for stream in self.streams: stream.flush()


def local_tag(tag):
    if not tag or Path(tag).name != tag or tag in ('.', '..'): raise ValueError('New local tag required')
    return tag


def verify_hashes(mapping):
    for path, digest in mapping.items(): assert sha(path) == digest, str(path)


def original_evidence():
    protocol, manifest, details = read(HERE / 'protocol.json'), read(OLD / 'manifest.json'), read(OLD / 'meter_results.json')
    assert manifest['status'] == 'completed' and manifest['families'] == FAMILIES
    assert manifest['source_hashes_unchanged'] and manifest['early_stopping_rounds'] == 60
    assert len(details) == 8 and len(manifest['completed_models']) == 8
    assert manifest['parameters']['metric'] == 'None' and manifest['parameters']['n_estimators'] == 800
    assert manifest['parameters']['n_jobs'] == 2 and manifest['parameters']['random_state'] == 20261009
    assert manifest['parameters']['deterministic'] and manifest['parameters']['force_col_wise']
    logfile = (OLD / 'run.log').read_text(encoding='utf-8')
    evidence = []
    for rec in details:
        family, meter, best = rec['family'], rec['meter'], rec['best_iteration']
        assert best == protocol['observed_original_best_iterations'][family][str(meter)]
        assert len(rec['features']) == protocol['features'][family]
        model_path = OLD / f'{family}_meter{meter}.txt'
        assert sha(model_path) == rec['model_sha256']
        observed_saved_trees = len(re.findall(r'^Tree=\d+$', model_path.read_text(encoding='utf-8'), re.MULTILINE))
        assert observed_saved_trees == best
        block = logfile.split(f'fit {family} meter{meter};', 1)[1].split('"family":', 1)[0]
        checkpoints = [int(n) for n in re.findall(r'^\[(\d+)\]', block, re.MULTILINE)]
        assert checkpoints and max(checkpoints) <= (800 if meter == 1 else best + 60)
        if meter == 1: assert best == 800 and 800 in checkpoints
        else: assert best + 60 < 800
        evidence.append({'family': family, 'meter': meter, 'observed_best_iteration': best,
            'observed_saved_trees': observed_saved_trees, 'observed_log_checkpoints': checkpoints,
            'observed_evaluated_rounds': 800 if meter == 1 else None,
            'inferred_evaluated_rounds': None if meter == 1 else best + 60,
            'inference_basis': None if meter == 1 else 'Frozen ES60 single custom metric callback; full original curve was not saved',
            'binding_cap': meter == 1, 'reuse_byte_for_byte': meter != 1})
    return protocol, manifest, evidence


def required_sources():
    _, old, _ = original_evidence()
    paths = [Path(__file__), HERE / 'protocol.json', *map(Path, old['source_sha256']),
        OLD / 'manifest.json', OLD / 'results.json', OLD / 'meter_results.json', OLD / 'run.log',
        OLD / 'train_row_ids.npy', OLD / 'dev_row_ids.npy', OLD / 'early_stop_row_ids.npy',
        OLD / 'dev_predictions.parquet', OLD / 'standard_clock_context.parquet',
        Path(lgb.callback.__file__), Path(lgb.engine.__file__), Path(lgb.sklearn.__file__)]
    for family in FAMILIES:
        for meter in range(4):
            paths.extend([OLD / f'{family}_meter{meter}.txt', OLD / f'{family}_meter{meter}_predictions.parquet'])
    return sorted(set(p.resolve() for p in paths), key=str)


def check_code():
    protocol, manifest, evidence = original_evidence()
    new = dict(manifest['parameters']); new['n_estimators'] = 9999
    assert {k: (manifest['parameters'][k], v) for k, v in new.items() if manifest['parameters'][k] != v} == {'n_estimators': (800, 9999)}
    assert protocol['refit_meters'] == [1] and protocol['reuse_meters'] == [0, 2, 3]
    # Synthetic reconstruction and prefix tests; no model fit or real row decoding.
    base = np.array([.1, 2., .3, .4, 5.], dtype='float32')
    meter = np.array([0, 1, 2, 3, 1]); replacement = np.array([1., 4.], dtype='float32')
    updated = base.copy(); updated[meter == 1] = replacement
    assert rawsha(updated[meter != 1]) == rawsha(base[meter != 1])
    np.testing.assert_array_equal(updated[meter == 1], replacement)
    np.testing.assert_allclose(rmsle(np.array([0., 2.]), np.array([-3., 1.])), np.sqrt(.5))
    verify_hashes(manifest['source_sha256'])
    assert sha(OLD / 'dev_predictions.parquet') == manifest['predictions_sha256']
    roundtrip = check_category_roundtrip()
    return {'status': 'PASS_CODE_AND_SYNTHETIC_ONLY', 'original_evidence': evidence,
        'parameters_old': manifest['parameters'], 'parameters_new': new,
        'checks': {'only_cap_changes': True, 'both_original_meter1_best_at_cap': True,
            'other_meters_inferred_stop_before_old_cap': True, 'synthetic_other_meter_bytes_unchanged': True,
            'clipped_metric_fixture': True, 'source_hashes_match_original': True,
            'explicit_numeric_and_string_categorical_parquet_roundtrip': True},
        'categorical_roundtrip': roundtrip,
        'real_rows_decoded': 0, 'candidate_predictions_decoded': False, 'model_fits': 0,
        'source_sha256': {str(p): sha(p) for p in required_sources()}}


def admission_check(path):
    if not path: raise PermissionError('Root preparation admission required')
    path = Path(path).resolve(); admission = read(path)
    assert admission['status'] == 'admitted_for_actual_reconstruction' and admission['allow_actual_reconstruction'] is True
    assert admission['source_and_synthetic_review_passed'] is True
    for p in required_sources(): assert admission['source_sha256'][str(p)] == sha(p), str(p)
    return path, admission


def fit_release_check(path, prepared):
    if not path: raise PermissionError('Root fit release required after actual preflight and Rank1 completion')
    path = Path(path).resolve(); release = read(path)
    assert release['status'] == 'admitted_for_model_fit' and release['allow_model_fit'] is True
    assert release['rank1_training_lane_released'] is True
    assert release['prepared_manifest_sha256'] == sha(prepared / 'manifest.json')
    assert release['actual_preflight_sha256'] == sha(prepared / 'actual_preflight.json')
    return path


def verify_versions():
    expected = read(RESEARCH / 'stage2/environment.json')
    result = {}
    for name, module in [('numpy', np), ('pandas', pd), ('lightgbm', lgb), ('pyarrow', pa)]:
        assert module.__version__ == expected['modules'][name]['version']
        result[name] = {'version': module.__version__, 'file': module.__file__}
    return {'python': sys.version, 'executable': sys.executable, 'modules': result}


def prepare(dest, admission_path):
    admission_path, admission = admission_check(admission_path)
    protocol, old, evidence = original_evidence()
    frozen = dict(admission['source_sha256']); frozen[str(admission_path)] = sha(admission_path)
    dump(dest / 'freeze_before_reconstruction.json', frozen)
    versions = verify_versions()
    ids, early_ids = np.load(OLD / 'train_row_ids.npy'), np.load(OLD / 'early_stop_row_ids.npy')
    np.testing.assert_array_equal(ids, np.load(STAGE3 / 'preparation/full_clean_train_row_ids.npy'))
    np.testing.assert_array_equal(early_ids, np.load(RESEARCH / 'experiments/meter_models_v1/early_stop_row_ids.npy'))
    train = pd.read_parquet(CACHE / 'train_month01_06.parquet')
    bad = train.building_id.eq(1099) | (train.building_id.le(104) & train.meter.eq(0) & train.timestamp.lt(pd.Timestamp('2016-05-20')))
    np.testing.assert_array_equal(train.loc[~bad].sort_values('original_row_id').original_row_id.to_numpy(), ids)
    train = train.loc[train.original_row_id.isin(ids)].sort_values('original_row_id').reset_index(drop=True)
    dev = pd.read_parquet(CACHE / 'dev_month07_08.parquet')
    dev_ids = dev.original_row_id.to_numpy()
    np.testing.assert_array_equal(dev_ids, np.load(OLD / 'dev_row_ids.npy'))
    assert len(train) == 9543337 and len(dev) == 3460272 and dev.original_row_id.is_unique
    assert train.timestamp.max() < pd.Timestamp('2016-07-01') <= dev.timestamp.min()
    assert dev.timestamp.max() < pd.Timestamp('2016-09-01') and not np.isin(ids, dev_ids).any()
    early = dev.original_row_id.isin(early_ids).to_numpy()
    np.testing.assert_array_equal(dev_ids[early], early_ids)
    tr, va = train.meter.eq(1).to_numpy(), dev.meter.eq(1).to_numpy()
    y = np.log1p(train.meter_reading.to_numpy(dtype='float32'))
    vy = np.log1p(dev.meter_reading.to_numpy(dtype='float32'))
    assert np.isfinite(y).all() and np.isfinite(vy).all()
    assert (int(tr.sum()), int(va.sum()), int((va & early).sum())) == (2028365, 720228, 62017)
    old_predictions = pd.read_parquet(OLD / 'dev_predictions.parquet')
    pd.testing.assert_frame_equal(old_predictions[META], dev[META], check_dtype=False)
    np.testing.assert_array_equal(old_predictions.target_log.to_numpy(), vy)
    shutil.copy2(OLD / 'dev_predictions.parquet', dest / 'original_dev_predictions.parquet')
    assert sha(dest / 'original_dev_predictions.parquet') == old['predictions_sha256']
    for name, arr in [('train_row_ids', ids), ('dev_row_ids', dev_ids), ('early_stop_row_ids', early_ids),
        ('train_meter1_row_ids', ids[tr]), ('dev_meter1_row_ids', dev_ids[va]), ('early_meter1_row_ids', dev_ids[va & early]),
        ('early_meter1_local_positions', np.flatnonzero(early[va])), ('train_meter1_target_log', y[tr]), ('dev_target_log', vy)]:
        np.save(dest / (name + '.npy'), arr)
    weather = pd.read_csv(RESEARCH.parent / 'weather_train.csv', parse_dates=['timestamp'])
    aligned = weather.copy()
    aligned.timestamp = aligned.timestamp + pd.to_timedelta(aligned.site_id.map(dict(enumerate(STANDARD_OFFSETS))), unit='h')
    context = make_weather_context(aligned)
    pd.testing.assert_frame_equal(context, pd.read_parquet(OLD / 'standard_clock_context.parquet'), check_exact=True)
    context.to_parquet(dest / 'standard_clock_context.parquet', index=False)
    checks = {}
    tt, vv = train.loc[tr], dev.loc[va]
    for family in FAMILIES:
        log(f'RECONSTRUCT {family} meter1 fixed train/dev matrices and original800 predictions')
        if family == FAMILIES[0]: tx, vx = enrich(features(tt), tt), enrich(features(vv), vv)
        else: tx, vx = attach(tt, context, aligned), attach(vv, context, aligned)
        detail = next(r for r in read(OLD / 'meter_results.json') if r['family'] == family and r['meter'] == 1)
        assert list(tx.columns) == list(vx.columns) == detail['features'] and len(tx.columns) == protocol['features'][family]
        for x in (tx, vx):
            numeric = x.select_dtypes(include=['number'])
            assert not np.isinf(numeric.to_numpy(dtype='float64')).any()
        matrices = {}
        for part, x in [('train', tx), ('dev', vx)]:
            path = dest / f'{family}_{part}_meter1_features.parquet'
            write_matrix(x, path)
            saved = read_matrix(path)
            pd.testing.assert_frame_equal(saved, x.reset_index(drop=True), check_exact=True)
            assert matrix_sha(saved) == matrix_sha(x)
            matrices[part] = {'rows': len(x), 'columns': list(x.columns), 'matrix_sha256': matrix_sha(x), 'file_sha256': sha(path),
                'categorical_schema_file_sha256': sha(path.with_suffix('.schema.json')),
                'categorical_columns': list(category_schema(x)['categoricals'])}
            del saved
        original_model = lgb.Booster(model_str=(OLD / f'{family}_meter1.txt').read_text(encoding='utf-8'))
        assert original_model.num_trees() == 800 and original_model.feature_name() == list(vx.columns)
        replay = original_model.predict(vx, num_threads=2).astype('float64')
        np.testing.assert_array_equal(np.maximum(replay, 0).astype('float32'), old_predictions[family].to_numpy()[va])
        np.save(dest / f'{family}_original_meter1_raw_prediction.npy', replay)
        checks[family] = {'matrices': matrices, 'original800_all_meter1_replay_exact_after_float32_clip': True,
            'original_model_sha256': sha(OLD / f'{family}_meter1.txt'), 'replayed_rows': len(vx),
            'original_raw_prediction_sha256': sha(dest / f'{family}_original_meter1_raw_prediction.npy'),
            'old_training_matrix_not_persisted': True}
        del tx, vx, original_model, replay; gc.collect()
    verify_hashes(frozen)
    receipt = {'status': 'PASS_ACTUAL_RECONSTRUCTION', 'family_training_rows': len(train), 'meter1_training_rows': int(tr.sum()),
        'development_rows': len(dev), 'meter1_development_rows': int(va.sum()), 'early_rows': len(early_ids),
        'meter1_early_rows': int((va & early).sum()), 'families': checks, 'original_evidence': evidence,
        'weather_context_matches_original_exactly': True, 'exact_native_targets_and_all_ids': True,
        'training_matrix_equivalence_scope': 'Same frozen helpers/cache/environment; original matrix unavailable. New fit first800 tree check remains mandatory.',
        'new_model_fits': 0, 'sealed_labels_read': False, 'rank1_candidate_predictions_read': False}
    dump(dest / 'actual_preflight.json', receipt)
    artifacts = {p.name: sha(p) for p in dest.iterdir() if p.is_file() and p.name not in ['run.log', 'manifest.json']}
    dump(dest / 'manifest.json', {'status': 'completed_actual_reconstruction', 'versions': versions, 'source_sha256': frozen,
        'artifacts_sha256': artifacts, 'actual_preflight_sha256': sha(dest / 'actual_preflight.json'), 'new_model_fits': 0})
    log('ACTUAL RECONSTRUCTION PASS; no new model fitted')


def fit(dest, prepared_tag, admission_path, release_path):
    admission_path, admission = admission_check(admission_path)
    prepared = HERE / local_tag(prepared_tag)
    release_path = fit_release_check(release_path, prepared)
    pm = read(prepared / 'manifest.json'); actual = read(prepared / 'actual_preflight.json')
    assert pm['status'] == 'completed_actual_reconstruction' and actual['status'] == 'PASS_ACTUAL_RECONSTRUCTION'
    verify_hashes(pm['source_sha256'])
    verify_hashes({prepared / k: v for k, v in pm['artifacts_sha256'].items()})
    protocol, old, evidence = original_evidence()
    params = dict(old['parameters']); params['n_estimators'] = 9999
    frozen = dict(pm['source_sha256'])
    for p in [prepared / 'manifest.json', release_path, *[prepared / k for k in pm['artifacts_sha256']]]: frozen[str(p.resolve())] = sha(p)
    dump(dest / 'freeze_before_fit.json', frozen); dump(dest / 'parameters_before_fit.json', params)
    versions = verify_versions()
    source = pd.read_parquet(prepared / 'original_dev_predictions.parquet')
    ids = np.load(prepared / 'dev_row_ids.npy'); meters = source.meter.to_numpy()
    np.testing.assert_array_equal(source.original_row_id.to_numpy(), ids)
    target = np.load(prepared / 'dev_target_log.npy')
    np.testing.assert_array_equal(source.target_log.to_numpy(), target)
    vi = np.flatnonzero(meters == 1); el = np.load(prepared / 'early_meter1_local_positions.npy')
    np.testing.assert_array_equal(ids[vi][el], np.load(prepared / 'early_meter1_row_ids.npy'))
    yy = np.load(prepared / 'train_meter1_target_log.npy')
    for name in ['train_row_ids.npy', 'dev_row_ids.npy', 'early_stop_row_ids.npy', 'train_meter1_row_ids.npy', 'dev_meter1_row_ids.npy', 'early_meter1_row_ids.npy']:
        shutil.copy2(prepared / name, dest / name)
    output = source[META + ['target_log']].copy()
    reused = dest / 'reused'; reused.mkdir()
    manifest = {'status': 'running', 'families': [f + '_cap9999' for f in FAMILIES], 'source_families': FAMILIES,
        'parameters': params, 'only_parameter_change': {'n_estimators': [800, 9999]}, 'early_stopping_rounds': 60,
        'source_sha256': frozen, 'versions': versions, 'family_training_rows': 9543337, 'meter1_training_rows': len(yy),
        'development_rows': len(source), 'completed_refits': [], 'original_evidence': evidence,
        'new_model_count': 2, 'reused_model_count': 6, 'thread_ceiling': 2, 'gpu_use': False,
        'sealed_labels_read': False, 'rank1_candidate_predictions_read': False,
        'scope': 'Fixed technical cap control, reused Jul-Aug development; no novelty/SOTA claim'}
    dump(dest / 'manifest.json', manifest)
    results, details = [], []
    for family in FAMILIES:
        name = family + '_cap9999'
        tx = read_matrix(prepared / f'{family}_train_meter1_features.parquet')
        vx = read_matrix(prepared / f'{family}_dev_meter1_features.parquet')
        assert matrix_sha(tx) == actual['families'][family]['matrices']['train']['matrix_sha256']
        assert matrix_sha(vx) == actual['families'][family]['matrices']['dev']['matrix_sha256']
        assert len(tx) == len(yy) and len(vx) == len(vi)
        verify_hashes(frozen)
        model = lgb.LGBMRegressor(**params)
        log(f'FIT {name} meter1 train={len(tx):,} early={len(el):,} features={len(tx.columns)} cap9999 ES60')
        started = time.perf_counter()
        model.fit(tx, yy, eval_set=[(vx.iloc[el], target[vi][el])],
            eval_metric=lambda yt, yp: ('rmsle_clipped', rmsle(yt, yp), False),
            callbacks=[lgb.early_stopping(60, first_metric_only=True, verbose=False), lgb.log_evaluation(100)])
        train_seconds = time.perf_counter() - started
        model_path = dest / f'{name}_meter1.txt'
        model_path.write_text(model.booster_.model_to_string(), encoding='utf-8')
        dump(dest / f'{name}_meter1_training_curve.json', model.evals_result_)
        dump(dest / f'{name}_meter1_resolved_parameters.json', model.booster_.params)
        restored = lgb.Booster(model_str=model_path.read_text(encoding='utf-8'))
        assert model.best_iteration_ >= 800 and restored.num_trees() == model.best_iteration_
        old_model = lgb.Booster(model_str=(OLD / f'{family}_meter1.txt').read_text(encoding='utf-8'))
        old_trees = old_model.dump_model()['tree_info']
        prefix_trees = restored.dump_model(num_iteration=800)['tree_info']
        assert old_trees == prefix_trees, 'First800 actual tree structures differ; preserve run and require review'
        prefix = restored.predict(vx, num_iteration=800, num_threads=2)
        old_raw = np.load(prepared / f'{family}_original_meter1_raw_prediction.npy')
        np.testing.assert_allclose(prefix, old_raw, rtol=0, atol=1e-10)
        np.testing.assert_allclose(model.predict(vx.iloc[:128], num_threads=2), restored.predict(vx.iloc[:128], num_threads=2), rtol=0, atol=1e-12)
        started = time.perf_counter()
        raw = restored.predict(vx, num_threads=2).astype('float64')
        new_meter = np.maximum(raw, 0).astype('float32')
        prediction_seconds = time.perf_counter() - started
        assert np.isfinite(raw).all() and np.isfinite(new_meter).all()
        guess = source[family].to_numpy().copy(); guess[vi] = new_meter
        assert rawsha(guess[meters != 1]) == rawsha(source[family].to_numpy()[meters != 1])
        np.testing.assert_array_equal(guess[vi], new_meter)
        output[name] = guess
        part = source.iloc[vi][META + ['target_log']].copy()
        part['raw_prediction'] = raw; part[name] = new_meter
        part.to_parquet(dest / f'{name}_meter1_predictions.parquet', index=False)
        reuse_records = []
        for meter in (0, 2, 3):
            for filename in [f'{family}_meter{meter}.txt', f'{family}_meter{meter}_predictions.parquet']:
                shutil.copy2(OLD / filename, reused / filename)
                assert sha(reused / filename) == sha(OLD / filename)
            reuse_records.append({'meter': meter, 'model_sha256': sha(reused / f'{family}_meter{meter}.txt'),
                'prediction_file_sha256': sha(reused / f'{family}_meter{meter}_predictions.parquet'),
                'pooled_prediction_value_bytes_sha256': rawsha(guess[meters == meter])})
        curve = model.evals_result_['valid_0']['rmsle_clipped']
        assert abs(curve[model.best_iteration_ - 1] - rmsle(target[vi][el], raw[el])) < 2e-10
        detail = {'family': name, 'meter': 1, 'train_rows': len(tx), 'early_rows': len(el), 'features': list(tx.columns),
            'best_iteration': model.best_iteration_, 'evaluated_rounds': len(curve), 'hit_9999_round_cap': len(curve) == 9999,
            'train_seconds': train_seconds, 'prediction_seconds': prediction_seconds, 'model_sha256': sha(model_path),
            'first800_tree_structures_exact': True, 'first800_raw_prediction_max_abs_difference': float(np.max(np.abs(prefix - old_raw))),
            'serialization_roundtrip_passed': True, 'reused_other_meters': reuse_records,
            **metrics(source.iloc[vi], target[vi], new_meter)}
        details.append(detail); dump(dest / 'meter_results.json', details)
        best = {str(e['meter']): e['observed_best_iteration'] for e in evidence if e['family'] == family}
        best['1'] = model.best_iteration_
        result = {'model': name, 'source_family': family, **metrics(source, target, guess), 'best_iterations_by_meter': best,
            'trained_meter1_only': True, 'other_three_meters_prediction_bytes_identical': True,
            'train_seconds_new_meter1': train_seconds, 'prediction_seconds_new_meter1': prediction_seconds}
        results.append(result); dump(dest / 'results.json', results)
        output.to_parquet(dest / 'dev_predictions.parquet', index=False)
        manifest['completed_refits'].append(name); dump(dest / 'manifest.json', manifest)
        log('FAMILY COMPLETE ' + json.dumps(result))
        del tx, vx, model, restored, old_model, old_trees, prefix_trees, prefix, old_raw, raw; gc.collect()
    saved = pd.read_parquet(dest / 'dev_predictions.parquet')
    pd.testing.assert_frame_equal(saved[META], source[META], check_dtype=False)
    np.testing.assert_array_equal(saved.target_log.to_numpy(), target)
    for result in results:
        name, family = result['model'], result['source_family']
        prediction = saved[name].to_numpy()
        assert np.isfinite(prediction).all() and (prediction >= 0).all()
        assert rawsha(prediction[meters != 1]) == rawsha(source[family].to_numpy()[meters != 1])
        part = pd.read_parquet(dest / f'{name}_meter1_predictions.parquet')
        np.testing.assert_array_equal(part.original_row_id.to_numpy(), ids[vi])
        np.testing.assert_array_equal(part.target_log.to_numpy(), target[vi])
        np.testing.assert_array_equal(part[name].to_numpy(), np.maximum(part.raw_prediction.to_numpy(), 0).astype('float32'))
        np.testing.assert_array_equal(part[name].to_numpy(), prediction[vi])
        recomputed = float(np.sqrt(np.mean((target.astype('float64') - prediction.astype('float64')) ** 2)))
        assert abs(recomputed - result['rmsle']) < 1e-12
        for meter in range(4):
            mask = meters == meter
            independent = float(np.sqrt(np.mean((target[mask].astype('float64') - prediction[mask].astype('float64')) ** 2)))
            assert abs(independent - result['by_meter'][str(meter)]) < 1e-12
    verify_hashes(frozen)
    manifest.update(status='completed', source_hashes_unchanged=True, saved_prediction_reconstruction_passed=True,
        predictions_sha256=sha(dest / 'dev_predictions.parquet'), completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    dump(dest / 'manifest.json', manifest)
    log('BOTH FIXED CAP CONTROLS COMPLETE')


def main():
    parser = argparse.ArgumentParser(); modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check-code', action='store_true'); modes.add_argument('--prepare', action='store_true'); modes.add_argument('--fit', action='store_true')
    parser.add_argument('--receipt'); parser.add_argument('--tag'); parser.add_argument('--prepared-tag')
    parser.add_argument('--admission'); parser.add_argument('--fit-release'); args = parser.parse_args()
    if args.check_code:
        result = check_code()
        if args.receipt:
            path = HERE / local_tag(args.receipt)
            if path.exists(): raise FileExistsError(path)
            dump(path, result)
        print(json.dumps({'status': result['status'], 'evidence': result['original_evidence'], 'new_model_fits': 0})); return
    admission_check(args.admission)
    if args.fit: fit_release_check(args.fit_release, HERE / local_tag(args.prepared_tag))
    dest = HERE / local_tag(args.tag)
    if dest.exists(): raise FileExistsError(f'Preserving existing output {dest}')
    dest.mkdir()
    with (dest / 'run.log').open('w', encoding='utf-8') as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
            try:
                if args.prepare: prepare(dest, args.admission)
                else: fit(dest, args.prepared_tag, args.admission, args.fit_release)
            except Exception as error:
                traceback.print_exc(); dump(dest / 'failure.json', {'error': repr(error), 'time': time.strftime('%Y-%m-%d %H:%M:%S')}); raise


if __name__ == '__main__': main()
