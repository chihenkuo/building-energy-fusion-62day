"""Fixed official-derived static-GTE branch; no preparation or fits without release."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[k] = '2'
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
EXP = RESEARCH / 'experiments'
CACHE = RESEARCH / 'data_cache'
FULL_IDS = RESEARCH / 'stage3' / 'preparation' / 'full_clean_train_row_ids.npy'
EARLY_IDS = EXP / 'meter_models_v1' / 'early_stop_row_ids.npy'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
sys.path.insert(0, str(EXP))
from run_screen import metrics
from rank1_features import (FEATURES, CATS, GROUPS, unit_factor, transform_target,
    inverse_native_log, fit_static_gte, transform_static_gte, build_weather_features, make_features)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.writing')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def idsha(ids): return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def matrix_sha(frame):
    h = hashlib.sha256(json.dumps(list(frame.columns)).encode())
    for start in range(0, len(frame), 100000):
        h.update(pd.util.hash_pandas_object(frame.iloc[start:start + 100000], index=False).to_numpy(dtype='<u8').tobytes())
    return h.hexdigest()


def log(text): print(time.strftime('%Y-%m-%d %H:%M:%S'), text, flush=True)


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, text):
        for stream in self.streams: stream.write(text); stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()


def new_directory(tag):
    if not tag or Path(tag).name != tag: raise ValueError('Local new tag required')
    path = HERE / tag
    if path.exists(): raise FileExistsError(f'Preserving existing output {path}; use a new tag for retry')
    path.mkdir()
    return path


def check_code_contract():
    protocol = read(HERE / 'protocol.json')
    assert FEATURES == protocol['features'] and len(FEATURES) == 28 and len(CATS) == 9 and len(GROUPS) == 9
    assert len(set(FEATURES)) == len(FEATURES) and set(CATS).issubset(FEATURES)
    assert protocol['parameters']['metric'] == 'None' and protocol['parameters']['n_jobs'] == 2
    assert protocol['parameters']['n_estimators'] == 9999 and protocol['parameters']['num_leaves'] == 500
    result = read(HERE / 'synthetic_checks.json')
    assert result['status'] == 'PASS_SYNTHETIC_ONLY'
    assert result['real_data_reads'] is False and result['real_features_generated'] is False and result['model_fits'] == 0
    assert all(v is True for v in result['checks'].values())
    for name, digest in result['source_sha256'].items(): assert sha(HERE / name) == digest, name
    return protocol


def versions():
    modules = {'numpy': np, 'pandas': pd, 'pyarrow': pa, 'lightgbm': lgb}
    env = read(RESEARCH / 'stage2' / 'environment.json')
    result = {'python': sys.version, 'executable': sys.executable, 'modules': {}}
    for name, module in modules.items():
        assert module.__version__ == env['modules'][name]['version']
        assert importlib.metadata.version(name) == module.__version__
        result['modules'][name] = {'version': module.__version__, 'file': module.__file__}
    return result


def required_sources():
    source = RESEARCH / 'stage2' / 'review' / 'source_snapshots'
    return [Path(__file__), HERE / 'rank1_features.py', HERE / 'protocol.json', HERE / 'synthetic_checks.py',
        HERE / 'synthetic_checks.json', RESEARCH / 'stage3' / 'published_comparator_design_addendum.md',
        source / 'solutions__rank-1__scripts__02_preprocess_data.py',
        source / 'solutions__rank-1__scripts__03_train_lgb_meter.py', source / 'solutions__rank-1__ashrae__encoders.py',
        FULL_IDS, EARLY_IDS, RESEARCH / 'stage3' / 'preparation' / 'manifest.json', EXP / 'run_screen.py',
        RESEARCH / 'stage2' / 'environment.json', RESEARCH / 'stage2' / 'requirements.lock.txt',
        RESEARCH.parent / 'building_metadata.csv', RESEARCH.parent / 'weather_train.csv',
        CACHE / 'train_month01_06.parquet', CACHE / 'dev_month07_08.parquet']


def verify_hashes(mapping):
    for path, digest in mapping.items(): assert sha(path) == digest, path


def admission_check(path):
    if not path: raise PermissionError('Root admission required before real GTE preparation')
    check_code_contract()
    path = Path(path).resolve()
    admission = read(path)
    assert admission['status'] == 'admitted_for_real_preparation'
    assert admission['allow_real_preparation'] is True
    assert admission['source_and_synthetic_review_passed'] is True
    for p in required_sources(): assert admission['source_sha256'][str(p.resolve())] == sha(p), p
    return path, admission


def fit_release_check(path, prepared):
    if not path: raise PermissionError('Separate root fit release required after actual feature preflight')
    path = Path(path).resolve()
    release = read(path)
    assert release['status'] == 'admitted_for_model_fit' and release['allow_model_fit'] is True
    assert release['model'] == read(HERE / 'protocol.json')['model']
    assert release['prepared_manifest_sha256'] == sha(prepared / 'manifest.json')
    assert release['actual_feature_preflight_sha256'] == sha(prepared / 'actual_feature_preflight.json')
    return path


def select_order(frame, ids):
    assert frame.original_row_id.is_unique
    positions = pd.Index(frame.original_row_id).get_indexer(ids)
    assert (positions >= 0).all()
    result = frame.iloc[positions].copy().reset_index(drop=True)
    assert np.array_equal(result.original_row_id.to_numpy(), ids)
    return result


def load_state(folder):
    state = read(folder / 'gte_state.json')
    state['group_stats'] = {name: pd.read_parquet(folder / (name + '.parquet')) for name, _, _ in GROUPS}
    return state


def prepare(dest, admission_path):
    admission_path, admission = admission_check(admission_path)
    started = time.perf_counter()
    runtime = versions()
    protocol = check_code_contract()
    frozen = dict(admission['source_sha256'])
    frozen[str(admission_path)] = sha(admission_path)
    dump(dest / 'freeze_before_features.json', frozen)
    ids = np.load(FULL_IDS)
    early_ids = np.load(EARLY_IDS)
    assert len(ids) == 9543337 and np.all(np.diff(ids) > 0) and len(early_ids) == 300000
    raw_meta = pd.read_parquet(CACHE / 'train_month01_06.parquet', columns=META)
    bad = raw_meta.building_id.eq(1099) | (raw_meta.building_id.le(104) & raw_meta.meter.eq(0) & raw_meta.timestamp.lt(pd.Timestamp('2016-05-20')))
    assert np.array_equal(raw_meta.loc[~bad].sort_values('original_row_id').original_row_id.to_numpy(), ids)
    del raw_meta, bad
    gc.collect()
    log('Load fullclean Jan-Jun labels; dev covariates only for frozen GTE preparation')
    train = select_order(pd.read_parquet(CACHE / 'train_month01_06.parquet'), ids)
    dev_cols = [c for c in pq.read_schema(CACHE / 'dev_month07_08.parquet').names if c != 'meter_reading']
    dev = pd.read_parquet(CACHE / 'dev_month07_08.parquet', columns=dev_cols)
    assert 'meter_reading' not in dev and len(dev) == 3460272 and dev.original_row_id.is_unique
    dev_ids = dev.original_row_id.to_numpy(dtype='int64')
    assert np.all(np.diff(dev_ids) > 0) and not np.isin(ids, dev_ids).any()
    assert train.timestamp.min() >= pd.Timestamp('2016-01-01') and train.timestamp.max() < pd.Timestamp('2016-07-01')
    assert dev.timestamp.min() >= pd.Timestamp('2016-07-01') and dev.timestamp.max() < pd.Timestamp('2016-09-01')
    early = pd.Index(dev_ids).get_indexer(early_ids)
    assert (early >= 0).all() and np.array_equal(dev_ids[early], early_ids)
    np.save(dest / 'train_row_ids.npy', ids)
    np.save(dest / 'development_row_ids.npy', dev_ids)
    np.save(dest / 'early_stop_row_ids.npy', early_ids)
    tc, dc = unit_factor(train), unit_factor(dev)
    z = transform_target(train.meter_reading.to_numpy(), tc)
    assert z.dtype == np.dtype('float32') and np.isfinite(z).all()
    native64 = np.log1p(train.meter_reading.to_numpy(dtype='float64'))
    roundtrip_error = float(np.max(np.abs(inverse_native_log(z, tc) - native64)))
    assert roundtrip_error < 3e-6
    np.save(dest / 'train_transformed_target.npy', z)
    np.save(dest / 'train_unit_factor.npy', tc)
    np.save(dest / 'dev_unit_factor.npy', dc)
    primary = sorted(pd.read_csv(RESEARCH.parent / 'building_metadata.csv').primary_use.dropna().unique().tolist())
    log('Fit nine frozen in-sample GTE tables on the same float32 regression target')
    state = fit_static_gte(train, z)
    assert state['fit_rows'] == len(train) and len(state['group_stats']) == 9
    for name, table in state['group_stats'].items(): table.to_parquet(dest / (name + '.parquet'), index=False)
    dump(dest / 'gte_state.json', {k: v for k, v in state.items() if k != 'group_stats'})
    restored = load_state(dest)
    probe = train.iloc[np.linspace(0, len(train) - 1, 256, dtype='int64')]
    pd.testing.assert_frame_equal(transform_static_gte(probe, state), transform_static_gte(probe, restored), check_exact=True)
    raw_weather = pd.read_csv(RESEARCH.parent / 'weather_train.csv', parse_dates=['timestamp'])
    weather = build_weather_features(raw_weather)
    weather.to_parquet(dest / 'weather_features.parquet', index=False)
    del raw_weather, state, probe
    gc.collect()
    schema = {'features': FEATURES, 'categorical_feature': CATS, 'primary_use_values': primary,
              'categorical_dtype': 'int32; explicit LightGBM categorical_feature=CATS is mandatory',
              'GTE_training': 'in-sample on the same fullclean Jan-Jun labels; no inner OOF claim',
              'source_commit': protocol['source_commit']}
    dump(dest / 'feature_schema.json', schema)
    alignment = {}
    for meter in range(4):
        ti, vi = np.flatnonzero(train.meter.to_numpy() == meter), np.flatnonzero(dev.meter.to_numpy() == meter)
        eg = early[dev.meter.to_numpy()[early] == meter]
        el = np.searchsorted(vi, eg)
        assert np.array_equal(vi[el], eg)
        entry = {'train_rows': len(ti), 'dev_rows': len(vi), 'early_rows': len(el), 'matrices': {}}
        for part, frame, positions, factors in [('train', train, ti, tc), ('dev', dev, vi, dc)]:
            selected = frame.iloc[positions]
            x = make_features(selected, weather, restored, primary)
            assert list(x.columns) == FEATURES and x.index.equals(selected.index)
            assert all(x[c].dtype == np.dtype('int32') for c in CATS)
            assert not np.isinf(x.to_numpy(dtype='float64')).any()
            matrix_file = dest / f'{part}_meter{meter}_features.parquet'
            x.to_parquet(matrix_file, index=False)
            saved = pd.read_parquet(matrix_file)
            assert list(saved.columns) == FEATURES and matrix_sha(saved) == matrix_sha(x)
            rows = selected[META].copy()
            rows['unit_factor'] = factors[positions]
            if part == 'train':
                rows['transformed_target'] = z[positions]
                rows['native_target_log'] = np.log1p(selected.meter_reading.to_numpy(dtype='float32'))
                assert np.array_equal(rows.transformed_target.to_numpy(), transform_target(selected.meter_reading.to_numpy(), factors[positions]))
            rows_file = dest / f'{part}_meter{meter}_rows.parquet'
            rows.to_parquet(rows_file, index=False)
            entry['matrices'][part] = {'rows': len(rows), 'row_ids_raw_sha256': idsha(rows.original_row_id.to_numpy()),
                'matrix_sha256': matrix_sha(saved), 'matrix_file_sha256': sha(matrix_file),
                'rows_file_sha256': sha(rows_file), 'feature_names': FEATURES,
                'dtypes': {c: str(saved[c].dtype) for c in FEATURES}}
            del x, saved, selected, rows
            gc.collect()
        np.save(dest / f'early_meter{meter}_row_ids.npy', dev_ids[eg])
        np.save(dest / f'early_meter{meter}_local_positions.npy', el)
        entry['early_ids_raw_sha256'] = idsha(dev_ids[eg])
        alignment[str(meter)] = entry
    verify_hashes(frozen)
    receipt = {'status': 'PASS_ACTUAL_FEATURE_PREFLIGHT', 'train_rows': len(train), 'dev_rows': len(dev),
        'early_rows': len(early), 'per_meter': alignment, 'feature_count': 28, 'categorical_count': 9,
        'same_float32_z_for_gte_and_models': True, 'gte_serialization_roundtrip': True,
        'unit_roundtrip_max_abs_native_log_error': roundtrip_error,
        'all_row_matrix_serialization_and_id_alignment': True, 'dev_energy_target_columns_decoded': [],
        'sealed_labels_read': False, 'models_fitted': 0}
    dump(dest / 'actual_feature_preflight.json', receipt)
    artifacts = {p.name: sha(p) for p in dest.iterdir() if p.is_file() and p.name not in ['run.log', 'manifest.json']}
    dump(dest / 'manifest.json', {'status': 'completed_actual_feature_preparation', 'versions': runtime,
        'source_sha256': frozen, 'artifacts_sha256': artifacts, 'source_commit': protocol['source_commit'],
        'train_rows': len(train), 'dev_rows': len(dev), 'early_rows': len(early),
        'actual_preflight_sha256': sha(dest / 'actual_feature_preflight.json'),
        'dev_energy_targets_read': False, 'sealed_labels_read': False, 'base_models_fitted': 0,
        'elapsed_seconds': time.perf_counter() - started})
    log('ACTUAL FEATURE PREPARATION PASS; no booster fitted')


def native_metric(native_target, factors, transformed_target):
    native_target, factors = np.asarray(native_target, dtype='float64'), np.asarray(factors, dtype='float64')
    transformed_target = np.asarray(transformed_target, dtype='float32')
    def evaluate(y_true, raw_z):
        assert np.array_equal(y_true, transformed_target)
        guess = inverse_native_log(raw_z, factors)
        return 'native_rmsle_clipped', float(np.sqrt(np.mean((native_target - guess) ** 2))), False
    return evaluate


def fit(dest, prepared_tag, admission_path, release_path):
    admission_path, admission = admission_check(admission_path)
    if Path(prepared_tag).name != prepared_tag: raise ValueError('Prepared tag must be local')
    prepared = HERE / prepared_tag
    release_path = fit_release_check(release_path, prepared)
    protocol = check_code_contract()
    pm = read(prepared / 'manifest.json')
    assert pm['status'] == 'completed_actual_feature_preparation' and pm['dev_energy_targets_read'] is False
    verify_hashes(pm['source_sha256'])
    for name, digest in pm['artifacts_sha256'].items(): assert sha(prepared / name) == digest, name
    actual = read(prepared / 'actual_feature_preflight.json')
    assert actual['status'] == 'PASS_ACTUAL_FEATURE_PREFLIGHT'
    runtime = versions()
    started = time.perf_counter()
    frozen = dict(pm['source_sha256'])
    for p in [prepared / 'manifest.json', release_path, *[prepared / name for name in pm['artifacts_sha256']]]:
        frozen[str(p)] = sha(p)
    dump(dest / 'freeze_before_fit.json', frozen)
    dump(dest / 'protocol_before_fit.json', protocol)
    ids, dev_ids = np.load(prepared / 'train_row_ids.npy'), np.load(prepared / 'development_row_ids.npy')
    early_ids = np.load(prepared / 'early_stop_row_ids.npy')
    assert np.array_equal(ids, np.load(FULL_IDS)) and np.array_equal(early_ids, np.load(EARLY_IDS))
    for name, value in [('train_row_ids.npy', ids), ('development_row_ids.npy', dev_ids), ('early_stop_row_ids.npy', early_ids)]: np.save(dest / name, value)
    native = pd.read_parquet(CACHE / 'dev_month07_08.parquet', columns=META + ['meter_reading'])
    assert np.array_equal(native.original_row_id.to_numpy(), dev_ids) and len(native) == 3460272
    vy = np.log1p(native.meter_reading.to_numpy(dtype='float32'))
    factors = unit_factor(native)
    assert np.array_equal(factors, np.load(prepared / 'dev_unit_factor.npy'))
    model_name = protocol['model']
    manifest = {'status': 'running', 'model': model_name, 'versions': runtime, 'parameters': protocol['parameters'],
        'source_sha256': frozen, 'categorical_feature': CATS, 'feature_names': FEATURES,
        'train_rows': len(ids), 'development_rows': len(dev_ids), 'early_rows': len(early_ids),
        'completed_meters': [], 'sealed_labels_accessed': False, 'thread_ceiling': 2, 'gpu_use': False,
        'scope': 'One static source-derived branch with common native-unit development evaluation; not the complete winning ensemble'}
    dump(dest / 'manifest.json', manifest)
    guesses = np.full(len(native), np.nan, dtype='float32')
    raw_guesses = np.full(len(native), np.nan, dtype='float64')
    records = []
    for meter in range(4):
        train_rows = pd.read_parquet(prepared / f'train_meter{meter}_rows.parquet')
        dev_rows = pd.read_parquet(prepared / f'dev_meter{meter}_rows.parquet')
        tx = pd.read_parquet(prepared / f'train_meter{meter}_features.parquet')
        vx = pd.read_parquet(prepared / f'dev_meter{meter}_features.parquet')
        vi = np.flatnonzero(native.meter.to_numpy() == meter)
        assert np.array_equal(dev_rows.original_row_id.to_numpy(), dev_ids[vi])
        for part, x, rows in [('train', tx, train_rows), ('dev', vx, dev_rows)]:
            expected = actual['per_meter'][str(meter)]['matrices'][part]
            assert idsha(rows.original_row_id.to_numpy()) == expected['row_ids_raw_sha256']
            assert matrix_sha(x) == expected['matrix_sha256'] and list(x.columns) == FEATURES
            assert all(x[c].dtype == np.dtype('int32') for c in CATS)
        local_early = np.load(prepared / f'early_meter{meter}_local_positions.npy')
        assert np.array_equal(dev_rows.original_row_id.to_numpy()[local_early], np.load(prepared / f'early_meter{meter}_row_ids.npy'))
        assert np.isin(dev_rows.original_row_id.to_numpy()[local_early], early_ids).all()
        early_global = vi[local_early]
        yy = train_rows.transformed_target.to_numpy(dtype='float32')
        eval_z = transform_target(native.meter_reading.to_numpy()[early_global], factors[early_global])
        evaluator = native_metric(vy[early_global], factors[early_global], eval_z)
        verify_hashes(frozen)
        log(f'FIT rank1 meter={meter} train={len(tx):,} early={len(local_early):,} features=28 cats=9 cap=9999')
        model = lgb.LGBMRegressor(**protocol['parameters'])
        start = time.perf_counter()
        model.fit(tx, yy, categorical_feature=CATS, eval_set=[(vx.iloc[local_early], eval_z)],
            eval_metric=evaluator, callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False), lgb.log_evaluation(100)])
        fit_seconds = time.perf_counter() - start
        mp = dest / f'meter{meter}.txt'
        mp.write_text(model.booster_.model_to_string(), encoding='utf-8')
        restored = lgb.Booster(model_str=mp.read_text(encoding='utf-8'))
        probe = vx.iloc[:128]
        np.testing.assert_allclose(model.predict(probe, num_threads=2), restored.predict(probe, num_threads=2), rtol=0, atol=1e-12)
        start = time.perf_counter()
        raw_z = restored.predict(vx, num_threads=2).astype('float64')
        native_log = inverse_native_log(raw_z, factors[vi]).astype('float32')
        prediction_seconds = time.perf_counter() - start
        assert np.isfinite(raw_z).all() and np.isfinite(native_log).all() and (native_log >= 0).all()
        guesses[vi], raw_guesses[vi] = native_log, raw_z
        frame = native.iloc[vi][META].copy()
        frame['target_log'], frame['unit_factor'], frame['raw_transformed_prediction'] = vy[vi], factors[vi], raw_z
        frame[model_name] = native_log
        frame.to_parquet(dest / f'dev_meter{meter}_predictions.parquet', index=False)
        curve = model.evals_result_
        rounds = len(next(iter(next(iter(curve.values())).values())))
        rec = {'model': model_name, 'meter': meter, 'train_rows': len(tx), 'early_rows': len(local_early),
            **metrics(native.iloc[vi], vy[vi], native_log), 'train_seconds': fit_seconds,
            'prediction_seconds': prediction_seconds, 'best_iteration': model.best_iteration_,
            'evaluated_rounds': rounds, 'hit_9999_round_cap': rounds == 9999,
            'serialized_prediction_roundtrip_passed': True, 'model_sha256': sha(mp),
            'prediction_sha256': sha(dest / f'dev_meter{meter}_predictions.parquet')}
        records.append(rec)
        dump(dest / 'meter_results.json', records)
        dump(dest / f'meter{meter}_training_curve.json', curve)
        dump(dest / f'meter{meter}_resolved_parameters.json', model.booster_.params)
        manifest['completed_meters'].append(meter)
        dump(dest / 'manifest.json', manifest)
        log(json.dumps(rec))
        del train_rows, dev_rows, tx, vx, yy, model, restored, frame
        gc.collect()
    assert np.isfinite(guesses).all() and np.isfinite(raw_guesses).all()
    final = native[META].copy()
    final['target_log'], final['unit_factor'], final['raw_transformed_prediction'] = vy, factors, raw_guesses
    final[model_name] = guesses
    assert np.array_equal(guesses, inverse_native_log(raw_guesses, factors).astype('float32'))
    final.to_parquet(dest / 'dev_predictions.parquet', index=False)
    saved = pd.read_parquet(dest / 'dev_predictions.parquet')
    assert np.array_equal(saved.original_row_id.to_numpy(), dev_ids) and np.array_equal(saved.target_log.to_numpy(), vy)
    assert np.array_equal(saved[model_name].to_numpy(), inverse_native_log(saved.raw_transformed_prediction.to_numpy(), saved.unit_factor.to_numpy()).astype('float32'))
    overall = metrics(native, vy, guesses)
    recomputed = float(np.sqrt(np.mean((saved.target_log.to_numpy(dtype='float64') - saved[model_name].to_numpy(dtype='float64')) ** 2)))
    assert abs(overall['rmsle'] - recomputed) < 1e-12
    for rec in records: assert overall['by_meter'][str(rec['meter'])] == rec['rmsle']
    result = {'model': model_name, **overall, 'train_seconds': sum(r['train_seconds'] for r in records),
        'prediction_seconds': sum(r['prediction_seconds'] for r in records),
        'best_iterations_by_meter': {str(r['meter']): r['best_iteration'] for r in records},
        'all_model_roundtrips_passed': True, 'native_unit_inverse_formula_passed': True,
        'predictions_sha256': sha(dest / 'dev_predictions.parquet'),
        'evaluation_scope': 'All raw Jul-Aug reused development; native units; source-derived branch only'}
    verify_hashes(frozen)
    dump(dest / 'results.json', [result])
    manifest.update(status='completed', elapsed_seconds=time.perf_counter() - started,
        source_hashes_unchanged=True, predictions_sha256=result['predictions_sha256'])
    dump(dest / 'manifest.json', manifest)
    log('COMPLETE ' + json.dumps(result))


def main():
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check-code', action='store_true')
    modes.add_argument('--prepare', action='store_true')
    modes.add_argument('--fit', action='store_true')
    ap.add_argument('--tag')
    ap.add_argument('--admission')
    ap.add_argument('--prepared-tag')
    ap.add_argument('--fit-release')
    args = ap.parse_args()
    if args.check_code:
        check_code_contract()
        print(json.dumps({'status': 'PASS_CODE_CONTRACT_ONLY', 'real_data_read': False, 'features': len(FEATURES), 'categoricals': len(CATS), 'GTE_tables': len(GROUPS), 'models_fitted': 0}))
        return
    admission_check(args.admission)
    if args.fit:
        if not args.prepared_tag or Path(args.prepared_tag).name != args.prepared_tag: ap.error('--prepared-tag must be local')
        fit_release_check(args.fit_release, HERE / args.prepared_tag)
    dest = new_directory(args.tag)
    with (dest / 'run.log').open('w', encoding='utf-8') as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
            try:
                if args.prepare: prepare(dest, args.admission)
                else: fit(dest, args.prepared_tag, args.admission, args.fit_release)
            except Exception as err:
                traceback.print_exc()
                dump(dest / 'failure.json', {'error': repr(err), 'when_utc': pd.Timestamp.now(tz='UTC').isoformat()})
                raise


if __name__ == '__main__': main()
