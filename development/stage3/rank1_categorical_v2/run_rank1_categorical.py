"""Category-fidelity version of the fixed static Rank1 branch; explicit admissions."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse, contextlib, gc, json, shutil, time, traceback
import numpy as np
import pandas as pd
import lightgbm as lgb
HERE = Path(__file__).resolve().parent
STAGE3 = HERE.parent
RESEARCH = STAGE3.parent
V1 = STAGE3 / 'rank1_comparator'
SOURCE_PREPARED = V1 / 'prepared_v1'
sys.path.insert(0, str(V1))
import run_rank1 as base
sys.path.insert(0, str(STAGE3 / 'extended_cap_control'))
import run_extended_cap_v2 as storage
from categorical_features import CATS, decode_categories, fit_global_vocabulary, apply_global_vocabulary
read, dump, sha, log, verify_hashes = base.read, base.dump, base.sha, base.log, base.verify_hashes
META, FEATURES = base.META, base.FEATURES
NUMERIC = [c for c in FEATURES if c not in CATS]


def local_tag(value):
    if not value or Path(value).name != value or value in ('.', '..'): raise ValueError('New local tag required')
    return value


def required_sources():
    old = read(SOURCE_PREPARED / 'manifest.json')
    paths = [Path(__file__), HERE / 'categorical_features.py', HERE / 'protocol.json', HERE / 'synthetic_checks.py',
        HERE / 'synthetic_checks.json', Path(base.__file__), Path(storage.__file__),
        STAGE3 / 'category_storage_diagnostic_v1/report.md', STAGE3 / 'run_full_data.py',
        RESEARCH / 'stage2/weather_context/run_weather_context.py', SOURCE_PREPARED / 'manifest.json',
        *map(Path, old['source_sha256']), *[SOURCE_PREPARED / name for name in old['artifacts_sha256']]]
    return sorted(set(p.resolve() for p in paths), key=str)


def check_contract():
    base.check_code_contract()
    protocol = read(HERE / 'protocol.json')
    assert protocol['reference_preparation'] == 'stage3/rank1_comparator/prepared_v1'
    assert len(FEATURES) == 28 and len(CATS) == 9 and len(NUMERIC) == 19 and CATS == base.CATS
    receipt = read(HERE / 'synthetic_checks.json')
    assert receipt['status'] == 'PASS_SYNTHETIC_ONLY' and all(receipt['checks'].values())
    assert receipt['real_data_reads'] is False and receipt['model_fits'] == 0
    verify_hashes(receipt['source_sha256'])
    return protocol


def admission_check(path):
    if not path: raise PermissionError('Root category-reconstruction admission required')
    check_contract()
    path = Path(path).resolve(); admission = read(path)
    assert admission['status'] == 'admitted_for_category_reconstruction'
    assert admission['allow_real_reconstruction'] is True and admission['source_and_synthetic_review_passed'] is True
    for p in required_sources(): assert admission['source_sha256'][str(p)] == sha(p), str(p)
    return path, admission


def fit_release_check(path, prepared):
    if not path: raise PermissionError('Separate root fit release after category reconstruction review required')
    path = Path(path).resolve(); release = read(path)
    assert release['status'] == 'admitted_for_model_fit' and release['allow_model_fit'] is True
    assert release['model'] == read(HERE / 'protocol.json')['model']
    assert release['prepared_manifest_sha256'] == sha(prepared / 'manifest.json')
    assert release['actual_preflight_sha256'] == sha(prepared / 'actual_preflight.json')
    assert release['single_training_lane_available'] is True
    return path


def prepare(dest, admission_path):
    admission_path, admission = admission_check(admission_path)
    started = time.perf_counter(); runtime = base.versions(); check_contract()
    frozen = dict(admission['source_sha256']); frozen[str(admission_path)] = sha(admission_path)
    dump(dest / 'freeze_before_reconstruction.json', frozen)
    old = read(SOURCE_PREPARED / 'manifest.json')
    assert old['status'] == 'completed_actual_feature_preparation' and old['dev_energy_targets_read'] is False
    verify_hashes(old['source_sha256'])
    verify_hashes({SOURCE_PREPARED / k: v for k, v in old['artifacts_sha256'].items()})
    schema = read(SOURCE_PREPARED / 'feature_schema.json'); primary = schema['primary_use_values']
    assert schema['features'] == FEATURES
    train_ids = np.load(SOURCE_PREPARED / 'train_row_ids.npy')
    dev_ids = np.load(SOURCE_PREPARED / 'development_row_ids.npy')
    early_ids = np.load(SOURCE_PREPARED / 'early_stop_row_ids.npy')
    assert (len(train_ids), len(dev_ids), len(early_ids)) == (9543337, 3460272, 300000)
    np.testing.assert_array_equal(train_ids, np.load(base.FULL_IDS))
    np.testing.assert_array_equal(early_ids, np.load(base.EARLY_IDS))
    seen_train_ids = []
    def decoded_training_parts():
        for meter in range(4):
            encoded = pd.read_parquet(SOURCE_PREPARED / f'train_meter{meter}_features.parquet', columns=CATS)
            meta = pd.read_parquet(SOURCE_PREPARED / f'train_meter{meter}_rows.parquet', columns=META)
            assert meta.meter.eq(meter).all() and len(encoded) == len(meta)
            seen_train_ids.append(meta.original_row_id.to_numpy())
            log(f'GLOBAL VOCABULARY collect meter{meter} train rows={len(encoded):,}')
            yield decode_categories(encoded, primary, meta)
            del encoded, meta; gc.collect()
    vocabulary = fit_global_vocabulary(decoded_training_parts())
    merged_ids = np.concatenate(seen_train_ids)
    assert len(np.unique(merged_ids)) == len(train_ids)
    np.testing.assert_array_equal(np.sort(merged_ids), train_ids)
    dump(dest / 'global_category_vocabulary.json', vocabulary)
    copied = {}
    for name in old['artifacts_sha256']:
        # Reuse frozen targets, factors, metadata and positional IDs, not a refitted encoder.
        if name.endswith('.npy') or name.endswith('_rows.parquet'):
            shutil.copy2(SOURCE_PREPARED / name, dest / name)
            assert sha(dest / name) == old['artifacts_sha256'][name]
            copied[name] = sha(dest / name)
    checks = {}
    for meter in range(4):
        checks[str(meter)] = {}
        for part in ('train', 'dev'):
            encoded = pd.read_parquet(SOURCE_PREPARED / f'{part}_meter{meter}_features.parquet')
            meta = pd.read_parquet(SOURCE_PREPARED / f'{part}_meter{meter}_rows.parquet', columns=META)
            x, unknown = apply_global_vocabulary(encoded, primary, vocabulary, meta)
            assert list(x.columns) == FEATURES
            pd.testing.assert_frame_equal(x[NUMERIC], encoded[NUMERIC], check_exact=True)
            if part == 'train': assert all(v['unknown_nonmissing'] == 0 for v in unknown.values())
            path = dest / f'{part}_meter{meter}_features.parquet'
            storage.write_matrix(x, path)
            restored = storage.read_matrix(path)
            pd.testing.assert_frame_equal(restored, x.reset_index(drop=True), check_exact=True)
            assert storage.matrix_sha(restored) == storage.matrix_sha(x)
            for c in CATS:
                assert restored[c].cat.categories.tolist() == vocabulary[c]['values']
                assert restored[c].cat.ordered is False
            el = np.load(SOURCE_PREPARED / f'early_meter{meter}_local_positions.npy')
            if part == 'dev':
                np.testing.assert_array_equal(meta.original_row_id.to_numpy()[el], np.load(SOURCE_PREPARED / f'early_meter{meter}_row_ids.npy'))
            checks[str(meter)][part] = {'rows': len(x), 'feature_count': len(x.columns),
                'matrix_sha256': storage.matrix_sha(restored), 'matrix_file_sha256': sha(path),
                'category_schema_sha256': sha(path.with_suffix('.schema.json')), 'unknown_counts': unknown,
                'all19_numeric_columns_exactly_equal_v1': True, 'row_metadata_file_copied_exactly': True,
                'all9_categories_use_global_vocabulary': True}
            log(f'RECONSTRUCTED {part} meter{meter}; rows={len(x):,}; numeric19 exact; categories9 restored')
            del encoded, meta, x, restored; gc.collect()
    dump(dest / 'feature_schema.json', {'features': FEATURES, 'categorical_feature': CATS,
        'numeric_columns_unchanged': NUMERIC, 'primary_use_values': primary,
        'category_vocabulary': 'global_category_vocabulary.json', 'category_training_scope': 'Global authorized fullclean Jan-Jun before meter slicing'})
    verify_hashes(frozen)
    receipt = {'status': 'PASS_ACTUAL_CATEGORY_RECONSTRUCTION', 'train_rows': len(train_ids), 'dev_rows': len(dev_ids),
        'early_rows': len(early_ids), 'per_meter': checks, 'global_vocabulary_sizes': {c: len(v['values']) for c, v in vocabulary.items()},
        'copied_artifact_sha256': copied, 'v1_numeric_gte_weather_recomputed': False, 'v1_target_unit_transform_recomputed': False,
        'all_training_ids_seen_once': True, 'dev_targets_decoded': False, 'sealed_labels_read': False, 'model_fits': 0}
    dump(dest / 'actual_preflight.json', receipt)
    artifacts = {p.name: sha(p) for p in dest.iterdir() if p.is_file() and p.name not in ['manifest.json', 'run.log']}
    dump(dest / 'manifest.json', {'status': 'completed_actual_category_reconstruction', 'source_sha256': frozen,
        'artifacts_sha256': artifacts, 'versions': runtime, 'source_prepared_manifest_sha256': sha(SOURCE_PREPARED / 'manifest.json'),
        'actual_preflight_sha256': sha(dest / 'actual_preflight.json'), 'new_model_fits': 0,
        'dev_targets_decoded': False, 'elapsed_seconds': time.perf_counter() - started})
    log('CATEGORY RECONSTRUCTION COMPLETE; zero new fits')


def fit(dest, prepared_tag, admission_path, release_path):
    admission_path, admission = admission_check(admission_path)
    prepared = HERE / local_tag(prepared_tag); release_path = fit_release_check(release_path, prepared)
    protocol = check_contract(); original_protocol = read(V1 / 'protocol.json')
    pm = read(prepared / 'manifest.json'); actual = read(prepared / 'actual_preflight.json')
    assert pm['status'] == 'completed_actual_category_reconstruction' and actual['status'] == 'PASS_ACTUAL_CATEGORY_RECONSTRUCTION'
    verify_hashes(pm['source_sha256']); verify_hashes({prepared / k: v for k, v in pm['artifacts_sha256'].items()})
    frozen = dict(pm['source_sha256'])
    for p in [prepared / 'manifest.json', release_path, *[prepared / k for k in pm['artifacts_sha256']]]: frozen[str(p.resolve())] = sha(p)
    dump(dest / 'freeze_before_fit.json', frozen); dump(dest / 'original_parameters_before_fit.json', original_protocol['parameters'])
    runtime = base.versions(); start_all = time.perf_counter()
    ids, dev_ids = np.load(prepared / 'train_row_ids.npy'), np.load(prepared / 'development_row_ids.npy')
    early_ids = np.load(prepared / 'early_stop_row_ids.npy')
    np.testing.assert_array_equal(ids, np.load(base.FULL_IDS)); np.testing.assert_array_equal(early_ids, np.load(base.EARLY_IDS))
    for name in ('train_row_ids.npy', 'development_row_ids.npy', 'early_stop_row_ids.npy'): shutil.copy2(prepared / name, dest / name)
    native = pd.read_parquet(base.CACHE / 'dev_month07_08.parquet', columns=META + ['meter_reading'])
    np.testing.assert_array_equal(native.original_row_id.to_numpy(), dev_ids)
    assert len(native) == 3460272
    vy = np.log1p(native.meter_reading.to_numpy(dtype='float32')); factors = base.unit_factor(native)
    np.testing.assert_array_equal(factors, np.load(prepared / 'dev_unit_factor.npy'))
    vocabulary = read(prepared / 'global_category_vocabulary.json')
    expected_pandas_categories = [vocabulary[c]['values'] for c in FEATURES if c in CATS]
    manifest = {'status': 'running', 'model': protocol['model'], 'versions': runtime, 'parameters': original_protocol['parameters'],
        'source_sha256': frozen, 'features': FEATURES, 'categorical_feature': CATS, 'completed_meters': [],
        'train_rows': len(ids), 'development_rows': len(native), 'early_rows': len(early_ids),
        'thread_ceiling': 2, 'gpu_use': False, 'sealed_labels_read': False,
        'scope': 'Faithful category representation of one static Rank1 branch; all19 numeric features and fit setup unchanged from v1'}
    dump(dest / 'manifest.json', manifest)
    prediction = np.full(len(native), np.nan, dtype='float32'); raw_prediction = np.full(len(native), np.nan, dtype='float64')
    records = []
    for meter in range(4):
        tx = storage.read_matrix(prepared / f'train_meter{meter}_features.parquet')
        vx = storage.read_matrix(prepared / f'dev_meter{meter}_features.parquet')
        tr = pd.read_parquet(prepared / f'train_meter{meter}_rows.parquet')
        dr = pd.read_parquet(prepared / f'dev_meter{meter}_rows.parquet')
        vi = np.flatnonzero(native.meter.to_numpy() == meter)
        np.testing.assert_array_equal(dr.original_row_id.to_numpy(), dev_ids[vi])
        for part, x in [('train', tx), ('dev', vx)]:
            assert list(x.columns) == FEATURES and storage.matrix_sha(x) == actual['per_meter'][str(meter)][part]['matrix_sha256']
            assert all(isinstance(x[c].dtype, pd.CategoricalDtype) for c in CATS)
            for c in CATS: assert x[c].cat.categories.tolist() == vocabulary[c]['values']
        el = np.load(prepared / f'early_meter{meter}_local_positions.npy')
        np.testing.assert_array_equal(dr.original_row_id.to_numpy()[el], np.load(prepared / f'early_meter{meter}_row_ids.npy'))
        eg = vi[el]
        yy = tr.transformed_target.to_numpy(dtype='float32')
        eval_z = base.transform_target(native.meter_reading.to_numpy()[eg], factors[eg])
        evaluator = base.native_metric(vy[eg], factors[eg], eval_z)
        verify_hashes(frozen)
        model = lgb.LGBMRegressor(**original_protocol['parameters'])
        log(f'FIT categorical Rank1 meter{meter}; train={len(tx):,}; early={len(el):,}; global pandas categories9')
        started = time.perf_counter()
        model.fit(tx, yy, categorical_feature=CATS, eval_set=[(vx.iloc[el], eval_z)], eval_metric=evaluator,
            callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False), lgb.log_evaluation(100)])
        fit_seconds = time.perf_counter() - started
        mp = dest / f'meter{meter}.txt'; mp.write_text(model.booster_.model_to_string(), encoding='utf-8')
        restored = lgb.Booster(model_str=mp.read_text(encoding='utf-8'))
        assert restored.pandas_categorical == expected_pandas_categories
        assert len(restored.pandas_categorical) == 9
        np.testing.assert_allclose(model.predict(vx.iloc[:128], num_threads=2), restored.predict(vx.iloc[:128], num_threads=2), rtol=0, atol=1e-12)
        started = time.perf_counter(); raw = restored.predict(vx, num_threads=2).astype('float64')
        guess = base.inverse_native_log(raw, factors[vi]).astype('float32')
        predict_seconds = time.perf_counter() - started
        assert np.isfinite(raw).all() and np.isfinite(guess).all() and (guess >= 0).all()
        prediction[vi], raw_prediction[vi] = guess, raw
        frame = native.iloc[vi][META].copy(); frame['target_log'] = vy[vi]; frame['unit_factor'] = factors[vi]
        frame['raw_transformed_prediction'] = raw; frame[protocol['model']] = guess
        frame.to_parquet(dest / f'dev_meter{meter}_predictions.parquet', index=False)
        curve = model.evals_result_; rounds = len(curve['valid_0']['native_rmsle_clipped'])
        rec = {'model': protocol['model'], 'meter': meter, 'train_rows': len(tx), 'early_rows': len(el),
            **base.metrics(native.iloc[vi], vy[vi], guess), 'best_iteration': model.best_iteration_, 'evaluated_rounds': rounds,
            'hit_9999_round_cap': rounds == 9999, 'train_seconds': fit_seconds, 'prediction_seconds': predict_seconds,
            'model_sha256': sha(mp), 'model_bytes': mp.stat().st_size, 'pandas_categories_saved_and_restored': True,
            'serialization_roundtrip_passed': True, 'prediction_sha256': sha(dest / f'dev_meter{meter}_predictions.parquet')}
        records.append(rec); dump(dest / 'meter_results.json', records)
        dump(dest / f'meter{meter}_training_curve.json', curve); dump(dest / f'meter{meter}_resolved_parameters.json', model.booster_.params)
        manifest['completed_meters'].append(meter); dump(dest / 'manifest.json', manifest)
        log(json.dumps(rec))
        del tx, vx, tr, dr, model, restored, frame; gc.collect()
    assert np.isfinite(prediction).all() and np.isfinite(raw_prediction).all()
    frame = native[META].copy(); frame['target_log'] = vy; frame['unit_factor'] = factors
    frame['raw_transformed_prediction'] = raw_prediction; frame[protocol['model']] = prediction
    frame.to_parquet(dest / 'dev_predictions.parquet', index=False)
    saved = pd.read_parquet(dest / 'dev_predictions.parquet')
    np.testing.assert_array_equal(saved.original_row_id.to_numpy(), dev_ids); np.testing.assert_array_equal(saved.target_log.to_numpy(), vy)
    np.testing.assert_array_equal(saved[protocol['model']].to_numpy(), base.inverse_native_log(saved.raw_transformed_prediction.to_numpy(), factors).astype('float32'))
    result = {'model': protocol['model'], **base.metrics(native, vy, prediction),
        'train_seconds': sum(r['train_seconds'] for r in records), 'prediction_seconds': sum(r['prediction_seconds'] for r in records),
        'best_iterations_by_meter': {str(r['meter']): r['best_iteration'] for r in records},
        'model_bytes_total': sum(r['model_bytes'] for r in records), 'native_unit_inverse_formula_passed': True,
        'all_model_roundtrips_passed': True, 'all_models_store_global_pandas_categories': True,
        'predictions_sha256': sha(dest / 'dev_predictions.parquet'), 'scope': 'Reused Jul-Aug development only'}
    assert abs(result['rmsle'] - float(np.sqrt(np.mean((vy.astype('float64') - prediction.astype('float64')) ** 2)))) < 1e-12
    for rec in records: assert abs(result['by_meter'][str(rec['meter'])] - rec['rmsle']) < 1e-12
    verify_hashes(frozen); dump(dest / 'results.json', [result])
    manifest.update(status='completed', source_hashes_unchanged=True, predictions_sha256=result['predictions_sha256'], elapsed_seconds=time.perf_counter() - start_all)
    dump(dest / 'manifest.json', manifest); log('CATEGORY-FAITHFUL RANK1 COMPLETE ' + json.dumps(result))


def main():
    parser = argparse.ArgumentParser(); modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check-code', action='store_true'); modes.add_argument('--prepare', action='store_true'); modes.add_argument('--fit', action='store_true')
    parser.add_argument('--receipt'); parser.add_argument('--tag'); parser.add_argument('--prepared-tag'); parser.add_argument('--admission'); parser.add_argument('--fit-release')
    args = parser.parse_args()
    if args.check_code:
        check_contract()
        result = {'status': 'PASS_SOURCE_AND_SYNTHETIC_CONTRACT_ONLY', 'real_data_reads': False, 'model_fits': 0,
                  'source_sha256': {str(p): sha(p) for p in required_sources()}}
        if args.receipt:
            dest = HERE / local_tag(args.receipt)
            if dest.exists(): raise FileExistsError(dest)
            dump(dest, result)
        print(json.dumps({'status': result['status'], 'source_count': len(result['source_sha256']), 'real_data_reads': False})); return
    admission_check(args.admission)
    if args.fit: fit_release_check(args.fit_release, HERE / local_tag(args.prepared_tag))
    dest = HERE / local_tag(args.tag)
    if dest.exists(): raise FileExistsError(f'Preserving existing output {dest}')
    dest.mkdir()
    with (dest / 'run.log').open('w', encoding='utf-8') as stream:
        with contextlib.redirect_stdout(base.Tee(sys.stdout, stream)), contextlib.redirect_stderr(base.Tee(sys.stderr, stream)):
            try:
                if args.prepare: prepare(dest, args.admission)
                else: fit(dest, args.prepared_tag, args.admission, args.fit_release)
            except Exception as err:
                traceback.print_exc(); dump(dest / 'failure.json', {'error': repr(err), 'when': time.strftime('%Y-%m-%d %H:%M:%S')}); raise


if __name__ == '__main__': main()
