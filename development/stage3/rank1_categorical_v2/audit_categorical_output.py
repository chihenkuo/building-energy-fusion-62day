"""Small completed-output audit; no candidate output reads before root release."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse, datetime, gc, hashlib, importlib.util, json, traceback
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE3 = HERE.parent
RESEARCH = STAGE3.parent
CORE_PATH = STAGE3 / 'rank1_output_audit/audit_rank1.py'
CORE_SHA = '25c0864152bd589d6d4c8f05d376b8f897ff35e1763b1cf9ab57620dbb8ad319'
BOOTSTRAP_PATH = RESEARCH / 'stage2/audit_development.py'
BOOTSTRAP_SHA = '7be287356d5ef20ca78c89b53d7a9c481971a5f5c5dbe2c78b736b59380b2e10'
RUNNER_SHA = 'e7542bbc0807c7144da10a1fb31d8a434a133bdc8f5c3d6dc32d808e82469580'
STORAGE_PATH = STAGE3 / 'extended_cap_control/run_extended_cap_v2.py'
STORAGE_SHA = '238796897847bbb517cd8f2ebf8672d7ba96e2fbbb5fc6910ccb9e68e73969da'
MODEL = 'rank1_lgb_meter_static_gte_pandas_categories_native_eval'
INT_MODEL = 'rank1_lgb_meter_static_gte_native_eval'
CLOCK_MODEL = 'full_meter_lgb_standard_clock_context'
CAP_MODEL = CLOCK_MODEL + '_cap9999'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, obj):
    with Path(path).open('x', encoding='utf-8') as f: json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def local_tag(value):
    if not value or Path(value).name != value or value in ('.', '..'): raise ValueError('Local nonempty tag required')
    return value


def load_checked(path, digest, name):
    assert sha(path) == digest, str(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def shared_modules():
    core = load_checked(CORE_PATH, CORE_SHA, 'categorical_independent_inverse_core')
    bootstrap = load_checked(BOOTSTRAP_PATH, BOOTSTRAP_SHA, 'categorical_fixed_cluster_bootstrap')
    assert sha(HERE / 'run_rank1_categorical.py') == RUNNER_SHA
    assert sha(STORAGE_PATH) == STORAGE_SHA
    import run_rank1_categorical as runner
    return core, bootstrap, runner


def capacity_paths(folder, name):
    if name in (MODEL, INT_MODEL): return [folder / f'meter{k}.txt' for k in range(4)]
    if name == CLOCK_MODEL: return [folder / f'{CLOCK_MODEL}_meter{k}.txt' for k in range(4)]
    return [folder / f'{CAP_MODEL}_meter1.txt' if k == 1 else folder / 'reused' / f'{CLOCK_MODEL}_meter{k}.txt' for k in range(4)]


def gate(path):
    if not path: raise PermissionError('Root completed-category-output release required')
    release = read(path)
    assert release['status'] == 'admitted_for_completed_category_output_audit' and release['allow_prediction_read'] is True
    assert release['audit_script_sha256'] == sha(Path(__file__))
    run, prepared = HERE / local_tag(release['run_tag']), HERE / local_tag(release['prepared_tag'])
    assert sha(run / 'manifest.json') == release['completed_manifest_sha256']
    assert sha(prepared / 'manifest.json') == release['prepared_manifest_sha256']
    manifest = read(run / 'manifest.json')
    assert manifest['status'] == 'completed' and manifest['completed_meters'] == [0, 1, 2, 3]
    assert manifest['model'] == MODEL
    assert sha(run / 'dev_predictions.parquet') == manifest['predictions_sha256']
    comparisons = [(STAGE3 / 'rank1_comparator/run_v1', INT_MODEL, release['int_adaptation_manifest_sha256']),
                   (STAGE3 / 'full_data_v1', CLOCK_MODEL, release['full_data_manifest_sha256'])]
    if release.get('cap_run_tag'):
        comparisons.append((STAGE3 / 'extended_cap_control' / local_tag(release['cap_run_tag']), CAP_MODEL, release['cap_manifest_sha256']))
    for folder, name, digest in comparisons:
        assert sha(folder / 'manifest.json') == digest
        m = read(folder / 'manifest.json'); assert m['status'] == 'completed'
        assert sha(folder / 'dev_predictions.parquet') == m['predictions_sha256']
        if name == INT_MODEL: assert m['completed_meters'] == [0, 1, 2, 3]
        elif name == CLOCK_MODEL: assert all(f'{CLOCK_MODEL}_meter{k}' in m['completed_models'] for k in range(4))
        else: assert CAP_MODEL in m['completed_refits'] and m['saved_prediction_reconstruction_passed']
    # Anchor every consumed output before any prediction/target/feature decoding.
    snapshots = {}
    def anchor(path, expected=None):
        path = Path(path).resolve(); digest = sha(path) if expected is None else expected
        if str(path) in snapshots: assert snapshots[str(path)] == digest
        snapshots[str(path)] = digest
    anchor(path)
    anchor(Path(__file__), release['audit_script_sha256'])
    for source, digest in manifest['source_sha256'].items(): anchor(source, digest)
    pm = read(prepared / 'manifest.json')
    assert pm['status'] == 'completed_actual_category_reconstruction'
    for filename, digest in pm['artifacts_sha256'].items(): anchor(prepared / filename, digest)
    anchor(prepared / 'manifest.json', release['prepared_manifest_sha256'])
    for filename in ['manifest.json', 'results.json', 'meter_results.json', 'dev_predictions.parquet',
                     'train_row_ids.npy', 'development_row_ids.npy', 'early_stop_row_ids.npy']:
        anchor(run / filename)
    for meter in range(4):
        anchor(run / f'meter{meter}.txt'); anchor(run / f'meter{meter}_training_curve.json')
    for folder, name, digest in comparisons:
        m = read(folder / 'manifest.json')
        for source, expected in m['source_sha256'].items(): anchor(source, expected)
        for filename in ['manifest.json', 'results.json', 'dev_predictions.parquet', 'train_row_ids.npy', 'early_stop_row_ids.npy']:
            anchor(folder / filename)
        for model_path in capacity_paths(folder, name): anchor(model_path)
    for source, digest in snapshots.items(): assert sha(source) == digest, source
    return release, run, prepared, manifest, comparisons, snapshots


def model_capacity(paths):
    items = []
    for meter, path in enumerate(paths):
        trees = leaves = 0
        # Do not split potentially huge old sparse categorical bitsets into words.
        with path.open('r', encoding='utf-8') as stream:
            for line in stream:
                if line.startswith('Tree='): trees += 1
                elif line.startswith('num_leaves='): leaves += int(line.split('=', 1)[1])
        items.append({'meter': meter, 'path': str(path), 'trees': trees, 'leaves': leaves,
                      'stored_bytes': path.stat().st_size, 'sha256': sha(path)})
    return {'by_meter': items, 'trees': sum(i['trees'] for i in items), 'leaves': sum(i['leaves'] for i in items),
            'stored_bytes': sum(i['stored_bytes'] for i in items),
            'scope': 'Model-text storage and capacity; not deployment RAM, per-row FLOPs or speed.'}


def perform(dest, release_path, release, run, prepared, manifest, comparisons, snapshots):
    core, bootstrap, runner = shared_modules()
    import lightgbm as lgb
    assert manifest['source_hashes_unchanged'] and not manifest['sealed_labels_read'] and not manifest['gpu_use']
    assert manifest['parameters'] == read(STAGE3 / 'rank1_comparator/protocol.json')['parameters']
    # Hash-only provenance verification, without rebuilding any GTE/weather/features.
    # All source/prepared and consumed-output hashes were anchored by gate().
    raw = pd.read_parquet(RESEARCH / 'data_cache/dev_month07_08.parquet', columns=META + ['meter_reading'])
    ids, meters = raw.original_row_id.to_numpy(), raw.meter.to_numpy()
    assert len(raw) == 3460272 and raw.original_row_id.is_unique
    assert raw.timestamp.min() == pd.Timestamp('2016-07-01') and raw.timestamp.max() == pd.Timestamp('2016-08-31 23:00')
    target = np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    target64 = np.log1p(raw.meter_reading.to_numpy(dtype='float64'))
    factors = np.where((raw.site_id.to_numpy() == 0) & (meters == 0), .2931, 1.)
    train_ids = np.load(RESEARCH / 'stage3/preparation/full_clean_train_row_ids.npy')
    early_ids = np.load(RESEARCH / 'experiments/meter_models_v1/early_stop_row_ids.npy')
    np.testing.assert_array_equal(np.load(run / 'train_row_ids.npy'), train_ids)
    np.testing.assert_array_equal(np.load(run / 'development_row_ids.npy'), ids)
    np.testing.assert_array_equal(np.load(run / 'early_stop_row_ids.npy'), early_ids)
    assert not np.isin(train_ids, ids).any()
    frame = pd.read_parquet(run / 'dev_predictions.parquet')
    pd.testing.assert_frame_equal(frame[META], raw[META], check_dtype=False)
    np.testing.assert_array_equal(frame.target_log.to_numpy(dtype='float64'), target)
    np.testing.assert_array_equal(frame.unit_factor.to_numpy(), factors)
    pred, raw_z = frame[MODEL].to_numpy(dtype='float64'), frame.raw_transformed_prediction.to_numpy(dtype='float64')
    inverse = core.independent_inverse(raw_z, factors)
    np.testing.assert_allclose(pred, inverse.astype('float32'), rtol=0, atol=1e-6)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    result = read(run / 'results.json')[0]
    assert result['model'] == MODEL and result['native_unit_inverse_formula_passed']
    assert sha(run / 'dev_predictions.parquet') == manifest['predictions_sha256'] == result['predictions_sha256']
    assert abs(core.rmsle(target, pred) - result['rmsle']) < 1e-11
    vocab = read(prepared / 'global_category_vocabulary.json')
    categories = [vocab[c]['values'] for c in runner.FEATURES if c in runner.CATS]
    details = read(run / 'meter_results.json'); assert [r['meter'] for r in details] == [0, 1, 2, 3]
    replay_checks, fit_keys = [], []
    for meter, rec in enumerate(details):
        vi = np.flatnonzero(meters == meter)
        path = run / f'meter{meter}.txt'; assert sha(path) == rec['model_sha256']
        model = lgb.Booster(model_str=path.read_text(encoding='utf-8'))
        assert model.pandas_categorical == categories and len(model.pandas_categorical) == 9
        assert model.feature_name() == runner.FEATURES and model.num_trees() == rec['best_iteration']
        # Read the prepared matrix with its frozen category schema; no feature reconstruction.
        x = runner.storage.read_matrix(prepared / f'dev_meter{meter}_features.parquet')
        rows = pd.read_parquet(prepared / f'dev_meter{meter}_rows.parquet', columns=META)
        np.testing.assert_array_equal(rows.original_row_id.to_numpy(), ids[vi])
        probe = np.unique(np.linspace(0, len(x) - 1, min(256, len(x)), dtype='int64'))
        replay = model.predict(x.iloc[probe], num_threads=2)
        np.testing.assert_allclose(replay, raw_z[vi[probe]], rtol=0, atol=1e-12)
        eg, el = core.early_positions(ids, meters, early_ids, meter)
        np.testing.assert_array_equal(np.load(prepared / f'early_meter{meter}_local_positions.npy'), el)
        curve = read(run / f'meter{meter}_training_curve.json')['valid_0']['native_rmsle_clipped']
        assert len(curve) == rec['evaluated_rounds'] and bool(rec['hit_9999_round_cap']) == (len(curve) == 9999)
        assert abs(core.rmsle(target[eg], inverse[eg]) - curve[rec['best_iteration'] - 1]) < 2e-10
        assert abs(core.rmsle(target[vi], pred[vi]) - rec['rmsle']) < 1e-11
        assert abs(result['by_meter'][str(meter)] - rec['rmsle']) < 1e-11
        trmeta = pd.read_parquet(prepared / f'train_meter{meter}_rows.parquet', columns=['building_id', 'meter'])
        fit_keys.append(np.unique(trmeta.building_id.to_numpy(dtype='int64') * 4 + trmeta.meter.to_numpy()))
        replay_checks.append({'meter': meter, 'sample_rows': len(probe), 'max_abs_raw_prediction_difference': float(np.max(np.abs(replay - raw_z[vi[probe]]))),
                              'pandas_global_vocabulary_exact': True, 'native_early_curve_recomputed': True})
        del x, rows, model, trmeta; gc.collect()
    values = {MODEL: pred}; lineage = []
    capacities = {MODEL: model_capacity(capacity_paths(run, MODEL))}
    for folder, name, _ in comparisons:
        m = read(folder / 'manifest.json')
        np.testing.assert_array_equal(np.load(folder / 'train_row_ids.npy'), train_ids)
        np.testing.assert_array_equal(np.load(folder / 'early_stop_row_ids.npy'), early_ids)
        f = pd.read_parquet(folder / 'dev_predictions.parquet', columns=META + ['target_log', name])
        pd.testing.assert_frame_equal(f[META], raw[META], check_dtype=False)
        np.testing.assert_array_equal(f.target_log.to_numpy(dtype='float64'), target)
        values[name] = f[name].to_numpy(dtype='float64')
        r = next(r for r in read(folder / 'results.json') if r['model'] == name)
        assert np.isfinite(values[name]).all() and (values[name] >= 0).all()
        assert abs(core.rmsle(target, values[name]) - r['rmsle']) < 1e-11
        if name == INT_MODEL:
            assert m['parameters'] == manifest['parameters']
        capacities[name] = model_capacity(capacity_paths(folder, name))
        lineage.append({'model': name, 'manifest_sha256': sha(folder / 'manifest.json'), 'prediction_sha256': sha(folder / 'dev_predictions.parquet')})
        del f
    keys = raw.building_id.to_numpy(dtype='int64') * 4 + meters
    cold = ~np.isin(keys, np.unique(np.concatenate(fit_keys)))
    _, group = np.unique(keys, return_inverse=True); counts = np.bincount(group)
    strata = {'all': np.ones(len(raw), dtype=bool), 'zero': target == 0, 'positive': target > 0,
        'cold_pair': cold, 'known_pair': ~cold, 'july': raw.timestamp.dt.month.eq(7).to_numpy(), 'august': raw.timestamp.dt.month.eq(8).to_numpy(),
        'legacy_building1099': raw.building_id.eq(1099).to_numpy(),
        'legacy_early_electric_cohort': (raw.building_id.le(104) & raw.meter.eq(0)).to_numpy()}
    for meter in range(4): strata[f'meter_{meter}'] = meters == meter
    summaries, strata_rows, paired = [], [], []
    squared = {name: (value - target) ** 2 for name, value in values.items()}
    for name, sq in squared.items():
        summaries.append({'model': name, 'rows': len(sq), 'rmsle': float(np.sqrt(sq.mean())),
            'macro_building_meter_rmsle': float(np.sqrt(np.bincount(group, weights=sq) / counts).mean()),
            'rmsle_float64_log_target_sensitivity': core.rmsle(target64, values[name]),
            **{k: capacities[name][k] for k in ('trees', 'leaves', 'stored_bytes')}})
        for label, mask in strata.items():
            n = int(mask.sum()); strata_rows.append({'model': name, 'stratum': label, 'rows': n,
                'rmsle': float(np.sqrt(sq[mask].mean())) if n else None, 'squared_log_error_sum': float(sq[mask].sum())})
    for _, name, _ in comparisons:
        paired.append({'baseline': name, 'candidate': MODEL, 'relative_improvement_pct': 100 * (1 - np.sqrt(squared[MODEL].mean() / squared[name].mean())),
            'building_cluster_bootstrap': bootstrap.bootstrap_groups(raw.building_id.to_numpy(), squared[name], squared[MODEL]),
            'site_cluster_bootstrap': bootstrap.bootstrap_groups(raw.site_id.to_numpy(), squared[name], squared[MODEL])})
    # No source or comparator content changed during the read-only audit.
    assert sha(CORE_PATH) == CORE_SHA and sha(BOOTSTRAP_PATH) == BOOTSTRAP_SHA
    assert sha(HERE / 'run_rank1_categorical.py') == RUNNER_SHA and sha(STORAGE_PATH) == STORAGE_SHA
    assert sha(run / 'manifest.json') == release['completed_manifest_sha256']
    for folder, _, digest in comparisons: assert sha(folder / 'manifest.json') == digest
    for source, digest in snapshots.items(): assert sha(source) == digest, source
    report = {'status': 'PASS_COMPLETED_CATEGORY_OUTPUT_AUDIT', 'models': summaries, 'paired_comparisons': paired,
        'model_capacity': capacities, 'model_reload_replay': replay_checks, 'comparison_sources': lineage,
        'independent_inverse_max_abs_float32_difference': float(np.max(np.abs(pred - inverse.astype('float32')))),
        'cap_clock_included': any(name == CAP_MODEL for _, name, _ in comparisons),
        'verification': {'all3460272_raw_ids_metadata_native_targets_exact': True, 'common_train_and_early_ids': True,
            'independent_native_inverse_and_float64_metrics': True, 'per_meter_native_early_and_final_scores_recomputed': True,
            'pandas_global_category_model_and_prepared_matrix_consistent': True, 'model_reload_256_rows_per_meter': True,
            'no_feature_or_gte_rebuild': True, 'model_fits': 0, 'sealed_labels_read': False},
        'scope': 'Previously exposed Jul-Aug development; representation effect isolated only in the comparison against preserved v1 int adaptation.',
        'caveats': [
            'One static source-derived Rank1 branch, not the whole winning ensemble or exact historical leaderboard reproduction.',
            'Retains native rather than transformed early stopping, modern LightGBM/pandas, v1 float32/GTE fallback and observed-weather adaptations.',
            'Global pandas vocabulary/storage is part of representation; old sparse-int model size was adaptation dependent, not an inherent published-method requirement.',
            'Fullclock/capclock differ in feature and capacity configuration; these are strong anchors, not pure category-effect ablations.',
            'One seed and reused development; bootstrap intervals are descriptive and not selection adjusted. No SOTA/novelty/untouched-test claim.',
            'Stored bytes/trees/leaves are capacity measures, not per-row FLOPs, deployment RAM or fair runtime comparisons.'],
        'all_consumed_input_hashes_rechecked_before_output': True,
        'input_snapshot_sha256': sha(dest / 'input_snapshot.json'),
        'audit_script_sha256': sha(Path(__file__)), 'release_sha256': sha(release_path),
        'candidate_manifest_sha256': sha(run / 'manifest.json'), 'candidate_prediction_sha256': sha(run / 'dev_predictions.parquet')}
    dump(dest / 'audit.json', report); pd.DataFrame(summaries).to_csv(dest / 'comparison.csv', index=False)
    pd.DataFrame(strata_rows).to_csv(dest / 'strata.csv', index=False)
    print(json.dumps({'status': report['status'], 'output': str(dest), 'models': summaries}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--check-code', action='store_true')
    parser.add_argument('--receipt'); parser.add_argument('--release'); parser.add_argument('--tag'); args = parser.parse_args()
    if args.check_code:
        shared_modules()
        try: gate(None)
        except PermissionError: pass
        else: raise AssertionError('Missing-release guard failed')
        record = {'status': 'PASS_SOURCE_CONTRACT_ONLY', 'candidate_predictions_read': False, 'real_data_read': False, 'model_fits': 0,
            'audit_script_sha256': sha(Path(__file__)), 'reused_checked_sources': {str(CORE_PATH): CORE_SHA, str(BOOTSTRAP_PATH): BOOTSTRAP_SHA,
                str(HERE / 'run_rank1_categorical.py'): RUNNER_SHA, str(STORAGE_PATH): STORAGE_SHA}}
        if args.receipt: dump(HERE / local_tag(args.receipt), record)
        print(json.dumps(record)); return
    release, run, prepared, manifest, comparisons, snapshots = gate(args.release)
    dest = HERE / local_tag(args.tag)
    if dest.exists(): raise FileExistsError(f'Preserving existing audit {dest}')
    dest.mkdir(); dump(dest / 'invocation.json', {'release': str(Path(args.release).resolve()), 'release_sha256': sha(args.release), 'started': datetime.datetime.now().isoformat()})
    dump(dest / 'input_snapshot.json', snapshots)
    try: perform(dest, args.release, release, run, prepared, manifest, comparisons, snapshots)
    except Exception as err:
        dump(dest / 'failure.json', {'error': repr(err), 'traceback': traceback.format_exc()}); raise


if __name__ == '__main__': main()
