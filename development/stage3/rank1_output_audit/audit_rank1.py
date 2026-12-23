"""Independent completed-output audit. No candidate reads without root release."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse, datetime, decimal, gc, hashlib, importlib.util, json, traceback
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
CANDIDATE = HERE.parent / 'rank1_comparator'
BASELINE = HERE.parent / 'full_data_v1'
CACHE = RESEARCH / 'data_cache'
MODEL = 'rank1_lgb_meter_static_gte_native_eval'
BASE_MODELS = ['full_meter_lgb_native', 'full_meter_lgb_standard_clock_context']
BOOTSTRAP_SOURCE_SHA256 = '7be287356d5ef20ca78c89b53d7a9c481971a5f5c5dbe2c78b736b59380b2e10'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
CATS = ['building_id', 'site_id', 'primary_use', 'hour', 'weekday', 'weekday_hour',
        'building_weekday_hour', 'building_weekday', 'building_hour']
LIMITATIONS = [
    'All scores use repeatedly exposed July-August development labels, not untouched testing or SOTA proof.',
    'One source-derived static branch is not the full winning ensemble or an exact leaderboard reproduction.',
    'GTE training encodings are in-sample; no inner OOF claim. Development GTE is frozen from Jan-Jun.',
    '500 leaves and a 9999-round cap differ from the 127-leaf/800-round controls; this is not a pure GTE ablation.',
    'One fixed seed, no equal-budget HPO or repeated temporal-origin validation; descriptive intervals are not selection adjusted.',
    'Observed 2016 weather and centered actual-row windows are permitted; this does not validate real-time weather availability.',
    'Legacy exclusions are heuristic cohorts, not verified fault labels. Timing is diagnostic under a shared CPU.',
]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=str)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def local_tag(value):
    if not value or Path(value).name != value or value in ('.', '..'):
        raise ValueError('A local, nonempty tag is required')
    return value


def factors_from_metadata(frame):
    return np.where((frame.site_id.to_numpy() == 0) & (frame.meter.to_numpy() == 0), .2931, 1.).astype('float64')


def independent_inverse(raw_z, factors):
    """Direct energy inversion for ordinary z, independent stable branch for large z."""
    z, c = np.broadcast_arrays(np.asarray(raw_z, dtype='float64'), np.asarray(factors, dtype='float64'))
    assert np.isfinite(z).all() and np.isfinite(c).all() and ((c > 0) & (c <= 1)).all()
    t = np.maximum(z, 0)
    out = np.empty_like(t)
    ordinary = t <= 40
    out[ordinary] = np.log1p(np.expm1(t[ordinary]) / c[ordinary])
    out[~ordinary] = t[~ordinary] - np.log(c[~ordinary]) + np.log1p((c[~ordinary] - 1) * np.exp(-t[~ordinary]))
    assert np.isfinite(out).all() and (out >= 0).all()
    return out


def rmsle(target, pred):
    d = np.asarray(target, dtype='float64') - np.asarray(pred, dtype='float64')
    return float(np.sqrt(np.mean(d * d)))


def early_positions(all_ids, meters, fixed_early_ids, meter):
    global_pos = pd.Index(all_ids).get_indexer(fixed_early_ids)
    assert (global_pos >= 0).all() and len(np.unique(fixed_early_ids)) == len(fixed_early_ids)
    chosen = global_pos[np.asarray(meters)[global_pos] == meter]
    meter_pos = np.flatnonzero(np.asarray(meters) == meter)
    local = np.searchsorted(meter_pos, chosen)
    np.testing.assert_array_equal(meter_pos[local], chosen)
    return chosen, local


def release_check(release_path, run_tag, prepared_tag):
    # Only the explicit release and small completed manifest are read before permission is established.
    if not release_path: raise PermissionError('Root release is required before candidate-output audit')
    release = read(release_path)
    assert release['status'] == 'admitted_for_completed_output_audit'
    assert release['allow_candidate_prediction_read'] is True
    assert release['run_tag'] == local_tag(run_tag)
    assert release['prepared_tag'] == local_tag(prepared_tag)
    assert release['audit_script_sha256'] == sha(Path(__file__))
    run, prepared = CANDIDATE / run_tag, CANDIDATE / prepared_tag
    assert release['completed_manifest_sha256'] == sha(run / 'manifest.json')
    assert release['prepared_manifest_sha256'] == sha(prepared / 'manifest.json')
    manifest = read(run / 'manifest.json')
    assert manifest['status'] == 'completed' and manifest['completed_meters'] == [0, 1, 2, 3]
    return release, run, prepared, manifest


def verify_hashes(mapping):
    for path, digest in mapping.items(): assert sha(path) == digest, str(path)


def synthetic_checks():
    # Decimal oracle does not import the candidate helper or decode real data.
    z = np.array([-3., 0., 1e-10, .5, 8., 40., 41., 1000.])
    for factor in (1., .2931):
        actual = independent_inverse(z, factor)
        expected = []
        with decimal.localcontext() as ctx:
            ctx.prec = 70
            c = decimal.Decimal(str(factor))
            for item in z:
                t = decimal.Decimal(str(max(item, 0.)))
                expected.append(float(((t.exp() - 1) / c + 1).ln()))
        np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=3e-15)
    frame = pd.DataFrame({'site_id': [0, 0, 1, 15], 'meter': [0, 1, 0, 3]})
    np.testing.assert_array_equal(factors_from_metadata(frame), [.2931, 1., 1., 1.])
    ids, meters, early = np.array([4, 8, 11, 20, 37]), np.array([0, 1, 0, 1, 0]), np.array([37, 8, 4])
    glob, loc = early_positions(ids, meters, early, 0)
    np.testing.assert_array_equal(glob, [4, 0]); np.testing.assert_array_equal(loc, [2, 0])
    try: release_check(None, 'run_v1', 'prepared_v1')
    except PermissionError: pass
    else: raise AssertionError('Missing-release guard failed')
    return {'status': 'PASS_SYNTHETIC_ONLY', 'checks': {
        'independent_decimal_inverse_zero_negative_ordinary_large': True,
        'unit_scope_site0_meter0_only': True, 'unsorted_early_ids_position_alignment': True,
        'missing_release_rejected_before_candidate_reads': True},
        'candidate_predictions_read': False, 'real_data_read': False, 'model_fits': 0,
        'script_sha256': sha(Path(__file__))}


def audit(args):
    release, run, prepared, manifest = release_check(args.release, args.run_tag, args.prepared_tag)
    dest = HERE / local_tag(args.tag)
    if dest.exists(): raise FileExistsError(f'Preserving existing audit {dest}')
    dest.mkdir()
    dump(dest / 'invocation.json', {'release': str(Path(args.release).resolve()), 'release_sha256': sha(args.release),
        'script_sha256': sha(Path(__file__)), 'started_local': datetime.datetime.now().isoformat(),
        'read_scope': 'Jan-Jun training and Jul-Aug development only; no model refit'})
    try:
        perform_audit(dest, run, prepared, manifest)
    except Exception as error:
        dump(dest / 'failure.json', {'error': repr(error), 'traceback': traceback.format_exc()})
        raise


def perform_audit(dest, run, prepared, manifest):
    import lightgbm as lgb
    bootstrap_source = RESEARCH / 'stage2/audit_development.py'
    assert sha(bootstrap_source) == BOOTSTRAP_SOURCE_SHA256
    spec = importlib.util.spec_from_file_location('fixed_development_audit', bootstrap_source)
    shared = importlib.util.module_from_spec(spec); spec.loader.exec_module(shared)
    pm = read(prepared / 'manifest.json')
    protocol = read(CANDIDATE / 'protocol.json')
    verify_hashes(manifest['source_sha256'])
    verify_hashes({prepared / name: digest for name, digest in pm['artifacts_sha256'].items()})
    baseline_manifest = read(BASELINE / 'manifest.json')
    assert baseline_manifest['status'] == 'completed' and baseline_manifest['families'] == BASE_MODELS
    assert set(baseline_manifest['completed_models']) == {f'{name}_meter{meter}' for name in BASE_MODELS for meter in range(4)}
    assert baseline_manifest['source_hashes_unchanged'] and baseline_manifest['saved_prediction_formula_check']
    verify_hashes(baseline_manifest['source_sha256'])
    assert sha(BASELINE / 'dev_predictions.parquet') == baseline_manifest['predictions_sha256']
    assert manifest['source_hashes_unchanged'] and not manifest['sealed_labels_accessed'] and not manifest['gpu_use']
    assert manifest['parameters'] == protocol['parameters']
    assert manifest['categorical_feature'] == CATS and len(manifest['feature_names']) == 28
    assert (manifest['train_rows'], manifest['development_rows'], manifest['early_rows']) == (9543337, 3460272, 300000)
    train_ids = np.load(RESEARCH / 'stage3/preparation/full_clean_train_row_ids.npy')
    early_ids = np.load(RESEARCH / 'experiments/meter_models_v1/early_stop_row_ids.npy')
    for folder in (run, prepared, BASELINE):
        np.testing.assert_array_equal(np.load(folder / 'train_row_ids.npy'), train_ids)
        np.testing.assert_array_equal(np.load(folder / 'early_stop_row_ids.npy'), early_ids)
    raw = pd.read_parquet(CACHE / 'dev_month07_08.parquet', columns=META + ['meter_reading'])
    assert len(raw) == 3460272 and raw.original_row_id.is_unique
    assert raw.timestamp.min() == pd.Timestamp('2016-07-01') and raw.timestamp.max() == pd.Timestamp('2016-08-31 23:00')
    ids, meters = raw.original_row_id.to_numpy(), raw.meter.to_numpy()
    target = np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    target64 = np.log1p(raw.meter_reading.to_numpy(dtype='float64'))
    factors = factors_from_metadata(raw)
    np.testing.assert_array_equal(np.load(run / 'development_row_ids.npy'), ids)
    np.testing.assert_array_equal(np.load(prepared / 'development_row_ids.npy'), ids)
    np.testing.assert_array_equal(np.load(BASELINE / 'dev_row_ids.npy'), ids)
    np.testing.assert_array_equal(np.load(prepared / 'dev_unit_factor.npy'), factors)
    assert not np.isin(train_ids, ids).any()
    frame = pd.read_parquet(run / 'dev_predictions.parquet')
    pd.testing.assert_frame_equal(frame[META], raw[META], check_dtype=False)
    np.testing.assert_array_equal(frame.target_log.to_numpy(dtype='float64'), target)
    np.testing.assert_array_equal(frame.unit_factor.to_numpy(), factors)
    raw_z, pred = frame.raw_transformed_prediction.to_numpy(dtype='float64'), frame[MODEL].to_numpy(dtype='float64')
    inverse = independent_inverse(raw_z, factors)
    np.testing.assert_allclose(pred, inverse.astype('float32'), rtol=0, atol=1e-6)
    inverse_error = float(np.max(np.abs(pred - inverse.astype('float32'))))
    assert np.isfinite(pred).all() and (pred >= 0).all()
    results = read(run / 'results.json'); assert len(results) == 1
    result = results[0]
    assert result['model'] == MODEL and result['native_unit_inverse_formula_passed'] and result['all_model_roundtrips_passed']
    assert sha(run / 'dev_predictions.parquet') == result['predictions_sha256'] == manifest['predictions_sha256']
    assert abs(rmsle(target, pred) - result['rmsle']) < 1e-11
    train = pd.read_parquet(CACHE / 'train_month01_06.parquet', columns=META + ['meter_reading'])
    positions = pd.Index(train.original_row_id).get_indexer(train_ids)
    assert (positions >= 0).all()
    train = train.iloc[positions].reset_index(drop=True)
    np.testing.assert_array_equal(train.original_row_id.to_numpy(), train_ids)
    assert train.timestamp.min() >= pd.Timestamp('2016-01-01') and train.timestamp.max() < pd.Timestamp('2016-07-01')
    tc = factors_from_metadata(train)
    z = np.log1p(train.meter_reading.to_numpy(dtype='float64') * tc).astype('float32')
    np.testing.assert_array_equal(np.load(prepared / 'train_unit_factor.npy'), tc)
    np.testing.assert_array_equal(np.load(prepared / 'train_transformed_target.npy'), z)
    fit_keys = train.building_id.to_numpy(dtype='int64') * 4 + train.meter.to_numpy(dtype='int64')
    keys = raw.building_id.to_numpy(dtype='int64') * 4 + meters
    cold = ~np.isin(keys, np.unique(fit_keys))
    per_records = read(run / 'meter_results.json')
    assert [r['meter'] for r in per_records] == [0, 1, 2, 3]
    model_checks, complexity = [], []
    for meter, rec in enumerate(per_records):
        vi, ti = np.flatnonzero(meters == meter), np.flatnonzero(train.meter.to_numpy() == meter)
        dr = pd.read_parquet(prepared / f'dev_meter{meter}_rows.parquet')
        tr = pd.read_parquet(prepared / f'train_meter{meter}_rows.parquet')
        np.testing.assert_array_equal(dr.original_row_id.to_numpy(), ids[vi])
        np.testing.assert_array_equal(tr.original_row_id.to_numpy(), train_ids[ti])
        np.testing.assert_array_equal(tr.transformed_target.to_numpy(), z[ti])
        np.testing.assert_array_equal(tr.unit_factor.to_numpy(), tc[ti])
        np.testing.assert_array_equal(tr.native_target_log.to_numpy(), np.log1p(train.meter_reading.to_numpy(dtype='float32')[ti]))
        np.testing.assert_array_equal(dr.unit_factor.to_numpy(), factors[vi])
        eg, el = early_positions(ids, meters, early_ids, meter)
        np.testing.assert_array_equal(np.load(prepared / f'early_meter{meter}_local_positions.npy'), el)
        np.testing.assert_array_equal(np.load(prepared / f'early_meter{meter}_row_ids.npy'), ids[eg])
        # Native callback truth is the original float32 log target, not inverse-rounded transformed truth.
        eval_z = np.log1p(raw.meter_reading.to_numpy(dtype='float64')[eg] * factors[eg]).astype('float32')
        assert eval_z.dtype == np.dtype('float32') and len(eval_z) == rec['early_rows']
        curve = read(run / f'meter{meter}_training_curve.json')['valid_0']['native_rmsle_clipped']
        best = rec['best_iteration']
        assert 1 <= best <= len(curve) == rec['evaluated_rounds'] <= 9999
        assert abs(curve[best - 1] - min(curve)) < 1e-12
        assert bool(rec['hit_9999_round_cap']) == (len(curve) == 9999)
        native_early_score = rmsle(target[eg], inverse[eg])
        assert abs(native_early_score - curve[best - 1]) < 2e-10, (meter, native_early_score, curve[best - 1])
        assert abs(rmsle(target[vi], pred[vi]) - rec['rmsle']) < 1e-11
        assert abs(rec['rmsle'] - result['by_meter'][str(meter)]) < 1e-11
        assert sha(run / f'meter{meter}.txt') == rec['model_sha256']
        assert sha(run / f'dev_meter{meter}_predictions.parquet') == rec['prediction_sha256']
        saved_part = pd.read_parquet(run / f'dev_meter{meter}_predictions.parquet')
        pd.testing.assert_frame_equal(saved_part.reset_index(drop=True), frame.iloc[vi].reset_index(drop=True))
        model = lgb.Booster(model_str=(run / f'meter{meter}.txt').read_text(encoding='utf-8'))
        assert model.feature_name() == manifest['feature_names'] and model.num_trees() == best
        resolved = read(run / f'meter{meter}_resolved_parameters.json')
        assert resolved['num_leaves'] == 500 and resolved['learning_rate'] == .03 and resolved['num_threads'] == 2
        assert resolved['categorical_column'] == [manifest['feature_names'].index(c) for c in CATS]
        x = pd.read_parquet(prepared / f'dev_meter{meter}_features.parquet')
        assert list(x.columns) == manifest['feature_names'] and all(x[c].dtype == np.dtype('int32') for c in CATS)
        probe = np.unique(np.linspace(0, len(x) - 1, min(256, len(x)), dtype='int64'))
        replay = model.predict(x.iloc[probe], num_threads=2)
        np.testing.assert_allclose(replay, raw_z[vi[probe]], rtol=0, atol=1e-12)
        model_dump = model.dump_model()
        complexity.append({'meter': meter, 'trees': model.num_trees(), 'leaves': sum(t['num_leaves'] for t in model_dump['tree_info']),
                           'model_bytes': (run / f'meter{meter}.txt').stat().st_size})
        model_checks.append({'meter': meter, 'train_rows': len(ti), 'dev_rows': len(vi), 'early_rows': len(eg),
            'best_iteration': best, 'evaluated_rounds': len(curve), 'hit_cap': rec['hit_9999_round_cap'],
            'independent_native_early_rmsle': native_early_score, 'saved_curve_best_rmsle': curve[best - 1],
            'early_transformed_target_range': [float(eval_z.min()), float(eval_z.max())],
            'all_native_targets_and_training_z_match_raw': True, 'model_replay_samples': len(probe),
            'model_replay_max_abs_raw_z_error': float(np.max(np.abs(replay - raw_z[vi[probe]])))})
        del dr, tr, saved_part, model, model_dump, x; gc.collect()
    baseline = pd.read_parquet(BASELINE / 'dev_predictions.parquet')
    pd.testing.assert_frame_equal(baseline[META], raw[META], check_dtype=False)
    np.testing.assert_array_equal(baseline.target_log.to_numpy(dtype='float64'), target)
    base_results = {r['model']: r for r in read(BASELINE / 'results.json')}
    values = {name: baseline[name].to_numpy(dtype='float64') for name in BASE_MODELS}
    values[MODEL] = pred
    masks = {'all': np.ones(len(raw), dtype=bool), 'zero': target == 0, 'positive': target > 0,
        'clean_fit_cold_pair': cold, 'clean_fit_known_pair': ~cold,
        'july': raw.timestamp.dt.month.eq(7).to_numpy(), 'august': raw.timestamp.dt.month.eq(8).to_numpy(),
        'legacy_building1099': raw.building_id.eq(1099).to_numpy(),
        'legacy_early_electric_building_cohort': (raw.building_id.le(104) & raw.meter.eq(0)).to_numpy(),
        'unit_converted_site0_meter0': factors != 1, 'unit_unchanged': factors == 1}
    masks['rest_of_legacy_cohorts'] = ~(masks['legacy_building1099'] | masks['legacy_early_electric_building_cohort'])
    for meter in range(4):
        masks[f'meter_{meter}'] = meters == meter
        masks[f'meter_{meter}_zero'] = (meters == meter) & (target == 0)
        masks[f'meter_{meter}_positive'] = (meters == meter) & (target > 0)
    for site in sorted(raw.site_id.unique()): masks[f'site_{site}'] = raw.site_id.eq(site).to_numpy()
    _, group = np.unique(keys, return_inverse=True); counts = np.bincount(group)
    summaries, strata, comparisons = [], [], []
    sq = {}
    for name, guess in values.items():
        assert np.isfinite(guess).all() and (guess >= 0).all()
        sq[name] = (target - guess) ** 2
        score = float(np.sqrt(sq[name].mean()))
        if name in base_results: assert abs(score - base_results[name]['rmsle']) < 1e-11
        summaries.append({'model': name, 'rows': len(guess), 'rmsle': score,
            'rmsle_float64_log_target_sensitivity': rmsle(target64, guess),
            'mae_log_float64': float(np.mean(np.abs(target - guess))),
            'macro_building_meter_rmsle': float(np.sqrt(np.bincount(group, weights=sq[name]) / counts).mean()),
            'building_meter_groups': len(counts)})
        for label, mask in masks.items():
            n = int(mask.sum())
            strata.append({'model': name, 'stratum': label, 'rows': n,
                'rmsle': float(np.sqrt(sq[name][mask].mean())) if n else None,
                'squared_log_error_sum': float(sq[name][mask].sum())})
        assert np.isclose(sum(sq[name][meters == m].sum() for m in range(4)), sq[name].sum(), rtol=1e-12, atol=1e-7)
    for name in BASE_MODELS:
        comparisons.append({'baseline': name, 'candidate': MODEL,
            'relative_improvement_pct': 100 * (1 - np.sqrt(sq[MODEL].mean() / sq[name].mean())),
            'candidate_minus_baseline_sse': float(sq[MODEL].sum() - sq[name].sum()),
            'building_cluster_bootstrap': shared.bootstrap_groups(raw.building_id.to_numpy(), sq[name], sq[MODEL]),
            'site_cluster_bootstrap': shared.bootstrap_groups(raw.site_id.to_numpy(), sq[name], sq[MODEL])})
    verify_hashes(manifest['source_sha256'])
    verify_hashes(baseline_manifest['source_sha256'])
    assert sha(BASELINE / 'dev_predictions.parquet') == baseline_manifest['predictions_sha256']
    assert sha(bootstrap_source) == BOOTSTRAP_SOURCE_SHA256
    output = {'status': 'PASS_COMPLETED_OUTPUT_AUDIT', 'evaluation_scope': 'All raw Jul-Aug reused development only',
        'models': summaries, 'comparisons': comparisons, 'per_meter_verification': model_checks,
        'complexity': {'by_meter': complexity, 'total_trees': sum(r['trees'] for r in complexity),
            'total_leaves': sum(r['leaves'] for r in complexity), 'total_model_bytes': sum(r['model_bytes'] for r in complexity),
            'interpretation': 'Storage/capacity only; each row traverses its one meter booster. Not FLOPs or speed.'},
        'verification': {'exact_full_clean_train_ids': True, 'exact_all_raw_dev_ids_metadata_targets': True,
            'train_dev_disjoint': True, 'exact_unsorted_common_early_ids_and_native_curve': True,
            'independent_site0_meter0_unit_conversion_and_inverse': True, 'all_training_z_matches_raw': True,
            'all_saved_predictions_finite_and_native_nonnegative': True, 'pooled_and_per_meter_float64_recompute': True,
            'per_meter_and_pooled_prediction_files_equal': True, 'model_serialization_replay': True,
            'frozen_source_and_prepared_artifact_hashes': True, 'sealed_labels_accessed': False, 'model_fits': 0},
        'max_abs_native_prediction_difference_from_independent_inverse_float32': inverse_error,
        'max_abs_float32_vs_float64_native_log_target': float(np.max(np.abs(target - target64))),
        'source_sha256': {str(p): sha(p) for p in [Path(__file__), Path(shared.__file__), run / 'manifest.json',
            run / 'results.json', run / 'dev_predictions.parquet', prepared / 'manifest.json', BASELINE / 'manifest.json',
            BASELINE / 'results.json', BASELINE / 'dev_predictions.parquet']},
        'limitations': LIMITATIONS}
    dump(dest / 'audit.json', output)
    pd.DataFrame(summaries).to_csv(dest / 'comparison.csv', index=False)
    pd.DataFrame(strata).to_csv(dest / 'strata.csv', index=False)
    dump(dest / 'decision.json', {'status': 'DESCRIPTIVE_DEVELOPMENT_COMPARISON_ONLY',
        'primary_reference': BASE_MODELS[1], 'comparisons': comparisons,
        'does_not_establish': ['SOTA', 'unseen test superiority', 'GTE causal contribution', 'equal-capacity superiority'],
        'limitations': LIMITATIONS})
    print(json.dumps({'status': output['status'], 'output': str(dest), 'models': summaries}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--synthetic-only', action='store_true')
    parser.add_argument('--receipt')
    parser.add_argument('--run-tag')
    parser.add_argument('--prepared-tag')
    parser.add_argument('--tag')
    parser.add_argument('--release')
    args = parser.parse_args()
    if args.synthetic_only:
        result = synthetic_checks()
        if args.receipt: dump(HERE / local_tag(args.receipt), result)
        print(json.dumps(result)); return
    audit(args)


if __name__ == '__main__': main()
