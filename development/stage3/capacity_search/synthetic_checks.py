"""Synthetic-only checks: never call prepare/fit or decode production rows."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import argparse, copy, json, time
import numpy as np
import pandas as pd
import run_capacity_search as run


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--tag', required=True); args = parser.parse_args()
    dest = run.HERE / run.local_tag(args.tag)
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir()
    sources = run.code_sources(); cfg = run.read(run.HERE / 'protocol.json')
    run.check_parameter_sources(cfg)
    checks = {'source_parameter_equality_only_capacity_changes': True}
    frame = pd.DataFrame({'a': pd.Categorical([99, None, 4, 99, 4], categories=[4, 99, 33], ordered=True),
        'b': np.array([1., 2., np.nan, 4., 5.], dtype='float32')}, index=[7, 0, 7, 8, 1])
    contract = run.feature_contract(frame)
    values, types = run.xgb_array(frame, contract)
    np.testing.assert_array_equal(values[:, 0], [1., np.nan, 0., 1., 0.])
    np.testing.assert_array_equal(values[:, 1], frame.b.to_numpy())
    assert values.dtype == 'float32' and types == ['c', 'q']
    run.write_matrix(frame, dest / 'categories.parquet')
    decoded = run.read_matrix(dest / 'categories.parquet')
    pd.testing.assert_frame_equal(decoded, frame.reset_index(drop=True), check_exact=True)
    assert run.feature_contract(decoded) == contract
    for bad in [frame[['b', 'a']], frame.assign(a=frame.a.cat.reorder_categories([99, 4, 33]))]:
        try: run.xgb_array(bad, contract)
        except AssertionError: pass
        else: raise AssertionError('Order/category mutation accepted')
    checks.update(category_NaN_uses_missing_not_negative_code=True, category_shared_vocabulary_and_order=True,
        category_parquet_roundtrip=True, feature_order_mutation_rejected=True, noncontiguous_duplicate_indices_positional=True)
    np.testing.assert_allclose(run.rmsle(np.array([0., 2.]), np.array([-3., 1.])), np.sqrt(.5))
    checks['clipped_native_log_metric_scalar_oracle'] = True
    for phase in ('prepare', 'fit'):
        try: run.require_release(None, phase)
        except PermissionError: pass
        else: raise AssertionError('Missing root release accepted')
    checks['both_production_gates_reject_without_release'] = True
    # Native categorical XGB: noisy inverse validation target forces a patience tail.
    rng = np.random.default_rng(20261009)
    n = 256
    x = pd.DataFrame({'cat': pd.Categorical(np.arange(n) % 4, categories=range(6)),
        'x': np.linspace(-1., 1., n).astype('float32'), 'm': np.arange(n, dtype='float32') % 7})
    x.loc[[3, 6, 19], 'cat'] = np.nan; x.loc[[8, 44], 'm'] = np.nan
    target = (3 + 2 * x.x.to_numpy() + rng.normal(0, .02, n)).astype('float32')
    xcontract = run.feature_contract(x); early = np.arange(n, dtype='int64')
    toy = copy.deepcopy(cfg); toy['num_boost_round'] = 40; toy['early_stopping_rounds'] = 5
    toy['xgb_parameters'].update(max_depth=2, eta=.2, min_child_weight=2)
    toy['lgb_parameters'].update(n_estimators=40, num_leaves=7, min_child_samples=2, learning_rate=.2)
    reports = []
    for backend, inverse in [('xgb', True), ('xgb', False), ('lgb', False)]:
        candidate = {'name': f'synthetic_{backend}_{inverse}', 'backend': backend, 'capacity': 2 if backend == 'xgb' else 7}
        case = dest / candidate['name']; case.mkdir()
        case_cfg = copy.deepcopy(toy)
        if backend == 'xgb' and not inverse: case_cfg['num_boost_round'] = 4
        vy = (6 - target).astype('float32') if inverse else target.copy()
        now = time.perf_counter()
        raw, info = run.train_one(candidate, x, target, x.copy(), vy, early, xcontract, case_cfg, case, 0, now, now)
        assert len(raw) == n and np.isfinite(raw).all() and info['serialization_roundtrip_passed']
        if inverse: assert info['best_iteration_one_based'] < info['evaluated_rounds'] < 40
        if backend == 'xgb' and not inverse: assert info['hit_cap'] and info['best_iteration_one_based'] == 4
        reports.append(info)
    checks.update(xgb_toy_early_stopping_tail_not_used=True, xgb_toy_cap_last_best_used=True,
        xgb_json_load_predictions_exact=True, lightgbm_text_load_predictions_exact=True, best_iteration_metric_reconstructed=True)
    # Independent scalar metrics and deterministic global capacity tie rule.
    rows = pd.DataFrame({'building_id': [2, 2, 9, 9], 'meter': [0, 0, 1, 1], 'target_log': [0., 2., 1., 4.]})
    p = np.array([1., 2., 3., 3.]); es = np.array([True, False, False, True])
    scores = run.scored(rows, p, es)
    np.testing.assert_allclose(scores['full']['rmsle'], np.sqrt(6/4))
    np.testing.assert_allclose(scores['non_es']['rmsle'], np.sqrt(4/2))
    np.testing.assert_allclose(scores['full']['macro_building_meter_rmsle'], (np.sqrt(.5) + np.sqrt(2.5)) / 2)
    records = [{'backend': 'xgb', 'capacity': c, 'model': str(c), 'scores': {'non_es': {'rmsle': s}}}
        for c, s in [(10, .9), (8, .9000002), (6, .9000009)]]
    assert run.choose_winner(records, 'xgb')['capacity'] == 6
    checks.update(non_ES_selection_scalar=True, full_micro_and_macro_scalar=True, deterministic_simpler_capacity_tie=True)
    run.verify_hashes(sources)
    report = {'status': 'PASS_SOURCE_AND_SYNTHETIC_ONLY', 'checks': checks, 'source_sha256': sources,
        'toy_model_reports': reports, 'synthetic_models_fitted': 3, 'production_data_files_read': [],
        'energy_models_fitted': 0, 'sealed_labels_read': False, 'python': sys.executable,
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'lightgbm': run.lgb.__version__, 'xgboost': run.xgb.__version__},
        'artifact_sha256': {str(p.relative_to(dest)): run.sha(p) for p in dest.rglob('*') if p.is_file()}}
    run.dump(dest / 'codecheck.json', report)
    print(json.dumps({'status': report['status'], 'checks': len(checks), 'production_rows': 0, 'energy_fits': 0}))


if __name__ == '__main__': main()
