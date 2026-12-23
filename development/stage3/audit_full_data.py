"""Read-only independent audit and paired 2x2 development comparison after completion."""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / 'stage2'))
from audit_development import bootstrap_groups


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def score(sq):
    return float(np.sqrt(np.mean(sq)))


def run(tag):
    out = HERE / 'audits' / tag
    if out.exists():
        raise RuntimeError('Refusing to overwrite ' + str(out))
    full = HERE / 'full_data_v1'
    manifest = json.loads((full / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'completed':
        print(json.dumps({'status': 'not_ready_no_audit_written', 'run_status': manifest['status']}))
        return
    assert len(manifest['completed_models']) == 8
    for path, expected in manifest['source_sha256'].items():
        assert sha(Path(path)) == expected, path
    assert sha(full / 'dev_predictions.parquet') == manifest['predictions_sha256']
    columns = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp', 'meter_reading']
    raw = pd.read_parquet(RESEARCH / 'data_cache/dev_month07_08.parquet', columns=columns)
    assert len(raw) == 3460272 and raw.original_row_id.is_unique
    assert raw.timestamp.min() == pd.Timestamp('2016-07-01')
    assert raw.timestamp.max() == pd.Timestamp('2016-08-31 23:00')
    target = np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    exact_target = np.log1p(raw.meter_reading.to_numpy(dtype='float64'))
    ids = raw.original_row_id.to_numpy()
    baseline_dir = RESEARCH / 'experiments/meter_models_v1'
    sample_clock_dir = RESEARCH / 'stage2/weather_context/run_v1'
    for directory in (full, sample_clock_dir):
        np.testing.assert_array_equal(np.load(directory / 'early_stop_row_ids.npy'),
                                      np.load(baseline_dir / 'early_stop_row_ids.npy'))
    sample_ids = np.load(baseline_dir / 'train_row_ids.npy')
    full_ids = np.load(full / 'train_row_ids.npy')
    np.testing.assert_array_equal(full_ids, np.load(HERE / 'preparation/full_clean_train_row_ids.npy'))
    assert len(full_ids) == 9543337 and len(sample_ids) == 1156805
    assert np.isin(sample_ids, full_ids).all()
    train = pd.read_parquet(RESEARCH / 'data_cache/train_month01_06.parquet',
                            columns=['original_row_id', 'building_id', 'meter'])
    train_key = train.building_id.astype('int64') * 4 + train.meter.astype('int64')
    full_key = np.unique(train_key[train.original_row_id.isin(full_ids)])
    sample_key = np.unique(train_key[train.original_row_id.isin(sample_ids)])
    np.testing.assert_array_equal(full_key, sample_key)
    key = raw.building_id.astype('int64') * 4 + raw.meter.astype('int64')
    cold = ~key.isin(full_key).to_numpy()
    meta_columns = columns[:-1]
    expected_results = json.loads((full / 'results.json').read_text(encoding='utf-8'))
    meter_results = json.loads((full / 'meter_results.json').read_text(encoding='utf-8'))
    assert len(expected_results) == 2 and len(meter_results) == 8
    frames = [(baseline_dir, 'meter_lgb_clean'),
              (sample_clock_dir, 'meter_weather_context_standard_clock'),
              (full, 'full_meter_lgb_native'),
              (full, 'full_meter_lgb_standard_clock_context')]
    squared = {}
    model_rows = []
    lineage = []
    for directory, name in frames:
        path = directory / 'dev_predictions.parquet'
        data = pd.read_parquet(path)
        np.testing.assert_array_equal(data.original_row_id, ids)
        np.testing.assert_array_equal(data.target_log, target)
        for col in meta_columns:
            if col in data:
                np.testing.assert_array_equal(data[col], raw[col])
        pred = data[name].to_numpy(dtype='float64')
        assert np.isfinite(pred).all() and np.all(pred >= 0)
        sq = (pred - target) ** 2
        squared[name] = sq
        model_rows.append({'model': name, 'rows': len(raw), 'rmsle': score(sq),
                           'rmsle_float64_log_target': score((pred - exact_target) ** 2),
                           'macro_building_meter_rmsle': float(np.sqrt(pd.DataFrame({'key': key, 'sq': sq}).groupby('key').sq.mean()).mean())})
        if directory == full:
            expected = next(r for r in expected_results if r['model'] == name)
            assert abs(score(sq) - expected['rmsle']) < 1e-12
            for meter in range(4):
                mask = raw.meter.eq(meter).to_numpy()
                detail = next(r for r in meter_results if r['family'] == name and r['meter'] == meter)
                assert abs(score(sq[mask]) - detail['rmsle']) < 1e-12
                model_path = full / f'{name}_meter{meter}.txt'
                assert sha(model_path) == detail['model_sha256']
                part = pd.read_parquet(full / f'{name}_meter{meter}_predictions.parquet')
                np.testing.assert_array_equal(part.original_row_id, ids[mask])
                np.testing.assert_array_equal(part[name], pred[mask])
        lineage.append({'path': str(path), 'sha256': sha(path)})
    strata = {'all': np.ones(len(raw), dtype=bool), 'zero': target == 0, 'positive': target > 0,
              'known_pair': ~cold, 'cold_start': cold,
              'july': raw.timestamp.dt.month.eq(7).to_numpy(),
              'august': raw.timestamp.dt.month.eq(8).to_numpy()}
    for meter in range(4):
        strata[f'meter_{meter}'] = raw.meter.eq(meter).to_numpy()
    comparisons = [
        ('training_density_native', 'meter_lgb_clean', 'full_meter_lgb_native'),
        ('training_density_clock', 'meter_weather_context_standard_clock', 'full_meter_lgb_standard_clock_context'),
        ('weather_effect_full', 'full_meter_lgb_native', 'full_meter_lgb_standard_clock_context'),
        ('weather_effect_sample', 'meter_lgb_clean', 'meter_weather_context_standard_clock')]
    comparison_rows = []
    for effect, reference, candidate in comparisons:
        b, c = squared[reference], squared[candidate]
        row = {'effect': effect, 'reference': reference, 'candidate': candidate, 'strata': {}}
        for name, mask in strata.items():
            bs, cs = score(b[mask]), score(c[mask])
            row['strata'][name] = {'rows': int(mask.sum()), 'reference_rmsle': bs, 'candidate_rmsle': cs,
                                   'relative_improvement_pct': 100 * (1 - cs / bs),
                                   'candidate_minus_reference_sse': float(c[mask].sum() - b[mask].sum())}
        row['building_cluster_bootstrap'] = bootstrap_groups(raw.building_id.to_numpy(), b, c)
        row['site_cluster_bootstrap'] = bootstrap_groups(raw.site_id.to_numpy(), b, c)
        comparison_rows.append(row)
    interaction = (squared['full_meter_lgb_standard_clock_context'] - squared['full_meter_lgb_native']) - (
        squared['meter_weather_context_standard_clock'] - squared['meter_lgb_clean'])
    report = {'status': 'PASS', 'scope': 'Reused July-August development; one seed; selection-unadjusted descriptive comparisons.',
              'training_data': {'sample_rows': len(sample_ids), 'full_rows': len(full_ids),
                                'same_building_meter_coverage': True, 'building_meter_pairs': len(full_key)},
              'checks': {'raw_target_and_ids': True, 'per_meter_prediction_partition': True,
                         'saved_metric_recomputed': True, 'same_early_stopping_ids': True,
                         'all_frozen_source_hashes_unchanged': True, 'all_model_hashes_verified': True},
              'models': model_rows, 'comparisons': comparison_rows,
              'weather_by_training_density_mse_interaction': float(interaction.mean()),
              'interaction_interpretation': 'Negative means the weather MSE difference is more favourable with dense training. Descriptive, not a causal or novelty claim.',
              'input_predictions': lineage, 'run_manifest_sha256': sha(full / 'manifest.json'),
              'audit_script_sha256': sha(Path(__file__)),
              'bootstrap_implementation_sha256': sha(RESEARCH / 'stage2/audit_development.py')}
    out.mkdir(parents=True)
    (out / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(model_rows).to_csv(out / 'comparison.csv', index=False)
    print(json.dumps({'output': str(out), 'status': report['status'], 'models': model_rows}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True)
    args = parser.parse_args()
    run(args.tag)
