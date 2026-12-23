"""Paired descriptive comparison on the common reused Jul-Aug development block."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
import hashlib, json
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2)
pa.set_io_thread_count(2)
BASE = Path(__file__).resolve().parent
RESEARCH = BASE.parents[1]
sys.path.insert(0, str(RESEARCH / 'stage2'))
from audit_development import bootstrap_groups


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def rms(squared): return float(np.sqrt(np.mean(squared)))


def main():
    output = BASE / 'comparison_v1'
    if output.exists(): raise RuntimeError('Refusing to overwrite a comparison snapshot')
    folders = {'meter_lgb_clean': RESEARCH / 'experiments' / 'meter_models_v1',
               'meter_lgb_raw': BASE / 'meter_lgb_raw_v1',
               'meter_lgb_soft_legacy': BASE / 'meter_lgb_soft_legacy_v1'}
    for model, folder in folders.items():
        assert read(folder / 'manifest.json')['status'] == 'completed'
        if model != 'meter_lgb_clean': assert read(folder / 'independent_verification.json')['status'] == 'PASS'
    raw = pd.read_parquet(RESEARCH / 'data_cache' / 'dev_month07_08.parquet',
        columns=['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp', 'meter_reading'])
    ids = raw.original_row_id.to_numpy()
    assert len(ids) == 3460272 and raw.original_row_id.is_unique
    y = np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    pred, errors, lineage = {}, {}, []
    for model, folder in folders.items():
        frame = pd.read_parquet(folder / 'dev_predictions.parquet', columns=['original_row_id', 'target_log', model])
        assert np.array_equal(ids, frame.original_row_id.to_numpy())
        assert np.array_equal(y, frame.target_log.to_numpy(dtype='float64'))
        pred[model] = frame[model].to_numpy(dtype='float64')
        errors[model] = (pred[model] - y) ** 2
        saved = next(r for r in read(folder / 'results.json') if r['model'] == model)
        assert abs(rms(errors[model]) - saved['rmsle']) < 1e-12
        lineage.append({'model': model, 'path': str(folder), 'predictions_sha256': sha(folder / 'dev_predictions.parquet'),
                        'results_sha256': sha(folder / 'results.json')})
    weights = pd.read_parquet(folders['meter_lgb_raw'] / 'training_weights.parquet')
    clean_ids = np.load(folders['meter_lgb_clean'] / 'train_row_ids.npy')
    fit_key = weights.building_id.to_numpy(dtype='int64') * 4 + weights.meter.to_numpy(dtype='int64')
    clean_mask = ~weights.legacy_excluded.to_numpy()
    assert np.array_equal(weights.original_row_id.to_numpy()[clean_mask], clean_ids)
    keys = raw.building_id.to_numpy(dtype='int64') * 4 + raw.meter.to_numpy(dtype='int64')
    cold = ~np.isin(keys, np.unique(fit_key[clean_mask]))
    bm = raw.building_id.eq(1099).to_numpy()
    early_cohort = (raw.building_id.le(104) & raw.meter.eq(0)).to_numpy()
    rest = ~(bm | early_cohort)
    assert not (bm & early_cohort).any()
    strata = {'zero': y == 0, 'positive': y > 0, 'legacy_building1099': bm,
              'legacy_early_electricity_cohort': early_cohort, 'legacy_rest': rest,
              'reference_clean_fit_known': ~cold, 'reference_clean_fit_cold': cold}
    for meter in range(4): strata[f'meter_{meter}'] = raw.meter.to_numpy() == meter
    base_error = errors['meter_lgb_clean']
    base_score = rms(base_error)
    records, flat, strata_rows = [], [], []
    for model in folders:
        sq = errors[model]
        group_mse = pd.Series(sq).groupby(keys).mean()
        record = {'model': model, 'rows': len(ids), 'rmsle': rms(sq),
                  'relative_gain_pct_vs_clean': 100 * (1 - rms(sq) / base_score),
                  'macro_building_meter_rmsle': float(np.sqrt(group_mse).mean()),
                  'building_meter_groups': len(group_mse), 'strata': {}}
        row = {k: v for k, v in record.items() if k != 'strata'}
        for name, mask in strata.items():
            count = int(mask.sum())
            bs = rms(base_error[mask]) if count else None
            cs = rms(sq[mask]) if count else None
            item = {'rows': count, 'rmsle': cs, 'clean_rmsle': bs,
                    'relative_gain_pct_vs_clean': 100 * (1 - cs / bs) if count and bs else None,
                    'sse_delta_vs_clean': float(sq[mask].sum() - base_error[mask].sum())}
            record['strata'][name] = item
            row[name + '_rmsle'] = cs
            strata_rows.append({'model': model, 'stratum': name, **item})
        count = float(sum(record['strata'][f'meter_{m}']['sse_delta_vs_clean'] for m in range(4)))
        assert np.isclose(count, sq.sum() - base_error.sum(), rtol=1e-9, atol=1e-6)
        records.append(record)
        flat.append(row)
    pairwise = []
    for baseline, candidate in [('meter_lgb_clean', 'meter_lgb_raw'),
                                ('meter_lgb_clean', 'meter_lgb_soft_legacy'),
                                ('meter_lgb_raw', 'meter_lgb_soft_legacy')]:
        pairwise.append({'baseline': baseline, 'candidate': candidate,
                         'relative_gain_pct': 100 * (1 - rms(errors[candidate]) / rms(errors[baseline])),
                         'building_cluster_bootstrap': bootstrap_groups(raw.building_id.to_numpy(), errors[baseline], errors[candidate]),
                         'site_cluster_bootstrap': bootstrap_groups(raw.site_id.to_numpy(), errors[baseline], errors[candidate])})
    for pair in pairwise:
        if pair['baseline'] != 'meter_lgb_clean': continue
        row = next(r for r in flat if r['model'] == pair['candidate'])
        for group in ['building', 'site']:
            lo, hi = pair[group + '_cluster_bootstrap']['relative_improvement_pct_95_interval']
            row[group + '_descriptive_gain_pct_ci_low'] = lo
            row[group + '_descriptive_gain_pct_ci_high'] = hi
    controls = {}
    for meter in [1, 3]:
        tm = weights.meter.to_numpy() == meter
        vm = raw.meter.to_numpy() == meter
        assert not weights.legacy_excluded.to_numpy()[tm].any()
        controls[str(meter)] = {'same_training_rows': int(tm.sum()), 'legacy_excluded_training_rows': 0,
                               'development_rows': int(vm.sum()), 'candidates': {}}
        for candidate in ['meter_lgb_raw', 'meter_lgb_soft_legacy']:
            d = pred[candidate][vm] - pred['meter_lgb_clean'][vm]
            controls[str(meter)]['candidates'][candidate] = {'predictions_exactly_equal': bool(np.array_equal(d, np.zeros_like(d))),
                                                           'max_absolute_prediction_difference': float(np.abs(d).max())}
    all_controls_equal = all(c['predictions_exactly_equal'] for value in controls.values() for c in value['candidates'].values())
    candidates = [r for r in records if r['model'] != 'meter_lgb_clean']
    best = min(candidates, key=lambda r: r['rmsle'])
    eligible = best['rmsle'] < base_score and all_controls_equal
    worsened = {r['model']: [k for k, v in r['strata'].items() if v['rows'] and v['relative_gain_pct_vs_clean'] < -1e-10] for r in candidates}
    decision = {'recommendation': 'bounded_multi_origin_three_seed_followup_only' if eligible else 'do_not_promote_cleaning_change',
                'candidate_for_followup': best['model'] if eligible else None,
                'best_new_arm': best['model'], 'all_row_improvement_vs_clean': best['rmsle'] < base_score,
                'same_data_controls_passed': all_controls_equal, 'worsened_strata': worsened,
                'reason': ('Best arm improves pooled development score; subgroup tradeoffs and reused-development uncertainty still require matched multi-origin/three-seed evidence.'
                           if eligible else 'No new arm improves pooled development RMSLE, or the same-data controls do not match; retain the clean reference.'),
                'automatic_promotion': False, 'final_test_unlock': False,
                'novel_algorithm_claim': False, 'fault_labels_established': False}
    training_budget = {}
    for model, folder in folders.items():
        use = clean_mask if model == 'meter_lgb_clean' else np.ones(len(weights), dtype=bool)
        w = np.ones(len(weights), dtype='float64') if model != 'meter_lgb_soft_legacy' else np.load(folder / 'sample_weights.npy').astype('float64')
        training_budget[model] = {'rows': int(use.sum()), 'weight_sum': float(w[use].sum()), 'by_meter': {}}
        for meter in range(4):
            selected = use & (weights.meter.to_numpy() == meter)
            training_budget[model]['by_meter'][str(meter)] = {'rows': int(selected.sum()), 'weight_sum': float(w[selected].sum())}
    report = {'status': 'completed_paired_development_comparison', 'rows': len(ids), 'models': records,
              'pairwise': pairwise, 'same_data_controls': controls, 'decision': decision,
              'training_budget': training_budget,
              'training_coverage': {'clean_training_rows': int(clean_mask.sum()), 'raw_soft_training_rows': len(weights),
                   'clean_building_meter_pairs': int(len(np.unique(fit_key[clean_mask]))),
                   'raw_soft_building_meter_pairs': int(len(np.unique(fit_key))),
                   'known_development_rows_using_clean_reference': int((~cold).sum()),
                   'cold_development_rows_using_clean_reference': int(cold.sum()),
                   'cold_development_rows_using_raw_support_diagnostic_only': int((~np.isin(keys, np.unique(fit_key))).sum())},
              'strata_definitions': {'legacy_building1099': 'building_id == 1099',
                   'legacy_early_electricity_cohort': 'building_id <= 104 and meter == 0; history-related cohort, no May-20 cutoff in the Jul-Aug scoring block',
                   'legacy_rest': 'Complement of the preceding two mutually exclusive cohorts',
                   'reference_clean_fit_cold': 'No building-meter pair in the exact 1156805 clean sample; same definition for all arms',
                   'legacy_exact_timestamp_predicate_evaluation_rows': int((bm | (early_cohort & (raw.timestamp.to_numpy() < np.datetime64('2016-05-20')))).sum())},
              'interpretation': 'All metrics and 2000-replicate paired building/site intervals describe reused Jul-Aug development, not untouched-test proof, physical fault diagnosis, or novelty.',
              'source_artifacts': lineage, 'bootstrap_source_sha256': sha(RESEARCH / 'stage2' / 'audit_development.py'),
              'script_sha256': sha(Path(__file__)), 'sealed_labels_read': False}
    output.mkdir()
    (output / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'decision.json').write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(flat).to_csv(output / 'comparison.csv', index=False)
    pd.DataFrame(strata_rows).to_csv(output / 'strata.csv', index=False)
    print(json.dumps({'output': str(output), 'scores': [{k: r[k] for k in ['model', 'rmsle', 'macro_building_meter_rmsle', 'relative_gain_pct_vs_clean']} for r in records], 'pairwise': pairwise, 'decision': decision}, indent=2))


if __name__ == '__main__': main()
