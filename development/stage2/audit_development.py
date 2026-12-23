"""Independently score COMPLETE stage2 runs against the fixed development baseline."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
BASE = RESEARCH / 'experiments/meter_models_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def rmsse(squared):
    return float(np.sqrt(np.mean(squared)))


def bootstrap_groups(code, baseline_squared, candidate_squared, seed=20261009):
    """Paired cluster resampling; descriptive on adaptively used development labels."""
    _, group = np.unique(code, return_inverse=True)
    count = np.bincount(group)
    b = np.bincount(group, weights=baseline_squared)
    c = np.bincount(group, weights=candidate_squared)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(2000):
        idx = rng.integers(0, len(count), len(count))
        # Paired RMSLE ratio cancels common sampled row count.
        values.append(100 * (1 - np.sqrt(c[idx].sum() / b[idx].sum())))
    return {'groups': len(count), 'replicates': 2000, 'relative_improvement_pct_95_interval': np.quantile(values, [.025, .975]).tolist(),
            'interpretation': 'Descriptive conditional interval on reused development data, not selection-adjusted or proof of future improvement.'}


def run(tag, require_all):
    output = HERE / 'audits' / tag
    if output.exists():
        raise RuntimeError('Refusing to overwrite audit snapshot')
    sources = [HERE/'climate_profile/run_v1', HERE/'weather_context/run_v1',
               HERE/'baselines/catboost_v1', HERE/'baselines/xgboost_v1']
    readiness = []
    for folder in sources:
        mpath = folder/'manifest.json'
        status = json.loads(mpath.read_text(encoding='utf-8'))['status'] if mpath.exists() else 'absent'
        readiness.append({'path': str(folder.relative_to(RESEARCH)), 'status': status})
    if require_all and any(r['status'] != 'completed' for r in readiness):
        print(json.dumps({'status': 'not_ready_no_audit_written', 'sources': readiness}, indent=2))
        return
    raw = pd.read_parquet(RESEARCH/'data_cache/dev_month07_08.parquet',
                          columns=['original_row_id','building_id','meter','site_id','timestamp','meter_reading','air_temperature'])
    assert len(raw) == 3460272 and raw.original_row_id.is_unique
    assert raw.timestamp.min() == pd.Timestamp('2016-07-01')
    assert raw.timestamp.max() == pd.Timestamp('2016-08-31 23:00')
    ids = raw.original_row_id.to_numpy()
    target = np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    true64 = np.log1p(raw.meter_reading.to_numpy(dtype='float64'))
    basefile = BASE/'dev_predictions.parquet'
    baseline = pd.read_parquet(basefile, columns=['original_row_id','target_log','meter_lgb_clean'])
    np.testing.assert_array_equal(ids, baseline.original_row_id)
    np.testing.assert_array_equal(target, baseline.target_log.to_numpy(dtype='float64'))
    base_p = baseline.meter_lgb_clean.to_numpy(dtype='float64')
    base_squared = (base_p-target)**2
    trainmeta = pd.read_parquet(RESEARCH/'data_cache/train_month01_06.parquet',
                               columns=['original_row_id','building_id','meter'])
    trainmeta = trainmeta.loc[trainmeta.original_row_id.isin(np.load(BASE/'train_row_ids.npy'))]
    fit_keys = trainmeta.building_id.astype('int64')*4+trainmeta.meter.astype('int64')
    keys = raw.building_id.astype('int64')*4+raw.meter.astype('int64')
    cold = ~keys.isin(fit_keys).to_numpy()
    meters = raw.meter.to_numpy()
    strata = {'zero': target==0, 'positive': target>0, 'cold_start': cold, 'known_pair': ~cold,
              'july': raw.timestamp.dt.month.eq(7).to_numpy(), 'august': raw.timestamp.dt.month.eq(8).to_numpy()}
    for m in range(4):
        strata['meter_'+str(m)] = meters==m
    records = []
    lineage = []
    for folder, ready in zip(sources, readiness):
        if ready['status'] != 'completed':
            continue
        frame = pd.read_parquet(folder/'dev_predictions.parquet')
        np.testing.assert_array_equal(ids, frame.original_row_id)
        np.testing.assert_array_equal(target, frame.target_log.to_numpy(dtype='float64'))
        np.testing.assert_array_equal(np.load(folder/'train_row_ids.npy'), np.load(BASE/'train_row_ids.npy'))
        np.testing.assert_array_equal(np.load(folder/'early_stop_row_ids.npy'), np.load(BASE/'early_stop_row_ids.npy'))
        results = json.loads((folder/'results.json').read_text(encoding='utf-8'))
        for rec in results:
            name = rec['model']
            if name not in frame:
                continue  # A reference diagnostic may be stored in the prior immutable run only.
            pred = frame[name].to_numpy(dtype='float64')
            assert np.isfinite(pred).all() and np.all(pred>=0)
            squared = (pred-target)**2
            score = rmsse(squared)
            assert abs(score-rec['rmsle']) < 1e-11, (name, score, rec['rmsle'])
            group_frame = pd.DataFrame({'building_meter': keys.to_numpy(), 'sq': squared, 'base_sq': base_squared})
            group_mean = group_frame.groupby('building_meter', sort=True).mean()
            item = {'model': name, 'rows': len(pred), 'rmsle': score,
                    'rmsle_with_float64_log_target': rmsse((pred-true64)**2),
                    'relative_gain_pct_vs_meter_lgb_clean': 100*(1-score/rmsse(base_squared)),
                    'macro_building_meter_rmsle': float(np.sqrt(group_mean.sq).mean()),
                    'macro_baseline_rmsle': float(np.sqrt(group_mean.base_sq).mean()),
                    'strata': {}, 'source': str(folder.relative_to(RESEARCH))}
            total_delta = 0.0
            for key, mask in strata.items():
                n = int(mask.sum())
                bs = rmsse(base_squared[mask]) if n else None
                cs = rmsse(squared[mask]) if n else None
                delta = float(np.sum(squared[mask])-np.sum(base_squared[mask]))
                item['strata'][key] = {'rows': n, 'baseline_rmsle': bs, 'candidate_rmsle': cs,
                                      'relative_gain_pct': 100*(1-cs/bs) if n and bs else None,
                                      'candidate_minus_baseline_sse': delta}
                if key.startswith('meter_'):
                    total_delta += delta
                    assert abs(cs-rec['by_meter'][key.split('_')[1]]) < 1e-11
            assert np.isclose(total_delta, squared.sum()-base_squared.sum(), rtol=1e-9, atol=1e-6)
            item['building_cluster_bootstrap'] = bootstrap_groups(raw.building_id.to_numpy(), base_squared, squared)
            item['site_cluster_bootstrap'] = bootstrap_groups(raw.site_id.to_numpy(), base_squared, squared)
            records.append(item)
        lineage.append({'folder': str(folder.relative_to(RESEARCH)),
                        'manifest_sha256': sha(folder/'manifest.json'),
                        'prediction_sha256': sha(folder/'dev_predictions.parquet'),
                        'results_sha256': sha(folder/'results.json')})
    output.mkdir(parents=True)
    audit = {'status': 'verified_completed_runs_only', 'all_four_runs_complete': all(r['status']=='completed' for r in readiness),
             'sources_at_audit': readiness, 'baseline_rmsle': rmsse(base_squared),
             'target_precision_max_abs_log_difference': float(np.max(np.abs(target-true64))),
             'score_scope': 'Previously exposed July-August DEVELOPMENT only; no SOTA or untouched test claim.',
             'baseline_prediction_sha256': sha(basefile), 'script_sha256': sha(Path(__file__)),
             'source_artifacts': lineage, 'models': records,
             'verification': {'exact_row_identity': True, 'exact_training_and_early_ids': True,
                              'saved_target_matches_raw': True, 'independent_float64_metric_formula': True,
                              'finite_nonnegative_log_predictions': True, 'per_meter_sse_reconciliation': True}}
    dump(output/'audit.json', audit)
    rows = [{k:v for k,v in r.items() if not isinstance(v, dict)} for r in records]
    pd.DataFrame(rows).sort_values('rmsle').to_csv(output/'comparison.csv', index=False)
    print(json.dumps({'output':str(output), 'all_four_runs_complete':audit['all_four_runs_complete'], 'models':rows},indent=2))


if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--require-all',action='store_true')
    args=ap.parse_args();run(args.tag,args.require_all)
