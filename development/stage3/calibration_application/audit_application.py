"""Score all three pre-frozen corrections and independently reconstruct their algebra."""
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
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH / 'stage2'))
from audit_development import bootstrap_groups
BASE = 'full_meter_lgb_native'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def score(squared):
    return float(np.sqrt(np.mean(squared)))


def reconstruct_lookup(state, frame):
    """Scalar group formula, without importing the implementation being audited."""
    p = state['parameters']
    c1, meter, site, building = {}, {}, {}, {}
    for key, row in state['support_meter'].items():
        c1[key] = row['residual_sum'] / (row['rows'] + p['meter_prior'])
        meter[key] = row['weighted_residual_sum'] / (row['sum_weights'] + p['meter_prior'])
    for key, row in state['support_site_meter'].items():
        site[key] = (row['weighted_residual_sum'] + p['site_prior'] * meter[str(row['parent_meter'])]) / (row['sum_weights'] + p['site_prior'])
    for key, row in state['support_building_meter'].items():
        building[key] = (row['weighted_residual_sum'] + p['building_prior'] * site[str(row['parent_site_meter'])]) / (row['sum_weights'] + p['building_prior'])
    for new, saved_name in ((c1, 'c1_meter'), (meter, 'c2_meter'), (site, 'c2_site_meter'), (building, 'c2_building_meter')):
        assert set(new) == set(state[saved_name])
        np.testing.assert_allclose(list(new.values()), [state[saved_name][k] for k in new], rtol=0, atol=1e-12)
    month = {}
    for row in state['origin_means']:
        month.setdefault(str(row['building_meter']), []).append(row['mean_residual'])
    stability = {}
    for key, values in month.items():
        means = np.asarray(values, dtype='float64')
        same = np.all(means > 0) or np.all(means < 0)
        stability[key] = float(abs(means.mean()) / (abs(means.mean()) + means.std(ddof=0) + p['stability_epsilon'])) if len(means) >= p['minimum_origins'] and same else 0.
        assert abs(stability[key] - state['stability'][key]['factor']) < 1e-12
    lookups = []
    for b, m, s in frame[['building_id', 'meter', 'site_id']].drop_duplicates().itertuples(index=False, name=None):
        bk, mk, sk = str(int(b) * 4 + int(m)), str(int(m)), str(int(s) * 4 + int(m))
        first = float(np.clip(c1.get(mk, 0.), -p['cap_log'], p['cap_log']))
        second = float(np.clip(building.get(bk, site.get(sk, meter.get(mk, 0.))), -p['cap_log'], p['cap_log']))
        third = second * stability.get(bk, 0.)
        lookups.append((b, m, s, first, second, third))
    table = pd.DataFrame(lookups, columns=['building_id', 'meter', 'site_id', 'C1', 'C2', 'C3'])
    return frame[['building_id', 'meter', 'site_id']].merge(table, how='left', on=['building_id', 'meter', 'site_id'], validate='many_to_one', sort=False)


def run(application, tag):
    out = HERE / tag
    if out.exists():
        raise RuntimeError('Refusing to overwrite ' + str(out))
    freeze_dir = RESEARCH / 'stage3/calibration/run_v1/july_frozen'
    freeze = json.loads((freeze_dir / 'freeze.json').read_text(encoding='utf-8'))
    assert sha(freeze_dir / 'state.json') == freeze['state_sha256']
    state = json.loads((freeze_dir / 'state.json').read_text(encoding='utf-8'))
    assert state['asof'] == '2016-07-01T00:00:00'
    assert state['fit_timestamp_max'] < state['asof']
    assert state['fit_origins'] == [4, 5, 6]
    path = application / 'predictions_without_targets.parquet'
    manifest = json.loads((application / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['base_column'] == BASE
    assert manifest['july_state_sha256'] == freeze['state_sha256']
    assert manifest['july_freeze_sha256'] == sha(freeze_dir / 'freeze.json')
    assert manifest['target_columns_decoded'] == []
    assert sha(path) == manifest['predictions_sha256']
    data = pd.read_parquet(path)
    assert 'target_log' not in data and 'meter_reading' not in data
    raw = pd.read_parquet(RESEARCH / 'data_cache/dev_month07_08.parquet', columns=META + ['meter_reading'])
    assert len(raw) == len(data) == 3460272 and data.original_row_id.is_unique
    for col in META:
        np.testing.assert_array_equal(data[col], raw[col])
    y = np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    base = data[BASE].to_numpy(dtype='float64')
    original = pd.read_parquet(HERE / 'native_projection_v1/predictions_without_targets.parquet', columns=['original_row_id', BASE])
    np.testing.assert_array_equal(data.original_row_id, original.original_row_id)
    np.testing.assert_array_equal(base, original[BASE])
    delta = reconstruct_lookup(state, data)
    train = pd.read_parquet(RESEARCH / 'data_cache/train_month01_06.parquet', columns=['original_row_id', 'building_id', 'meter'])
    train = train.loc[train.original_row_id.isin(np.load(RESEARCH / 'stage3/preparation/full_clean_train_row_ids.npy'))]
    fit_keys = np.unique(train.building_id.astype('int64') * 4 + train.meter.astype('int64'))
    keys = raw.building_id.astype('int64') * 4 + raw.meter.astype('int64')
    cold = ~keys.isin(fit_keys).to_numpy()
    strata = {'all': np.ones(len(raw), dtype=bool), 'zero': y == 0, 'positive': y > 0,
              'known_pair': ~cold, 'cold_start': cold, 'july': raw.timestamp.dt.month.eq(7).to_numpy(),
              'august': raw.timestamp.dt.month.eq(8).to_numpy()}
    for m in range(4):
        strata[f'meter_{m}'] = raw.meter.eq(m).to_numpy()
    bsq = (base - y) ** 2
    baseline_macro = float(np.sqrt(pd.DataFrame({'key': keys, 'sq': bsq}).groupby('key').sq.mean()).mean())
    rows = []
    for name in ('C1', 'C2', 'C3'):
        pred = data[name].to_numpy(dtype='float64')
        np.testing.assert_allclose(data['correction_' + name], delta[name], rtol=0, atol=1e-12)
        np.testing.assert_allclose(pred, np.maximum(base + delta[name], 0.), rtol=0, atol=1e-12)
        np.testing.assert_allclose(data['actual_change_' + name], pred - base, rtol=0, atol=1e-12)
        assert np.isfinite(pred).all() and np.all(pred >= 0)
        sq = (pred - y) ** 2
        item = {'model': name, 'rmsle': score(sq), 'relative_improvement_pct': 100 * (1 - score(sq) / score(bsq)),
                'macro_building_meter_rmsle': float(np.sqrt(pd.DataFrame({'key': keys, 'sq': sq}).groupby('key').sq.mean()).mean()),
                'nonzero_correction_rows': int(np.count_nonzero(delta[name])), 'strata': {}}
        for group, mask in strata.items():
            item['strata'][group] = {'rows': int(mask.sum()), 'baseline_rmsle': score(bsq[mask]), 'rmsle': score(sq[mask]),
                                     'relative_improvement_pct': 100 * (1 - score(sq[mask]) / score(bsq[mask])),
                                     'candidate_minus_baseline_sse': float(sq[mask].sum() - bsq[mask].sum())}
        item['building_cluster_bootstrap'] = bootstrap_groups(raw.building_id.to_numpy(), bsq, sq)
        item['site_cluster_bootstrap'] = bootstrap_groups(raw.site_id.to_numpy(), bsq, sq)
        rows.append(item)
    report = {'status': 'PASS', 'scope': 'Reused July-August development, no method selection at application; three pre-fixed candidates all reported. Not untouched testing.',
              'baseline_rmsle': score(bsq), 'baseline_macro_rmsle': baseline_macro, 'models': rows,
              'checks': {'raw_target_and_row_identity': True, 'independent_correction_formulas': True,
                         'full_clip_formula': True, 'unchanged_base_predictions': True, 'frozen_state_hash': True},
              'transfer_warning': freeze['transfer_warning'], 'freeze_sha256': sha(freeze_dir / 'freeze.json'),
              'application_manifest_sha256': sha(application / 'manifest.json'), 'prediction_sha256': sha(path),
              'script_sha256': sha(Path(__file__)), 'score_rows': len(raw)}
    out.mkdir(parents=True)
    (out / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    table = [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows]
    pd.DataFrame(table).to_csv(out / 'comparison.csv', index=False)
    print(json.dumps({'status': 'PASS', 'baseline': score(bsq), 'models': table, 'output': str(out)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--application', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    args = parser.parse_args()
    run(args.application, args.tag)
