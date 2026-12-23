"""Post-hoc June development error localization; no fitting or final-test reads."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'stage3/forward_validation_runner/runs/run_v1'
RECEIPT = RUN / 'continuation_supervisor_v1/scoring_first_seed/scoring_receipt.json'
EXPECTED = '65f3ceebdc7e29e5d33030214a5d7edda72e150401b5262e929ac96441d5e35d'
OUT = ROOT / 'stage3/june_electricity_localization_v1'
ORIGIN = '2016-06-01'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
WEATHER = 'air_temperature_mean72'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')

def main():
    assert sha(RECEIPT) == EXPECTED
    r = json.loads(RECEIPT.read_text(encoding='utf-8-sig'))
    assert r['complete'] and r['status'] == 'PASS_SCIENTIFIC_SCORING' and all(r['checks'].values())
    prepared = RUN / 'first_seed' / ORIGIN / 'prepared'
    families = {'reference': r['reference'], 'lgb': 'full_clock_lgb255', 'xgb': 'full_clock_xgb10'}
    predictions = {name: RUN / 'first_seed' / ORIGIN / 'fits' / family / 'meter0/full_refit_20261009/predictions.parquet'
                   for name, family in families.items()}
    caches = [ROOT / 'data_cache' / x for x in ('train_month01_06.parquet', 'dev_month07_08.parquet')]
    paths = list(predictions.values()) + caches + [prepared / x for x in
        ('score_raw_metadata.parquet', 'score_raw_features.parquet', 'full_refit_metadata.parquet')]
    pins = {str(p): r['input_sha256'][str(p)] for p in paths}
    assert all(sha(p) == h for p, h in pins.items())
    OUT.mkdir(exist_ok=False)
    write('protocol_before_decode.json', {
        'scope': 'Post-hoc June electricity only; frozen primary, no model fitting or changes to selection.',
        'origin': ORIGIN, 'end_exclusive': '2016-08-02', 'meter': 0,
        'source_receipt_sha256': EXPECTED, 'input_sha256': pins, 'script_sha256': sha(__file__),
        'partitions': ['building', 'site', 'site x zero/positive x prior-site-meter 72h weather support'],
        'training_history': 'Counts and timestamps only; no training target decode.',
        'final_test_or_2017_read': False})
    print('Pinned inputs verified; June electricity diagnostic started.', flush=True)
    meta_all = pd.read_parquet(prepared / 'score_raw_metadata.parquet', columns=META)
    weather = pd.read_parquet(prepared / 'score_raw_features.parquet', columns=[WEATHER])[WEATHER]
    assert len(meta_all) == len(weather)
    meta_all[WEATHER] = weather.to_numpy()
    frame = meta_all.loc[meta_all.meter.eq(0)].sort_values('original_row_id').reset_index(drop=True)
    del meta_all, weather
    assert frame.original_row_id.is_unique and not frame[META].isna().any().any()
    assert frame.timestamp.ge(ORIGIN).all() and frame.timestamp.lt('2016-08-02').all()
    for name, path in predictions.items():
        pred = pd.read_parquet(path, columns=META + ['prediction_log']).sort_values('original_row_id').reset_index(drop=True)
        assert pred[META].equals(frame[META]) and pred.prediction_log.dtype == np.dtype('float32')
        values = pred.prediction_log.to_numpy(dtype='float64')
        assert np.isfinite(values).all() and (values >= 0).all()
        frame[name] = values
    frame['primary'] = (frame.lgb + frame.xgb) / 2
    raw = pd.concat([pd.read_parquet(p, columns=META + ['meter_reading'], filters=[
        ('timestamp', '>=', pd.Timestamp(ORIGIN)), ('timestamp', '<', pd.Timestamp('2016-08-02')), ('meter', '==', 0)
    ]) for p in caches], ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    assert raw[META].equals(frame[META]) and np.isfinite(raw.meter_reading).all() and raw.meter_reading.ge(0).all()
    frame['target_state'] = np.where(raw.meter_reading.eq(0), 'zero', 'positive')
    target = np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    del raw
    strata = {(v['system'], v['stratum']): v for v in r['strata'] if v['origin'] == ORIGIN}
    systems = {**families, 'primary': r['primary']}
    for name, family in systems.items():
        frame[name + '_residual'] = frame[name].to_numpy() - target
        frame[name + '_sse'] = frame[name + '_residual'] ** 2
        expected = strata[family, 'meter_0']
        assert len(frame) == expected['rows']
        assert np.isclose(frame[name + '_sse'].sum(), expected['squared_log_error_sum'], rtol=1e-12, atol=1e-7)
    frame['excess_sse'] = frame.primary_sse - frame.reference_sse
    frame['n'] = 1
    bounds = pd.DataFrame([x for x in r['weather_training_support']
        if x['origin'] == ORIGIN and x['variable'] == WEATHER and x['meter'] == 0]).set_index('site_id')
    lo, hi = frame.site_id.map(bounds.minimum), frame.site_id.map(bounds.maximum)
    finite = np.isfinite(frame[WEATHER])
    frame['weather_support'] = np.select([
        ~finite, lo.isna(), frame[WEATHER].lt(lo), frame[WEATHER].gt(hi)],
        ['missing', 'unassessable', 'below', 'above'], default='within')
    for state in ('missing', 'unassessable', 'below', 'above', 'within'):
        subset = frame.loc[frame.weather_support.eq(state)]
        for name, family in systems.items():
            expected = strata[family, f'weather/{WEATHER}/{state}/meter_0']
            assert len(subset) == expected['rows']
            assert np.isclose(subset[name + '_sse'].sum(), expected['squared_log_error_sum'], rtol=1e-12, atol=1e-7)
    history = pd.read_parquet(prepared / 'full_refit_metadata.parquet', columns=META, filters=[('meter', '==', 0)])
    assert history.timestamp.lt(ORIGIN).all() and history.original_row_id.is_unique
    assert not (history.building_id.le(104) & history.timestamp.lt('2016-05-20')).any()
    assert not history.building_id.eq(1099).any()
    history['last14'] = history.timestamp.ge('2016-05-18').astype('int64')
    history['last28'] = history.timestamp.ge('2016-05-04').astype('int64')
    hist = history.groupby(['building_id', 'site_id'], observed=True).agg(
        train_rows=('timestamp', 'size'), first_train=('timestamp', 'min'), last_train=('timestamp', 'max'),
        train_last14_rows=('last14', 'sum'), train_last28_rows=('last28', 'sum')).reset_index()
    del history
    sums = ['n', 'excess_sse'] + [name + '_sse' for name in systems]
    means = [name + '_residual' for name in systems]
    aggregates = {col: 'sum' for col in sums} | {col: 'mean' for col in means}
    tables = {}
    for label, keys in [('by_building', ['building_id', 'site_id']), ('by_site', ['site_id']),
                        ('site_target_weather', ['site_id', 'target_state', 'weather_support'])]:
        table = frame.groupby(keys, observed=True, dropna=False).agg(aggregates).reset_index()
        for col in sums:
            assert np.isclose(table[col].sum(), frame[col].sum(), rtol=1e-12, atol=1e-7)
        for name in systems:
            table[name + '_rmsle'] = np.sqrt(table[name + '_sse'] / table.n)
        table['relative_gain_pct'] = 100 * (1 - table.primary_rmsle / table.reference_rmsle)
        if label == 'by_building':
            table = table.merge(hist, on=['building_id', 'site_id'], how='left', validate='one_to_one')
        table = table.sort_values('excess_sse', ascending=False)
        table.to_csv(OUT / (label + '.csv'), index=False, encoding='utf-8-sig')
        tables[label] = table
    assert sha(RECEIPT) == EXPECTED and all(sha(p) == h for p, h in pins.items())
    top = tables['by_building'].copy()
    for col in ('first_train', 'last_train'):
        top[col] = top[col].astype(str)
    summary = {
        'status': 'PASS_POSTHOC_JUNE_ELECTRICITY_LOCALIZATION', 'rows': len(frame),
        'source_receipt_sha256': EXPECTED, 'script_sha256': sha(__file__),
        'all_four_system_meter_sse_replayed': True, 'all_weather_partition_counts_and_sse_replayed': True,
        'all_three_groupings_counts_and_sse_conserved': True, 'input_hashes_unchanged': True,
        'total_excess_sse': float(frame.excess_sse.sum()),
        'by_site': json.loads(tables['by_site'].to_json(orient='records', double_precision=15)),
        'top10_buildings_by_excess_sse': json.loads(top.head(10).to_json(orient='records', double_precision=15)),
        'model_fits': 0, 'final_test_or_2017_read': False,
        'limitations': ['Post-hoc development localization, not a causal mechanism test or independent validation.',
            'Ranked buildings are retrospective diagnostics, never a new evaluation inclusion/exclusion rule.',
            'Weather bounds are prior observed site-meter bounds and do not prove a physical threshold.',
            'Training coverage may coincide with other site characteristics; this does not isolate its effect.',
            'No routing weights, primary identity, frozen protocols, or external experiment were changed.']}
    write('summary.json', summary)
    print(json.dumps({'status': summary['status'], 'rows': len(frame), 'by_site': summary['by_site']}, ensure_ascii=False))

if __name__ == '__main__':
    main()
