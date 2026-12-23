"""Audit completed raw/soft ablations without any sealed target access."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
import argparse, hashlib, json
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2)
pa.set_io_thread_count(2)
BASE = Path(__file__).resolve().parent
RESEARCH = BASE.parents[1]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def score(y, p): return float(np.sqrt(np.mean((y.astype('float64') - p.astype('float64')) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('family', choices=['meter_lgb_raw', 'meter_lgb_soft_legacy'])
    args = ap.parse_args()
    run = BASE / (args.family + '_v1')
    manifest = read(run / 'manifest.json')
    assert manifest['status'] == 'completed' and manifest['completed_meters'] == [0, 1, 2, 3]
    assert manifest['sealed_labels_accessed'] is False and manifest['early_stop_metric_unweighted']
    assert manifest['source_freeze_rechecked_after_fit'] and manifest['all_row_clip_formula_passed']
    frozen = read(run / 'freeze_before_fit.json')
    assert frozen['before_any_fit'] and sha(run / 'freeze_before_fit.json') == manifest['source_freeze_sha256']
    for item in frozen['files']: assert sha(item['path']) == item['sha256']
    for name, digest in manifest['input_sha256'].items():
        assert sha(RESEARCH / 'data_cache' / name) == digest
    for name, source in [('train_row_ids.npy', 'screen_v1'), ('early_stop_row_ids.npy', 'meter_models_v1')]:
        assert np.array_equal(np.load(run / name), np.load(RESEARCH / 'experiments' / source / name))
    weights = pd.read_parquet(run / 'training_weights.parquet')
    ids = np.load(run / 'train_row_ids.npy')
    assert len(weights) == len(ids) == 1200000
    assert np.array_equal(ids, weights.original_row_id.to_numpy())
    flag = (weights.building_id.eq(1099) | (weights.building_id.le(104) & weights.meter.eq(0) &
            weights.timestamp.lt(pd.Timestamp('2016-05-20')))).to_numpy()
    assert np.array_equal(flag, weights.legacy_excluded.to_numpy()) and flag.sum() == 43195
    clean = np.load(RESEARCH / 'experiments' / 'meter_models_v1' / 'train_row_ids.npy')
    assert np.array_equal(ids[~flag], clean)
    expected = np.ones(len(ids), dtype='float32')
    if args.family == 'meter_lgb_soft_legacy': expected[flag] = 0.1
    assert np.array_equal(expected, weights.sample_weight.to_numpy())
    assert np.array_equal(expected, np.load(run / 'sample_weights.npy'))
    assert float(expected.astype('float64').sum()) == manifest['training_weight_sum']
    reference = read(RESEARCH / 'experiments' / 'meter_models_v1' / 'manifest.json')
    assert manifest['parameters'] == reference['parameters_both_families']
    pred = pd.read_parquet(run / 'dev_predictions.parquet')
    original = pd.read_parquet(RESEARCH / 'data_cache' / 'dev_month07_08.parquet',
                                columns=['original_row_id', 'timestamp', 'meter', 'site_id', 'building_id', 'meter_reading'])
    assert len(pred) == len(original) == 3460272 and pred.original_row_id.is_unique
    for col in ['original_row_id', 'timestamp', 'meter', 'site_id', 'building_id']:
        assert np.array_equal(pred[col].to_numpy(), original[col].to_numpy()), col
    assert np.array_equal(pred.original_row_id.to_numpy(), np.load(run / 'development_row_ids.npy'))
    assert not np.isin(ids, pred.original_row_id.to_numpy()).any()
    y = np.log1p(original.meter_reading.to_numpy(dtype='float32'))
    p = pred[args.family].to_numpy()
    raw = pred.raw_prediction_log.to_numpy()
    assert np.array_equal(y, pred.target_log.to_numpy())
    assert np.isfinite(p).all() and np.isfinite(raw).all() and (p >= 0).all()
    assert np.array_equal(p, np.maximum(raw, 0))
    result = read(run / 'results.json')[0]
    computed = {'rmsle': score(y, p), 'zero_rmsle': score(y[y == 0], p[y == 0]),
                'positive_rmsle': score(y[y > 0], p[y > 0])}
    for key, val in computed.items(): assert abs(val - result[key]) < 1e-12
    assert sha(run / 'dev_predictions.parquet') == result['predictions_sha256'] == manifest['predictions_sha256']
    computed['by_meter'] = {}
    for rec in read(run / 'meter_results.json'):
        meter = rec['meter']
        selected = pred.meter.to_numpy() == meter
        computed['by_meter'][str(meter)] = score(y[selected], p[selected])
        assert abs(computed['by_meter'][str(meter)] - rec['rmsle']) < 1e-12
        assert rec['rmsle'] == result['by_meter'][str(meter)]
        assert sha(run / f'meter{meter}.txt') == rec['model_sha256']
        assert sha(run / f'dev_meter{meter}_predictions.parquet') == rec['prediction_sha256']
        piece = pd.read_parquet(run / f'dev_meter{meter}_predictions.parquet')
        for col in ['original_row_id', 'target_log', args.family, 'raw_prediction_log']:
            assert np.array_equal(piece[col].to_numpy(), pred[col].to_numpy()[selected])
        assert rec['serialized_prediction_roundtrip_passed']
    report = {'status': 'PASS', 'model': args.family, 'train_rows': len(ids), 'development_rows': len(pred),
              'exact_clean_ids_reproduced': True, 'exact_training_weights_verified': True,
              'identical_baseline_parameters': True, 'all_row_clip_formula_verified': True,
              'source_model_prediction_hashes_verified': True, 'recomputed': computed,
              'sealed_label_files_read': False, 'verified_at_utc': pd.Timestamp.now(tz='UTC').isoformat()}
    (run / 'independent_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__': main()
