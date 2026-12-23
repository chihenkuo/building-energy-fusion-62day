"""Independent arithmetic and artifact checks, using Jul-Aug labels only."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2)
pa.set_io_thread_count(2)
BASE = Path(__file__).resolve().parent
RESEARCH = BASE.parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def score(y, p):
    return float(np.sqrt(np.mean((y.astype('float64') - p.astype('float64')) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', choices=['catboost_v1', 'xgboost_v1'])
    args = ap.parse_args()
    run = BASE / args.run
    manifest = read(run / 'manifest.json')
    assert manifest['status'] == 'completed'
    assert manifest['completed_meters'] == [0, 1, 2, 3]
    assert manifest['september_through_december_labels_accessed'] is False
    assert manifest['2017_labels_accessed'] is False
    assert manifest['thread_ceiling'] == 2 and manifest['gpu_use'] is False
    assert not manifest['versions']['metadata_version_mismatches']
    for key, path in [('script_sha256', BASE / 'run_baselines.py'),
                      ('protocol_sha256', BASE / 'protocol.json'),
                      ('stage2_protocol_sha256', RESEARCH / 'stage2' / 'protocol.json'),
                      ('run_screen_sha256', RESEARCH / 'experiments' / 'run_screen.py')]:
        assert sha(path) == manifest[key], (key, path)
    for item in manifest['input_files']:
        assert sha(item['path']) == item['sha256']
    for name in ['train_row_ids.npy', 'early_stop_row_ids.npy']:
        assert np.array_equal(np.load(run / name), np.load(RESEARCH / 'experiments' / 'meter_models_v1' / name))
    assert read(run / 'config_before_fit.json') == read(BASE / 'protocol.json')
    assert read(run / 'protocol_before_any_fit.json') == read(BASE / 'protocol.json')
    pred = pd.read_parquet(run / 'dev_predictions.parquet')
    source = pd.read_parquet(RESEARCH / 'data_cache' / 'dev_month07_08.parquet',
                             columns=['original_row_id', 'timestamp', 'building_id', 'site_id', 'meter', 'meter_reading'])
    assert len(pred) == len(source) == 3460272
    assert pred.original_row_id.is_unique
    assert np.array_equal(pred.original_row_id.to_numpy(), np.load(run / 'development_row_ids.npy'))
    for name in ['original_row_id', 'timestamp', 'building_id', 'site_id', 'meter']:
        assert np.array_equal(pred[name].to_numpy(), source[name].to_numpy()), name
    assert pred.timestamp.min() >= pd.Timestamp('2016-07-01')
    assert pred.timestamp.max() < pd.Timestamp('2016-09-01')
    assert not np.isin(pred.original_row_id.to_numpy(), np.load(run / 'train_row_ids.npy')).any()
    y = np.log1p(source.meter_reading.to_numpy(dtype='float32'))
    assert np.array_equal(y, pred.target_log.to_numpy())
    model = manifest['model']
    p = pred[model].to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all()
    result = read(run / 'results.json')[0]
    assert result == read(run / 'metrics.json')
    computed = {'rmsle': score(y, p), 'zero_rmsle': score(y[y == 0], p[y == 0]),
                'positive_rmsle': score(y[y > 0], p[y > 0])}
    for key, value in computed.items():
        assert abs(value - result[key]) < 1e-12, key
    assert result['n'] == len(pred) and result['all_model_roundtrips_passed']
    assert sha(run / 'dev_predictions.parquet') == result['predictions_sha256'] == manifest['predictions_sha256']
    meters = read(run / 'meter_results.json')
    assert [rec['meter'] for rec in meters] == [0, 1, 2, 3]
    computed['by_meter'] = {}
    for rec in meters:
        meter = rec['meter']
        selected = pred.meter.to_numpy() == meter
        computed['by_meter'][str(meter)] = score(y[selected], p[selected])
        assert abs(computed['by_meter'][str(meter)] - rec['rmsle']) < 1e-12
        assert abs(rec['rmsle'] - result['by_meter'][str(meter)]) < 1e-12
        piece = pd.read_parquet(run / f'dev_meter{meter}_predictions.parquet')
        assert np.array_equal(piece.original_row_id.to_numpy(), pred.original_row_id.to_numpy()[selected])
        assert np.array_equal(piece[model].to_numpy(), p[selected])
        assert np.array_equal(piece.target_log.to_numpy(), y[selected])
        assert sha(run / f'dev_meter{meter}_predictions.parquet') == rec['prediction_sha256']
        extension = 'cbm' if manifest['family'] == 'catboost' else 'json'
        assert sha(run / f'meter{meter}.{extension}') == rec['model_sha256']
        assert rec['serialized_prediction_roundtrip_passed']
        feature = read(run / f'meter{meter}_features.json')
        assert len(feature['names']) == 37
        assert not {'target', 'target_log', 'meter_reading', 'original_row_id', 'row_id', 'timestamp'}.intersection(feature['names'])
    verification = {'status': 'PASS', 'family': manifest['family'], 'rows': len(pred),
                    'checks': ['exact stage1 train and early IDs', 'all Jul-Aug rows in original order',
                               'labels independently reconstructed from allowed development cache',
                               'finite nonnegative predictions', 'disjoint train/development IDs',
                               'float64 pooled, zero, positive and per-meter arithmetic',
                               'per-meter and concatenated predictions match',
                               'model and prediction SHA256', 'pre-fit protocol and active source unchanged',
                               'all four model serialized roundtrip records passed', '37 non-label features'],
                    'recomputed': computed, 'sealed_label_files_read': False,
                    'verified_at_utc': pd.Timestamp.now(tz='UTC').isoformat()}
    output = run / 'independent_verification.json'
    output.write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(verification))


if __name__ == '__main__':
    main()
