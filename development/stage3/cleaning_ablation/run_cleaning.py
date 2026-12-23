"""Prespecified legacy-cleaning ablation. No Sep-Dec or cross-year labels."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
BASE = Path(__file__).resolve().parent
RESEARCH = BASE.parents[1]
EXP = RESEARCH / 'experiments'
import argparse, contextlib, gc, hashlib, importlib.metadata, json, platform, time, traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import lightgbm as lgb
pa.set_cpu_count(2)
pa.set_io_thread_count(2)
sys.path.insert(0, str(EXP))
from run_screen import features, enrich, metrics, rmsle


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def idsha(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.writing')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temp.replace(path)


def log(text):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), text, flush=True)


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()


def versions():
    modules = {'numpy': np, 'pandas': pd, 'pyarrow': pa, 'lightgbm': lgb}
    return {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'actual_module_versions': {k: v.__version__ for k, v in modules.items()},
            'module_files': {k: v.__file__ for k, v in modules.items()},
            'distribution_versions': {k: importlib.metadata.version(k) for k in modules}}


def assert_sample(frame, cfg):
    original = np.load(EXP / 'screen_v1' / 'train_row_ids.npy')
    clean = np.load(EXP / 'meter_models_v1' / 'train_row_ids.npy')
    assert len(original) == cfg['expected_sample_rows'] and len(np.unique(original)) == len(original)
    positions = pd.Index(frame.original_row_id).get_indexer(original)
    assert (positions >= 0).all()
    selected = frame.iloc[positions].copy().reset_index(drop=True)
    assert np.array_equal(selected.original_row_id.to_numpy(), original)
    assert selected.timestamp.min() >= pd.Timestamp('2016-01-01')
    assert selected.timestamp.max() < pd.Timestamp('2016-07-01')
    bad = selected.building_id.eq(1099)
    early = selected.building_id.le(104) & selected.meter.eq(0) & selected.timestamp.lt(pd.Timestamp('2016-05-20'))
    discarded = (bad | early).to_numpy()
    assert int(discarded.sum()) == cfg['expected_removed_rows']
    assert len(clean) == cfg['expected_clean_rows']
    assert np.array_equal(original[~discarded], clean), 'Inherited cleaning does not reproduce exact clean sample'
    receipt = {'status': 'PASS', 'sample_rows': len(original), 'clean_rows': len(clean),
               'sample_ids_raw_sha256': idsha(original), 'clean_ids_raw_sha256': idsha(clean),
               'building1099': int(bad.sum()), 'early_building_le104_meter0': int(early.sum()),
               'excluded_union': int(discarded.sum()), 'exact_ids_and_order_reproduced': True}
    return selected, discarded, receipt


def preflight(cfg):
    reference = read(EXP / 'meter_models_v1' / 'manifest.json')
    assert cfg['parameters'] == reference['parameters_both_families']
    metadata = pd.read_parquet(RESEARCH / 'data_cache' / 'train_month01_06.parquet',
                               columns=['original_row_id', 'building_id', 'meter', 'timestamp'])
    sample, discarded, receipt = assert_sample(metadata, cfg)
    receipt.update(versions=versions(), no_fit_performed=True,
                   actual_module_distribution_versions_match=versions()['actual_module_versions'] == versions()['distribution_versions'])
    write(BASE / 'preflight_check.json', receipt)
    print(json.dumps(receipt))


def run(dest, family, cfg):
    started = time.perf_counter()
    reference = read(EXP / 'meter_models_v1' / 'manifest.json')
    assert cfg['parameters'] == reference['parameters_both_families']
    frozen_paths = [Path(__file__), BASE / 'implementation_config.json', BASE / 'protocol.json',
                    EXP / 'run_screen.py', EXP / 'meter_models_v1' / 'manifest.json',
                    EXP / 'screen_v1' / 'train_row_ids.npy', EXP / 'meter_models_v1' / 'train_row_ids.npy',
                    EXP / 'meter_models_v1' / 'early_stop_row_ids.npy']
    freeze = {'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(), 'before_any_fit': True,
              'files': [{'path': str(p), 'sha256': sha(p)} for p in frozen_paths]}
    write(dest / 'freeze_before_fit.json', freeze)
    write(dest / 'config_before_fit.json', cfg)
    write(dest / 'protocol_before_fit.json', read(BASE / 'protocol.json'))
    log('Load exact original 1.2m rows and reproduce clean IDs before fitting')
    full = pd.read_parquet(RESEARCH / 'data_cache' / 'train_month01_06.parquet')
    train, discarded, receipt = assert_sample(full, cfg)
    del full
    gc.collect()
    write(dest / 'sample_clean_reproduction.json', receipt)
    ids = train.original_row_id.to_numpy(dtype='int64')
    weights = np.ones(len(train), dtype='float32')
    if family == 'meter_lgb_soft_legacy': weights[discarded] = cfg['soft_excluded_weight']
    np.save(dest / 'train_row_ids.npy', ids)
    np.save(dest / 'sample_weights.npy', weights)
    weighted_rows = train[['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']].copy()
    weighted_rows['legacy_excluded'] = discarded
    weighted_rows['sample_weight'] = weights
    weighted_rows.to_parquet(dest / 'training_weights.parquet', index=False)
    support = weighted_rows.groupby(['building_id', 'meter'], observed=True).agg(
        current_training_rows=('original_row_id', 'size'), total_training_weight=('sample_weight', 'sum'),
        legacy_excluded_rows=('legacy_excluded', 'sum')).reset_index()
    support['reference_clean_training_rows'] = support.current_training_rows - support.legacy_excluded_rows
    support.to_parquet(dest / 'training_coverage.parquet', index=False)
    del weighted_rows, support
    log('Load full raw Jul-Aug development rows with original early-stop IDs')
    dev = pd.read_parquet(RESEARCH / 'data_cache' / 'dev_month07_08.parquet')
    dev_ids = dev.original_row_id.to_numpy(dtype='int64')
    assert len(dev) == cfg['expected_development_rows'] and dev.original_row_id.is_unique
    assert dev.timestamp.min() >= pd.Timestamp('2016-07-01') and dev.timestamp.max() < pd.Timestamp('2016-09-01')
    assert not np.isin(ids, dev_ids).any()
    early_ids = np.load(EXP / 'meter_models_v1' / 'early_stop_row_ids.npy')
    early = pd.Index(dev_ids).get_indexer(early_ids)
    assert len(early) == cfg['expected_early_rows'] and (early >= 0).all()
    assert np.array_equal(dev_ids[early], early_ids)
    np.save(dest / 'early_stop_row_ids.npy', early_ids)
    np.save(dest / 'development_row_ids.npy', dev_ids)
    y = np.log1p(train.meter_reading.to_numpy(dtype='float32'))
    vy = np.log1p(dev.meter_reading.to_numpy(dtype='float32'))
    assert np.isfinite(y).all() and np.isfinite(vy).all()
    manifest = {'status': 'running', 'model': family, 'versions': versions(), 'parameters': cfg['parameters'],
                'train_rows': len(train), 'development_rows': len(dev), 'early_rows': len(early),
                'train_ids_raw_sha256': idsha(ids), 'development_ids_raw_sha256': idsha(dev_ids),
                'early_ids_raw_sha256': idsha(early_ids), 'training_weight_sum': float(weights.astype('float64').sum()),
                'training_only_weights': True, 'early_stop_metric_unweighted': True, 'thread_ceiling': 2,
                'gpu_use': False, 'sealed_labels_accessed': False, 'completed_meters': [],
                'source_freeze_sha256': sha(dest / 'freeze_before_fit.json'),
                'input_sha256': {name: sha(RESEARCH / 'data_cache' / name) for name in ['train_month01_06.parquet', 'dev_month07_08.parquet']},
                'runtime_scope': cfg['runtime_scope']}
    write(dest / 'manifest.json', manifest)
    pred = np.full(len(dev), np.nan, dtype='float32')
    raw_pred = np.full(len(dev), np.nan, dtype='float32')
    records = []
    for meter in range(4):
        ti = np.flatnonzero(train.meter.to_numpy() == meter)
        vi = np.flatnonzero(dev.meter.to_numpy() == meter)
        eg = early[dev.meter.to_numpy()[early] == meter]
        el = np.searchsorted(vi, eg)
        assert np.array_equal(vi[el], eg)
        tm, vm = train.iloc[ti], dev.iloc[vi]
        fs = time.perf_counter()
        tx, vx = enrich(features(tm), tm), enrich(features(vm), vm)
        feature_seconds = time.perf_counter() - fs
        assert list(tx.columns) == list(vx.columns) and len(tx.columns) == 37
        assert not {'meter_reading', 'target_log', 'target', 'original_row_id', 'timestamp'}.intersection(tx.columns)
        cats = [c for c in tx if isinstance(tx[c].dtype, pd.CategoricalDtype)]
        for c in cats: assert np.array_equal(tx[c].cat.categories, vx[c].cat.categories)
        write(dest / f'meter{meter}_features.json', {'names': list(tx.columns), 'categorical': cats,
              'category_mapping': {c: [str(v) for v in tx[c].cat.categories] for c in cats}})
        np.save(dest / f'train_meter{meter}_row_ids.npy', ids[ti])
        np.save(dest / f'early_meter{meter}_row_ids.npy', dev_ids[eg])
        for frozen in freeze['files']: assert sha(frozen['path']) == frozen['sha256']
        def clipped_metric(y_true, y_pred):
            return 'rmsle_clipped_unweighted', rmsle(y_true, y_pred), False
        model = lgb.LGBMRegressor(**cfg['parameters'])
        log(f'FIT {family} meter={meter} train={len(ti):,} dev={len(vi):,} early={len(el):,}')
        start = time.perf_counter()
        model.fit(tx, y[ti], sample_weight=(weights[ti] if family == 'meter_lgb_soft_legacy' else None),
                  eval_set=[(vx.iloc[el], vy[eg])], eval_metric=clipped_metric,
                  callbacks=[lgb.early_stopping(cfg['early_stopping_rounds'], first_metric_only=True, verbose=False),
                             lgb.log_evaluation(200)])
        fit_seconds = time.perf_counter() - start
        mp = dest / f'meter{meter}.txt'
        mp.write_text(model.booster_.model_to_string(), encoding='utf-8')
        restored = lgb.Booster(model_str=mp.read_text(encoding='utf-8'))
        check = vx.iloc[:min(128, len(vx))]
        assert np.allclose(model.predict(check, num_threads=2), restored.predict(check, num_threads=2), rtol=0, atol=1e-12)
        start = time.perf_counter()
        raw = model.predict(vx, num_threads=2).astype('float32')
        assert np.isfinite(raw).all()
        p = np.maximum(raw, 0)
        prediction_seconds = time.perf_counter() - start
        assert np.isfinite(p).all()
        pred[vi] = p
        raw_pred[vi] = raw
        part = vm[['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']].copy()
        part['target_log'], part[family] = vy[vi], p
        part['raw_prediction_log'] = raw
        pp = dest / f'dev_meter{meter}_predictions.parquet'
        part.to_parquet(pp, index=False)
        rec = {'model': family, 'meter': meter, 'train_rows': len(ti), 'early_rows': len(el),
               'legacy_excluded_train_rows': int(discarded[ti].sum()),
               'training_weight_sum': float(weights[ti].astype('float64').sum()), **metrics(vm, vy[vi], p),
               'train_seconds': fit_seconds, 'prediction_seconds': prediction_seconds, 'feature_seconds': feature_seconds,
               'best_iteration': model.best_iteration_, 'model_sha256': sha(mp), 'prediction_sha256': sha(pp),
               'serialized_prediction_roundtrip_passed': True, 'negative_raw_predictions_clipped': int((raw < 0).sum())}
        records.append(rec)
        write(dest / 'meter_results.json', records)
        write(dest / f'meter{meter}_training_curve.json', model.evals_result_)
        manifest['completed_meters'].append(meter)
        write(dest / 'manifest.json', manifest)
        log(json.dumps(rec))
        del tm, vm, tx, vx, model, restored, part
        gc.collect()
    assert np.isfinite(pred).all() and (pred >= 0).all()
    result = {'model': family, **metrics(dev, vy, pred), 'train_seconds': sum(r['train_seconds'] for r in records),
              'prediction_seconds': sum(r['prediction_seconds'] for r in records),
              'best_iterations_by_meter': {str(r['meter']): r['best_iteration'] for r in records},
              'all_model_roundtrips_passed': True, 'evaluation_scope': 'All raw Jul-Aug reused-development rows'}
    all_pred = dev[['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']].copy()
    all_pred['target_log'], all_pred[family] = vy, pred
    all_pred['raw_prediction_log'] = raw_pred
    assert np.array_equal(pred, np.maximum(raw_pred, 0))
    all_pred.to_parquet(dest / 'dev_predictions.parquet', index=False)
    result['predictions_sha256'] = sha(dest / 'dev_predictions.parquet')
    for frozen in freeze['files']: assert sha(frozen['path']) == frozen['sha256']
    write(dest / 'results.json', [result])
    manifest.update(status='completed', end_to_end_seconds=time.perf_counter() - started,
                    predictions_sha256=result['predictions_sha256'], source_freeze_rechecked_after_fit=True,
                    all_row_clip_formula_passed=True)
    write(dest / 'manifest.json', manifest)
    log('COMPLETE ' + json.dumps(result))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--family', choices=['meter_lgb_raw', 'meter_lgb_soft_legacy'])
    args = ap.parse_args()
    cfg = read(BASE / 'implementation_config.json')
    if args.preflight:
        preflight(cfg)
        return
    if not args.family: ap.error('--family is required')
    dest = BASE / (args.family + '_v1')
    if dest.exists(): raise FileExistsError(f'Refusing existing run {dest}')
    dest.mkdir()
    with (dest / 'run.log').open('w', encoding='utf-8') as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
            try: run(dest, args.family, cfg)
            except Exception as err:
                traceback.print_exc()
                write(dest / 'failure.json', {'error': repr(err), 'when_utc': pd.Timestamp.now(tz='UTC').isoformat()})
                raise


if __name__ == '__main__':
    main()
