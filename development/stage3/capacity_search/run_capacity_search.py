"""Bounded matched-feature trees. Main has independent preparation and fit gates."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse, contextlib, gc, hashlib, json, shutil, time, traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import lightgbm as lgb
import xgboost as xgb
pa.set_cpu_count(2); pa.set_io_thread_count(2)
HERE = Path(__file__).resolve().parent
STAGE3, RESEARCH = HERE.parent, HERE.parent.parent
OLD, CACHE = STAGE3 / 'full_data_v1', RESEARCH / 'data_cache'
CAP = STAGE3 / 'extended_cap_control'
sys.path.insert(0, str(CAP))
from run_extended_cap_v2 import (sha, rawsha, dump, category_schema, read_matrix, write_matrix,
    matrix_sha, verify_hashes, verify_versions, local_tag, log, Tee, META,
    attach, make_weather_context, STANDARD_OFFSETS, rmsle, metrics)
FAMILY = 'full_meter_lgb_standard_clock_context'
NATIVE = 'full_meter_lgb_native'
CATS = ['building_id', 'meter', 'site_id', 'primary_use', 'building_meter']


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def code_sources():
    """Small code/config files only. Safe for synthetic checks without production reads."""
    paths = [Path(__file__), HERE / 'protocol.json', HERE / 'synthetic_checks.py',
        CAP / 'run_extended_cap_v2.py', CAP / 'protocol.json', STAGE3 / 'run_full_data.py',
        RESEARCH / 'stage2/weather_context/run_weather_context.py', RESEARCH / 'experiments/run_screen.py',
        RESEARCH / 'stage2/baselines/protocol.json', RESEARCH / 'stage2/environment.json',
        RESEARCH / 'stage2/requirements.lock.txt', OLD / 'manifest.json', OLD / 'meter_results.json',
        Path(lgb.engine.__file__), Path(lgb.callback.__file__), Path(lgb.sklearn.__file__),
        Path(xgb.training.__file__), Path(xgb.callback.__file__), Path(xgb.core.__file__)]
    return {str(p.resolve()): sha(p) for p in paths}


def parameters(candidate, cfg):
    backend = candidate['backend']
    params = dict(cfg[backend + '_parameters'])
    params['num_leaves' if backend == 'lgb' else 'max_depth'] = candidate['capacity']
    return params


def check_parameter_sources(cfg):
    old = read(OLD / 'manifest.json')
    expected = dict(old['parameters']); expected['n_estimators'] = 9999
    assert cfg['lgb_parameters'] == expected
    assert cfg['xgb_parameters'] == read(RESEARCH / 'stage2/baselines/protocol.json')['xgboost']
    assert old['status'] == 'completed' and old['source_hashes_unchanged']
    for c in cfg['candidates']:
        key = cfg['single_variable_changes'][c['backend']]
        assert set(k for k, v in parameters(c, cfg).items() if v != cfg[c['backend'] + '_parameters'][k]) <= {key}


def require_release(path, phase):
    if not path: raise PermissionError(f'Explicit root {phase} release required before production IO')
    path = Path(path).resolve(); release = read(path)
    assert release['status'] == f'admitted_for_capacity_search_{phase}'
    assert release['allow_actual_preparation' if phase == 'prepare' else 'allow_model_fit'] is True
    current = code_sources()
    assert release['code_sha256'] == current, 'Code changed after root release'
    check_parameter_sources(read(HERE / 'protocol.json'))
    return path, release, current


def input_sources():
    old = read(OLD / 'manifest.json')
    verify_hashes(old['source_sha256'])
    assert sha(OLD / 'dev_predictions.parquet') == old['predictions_sha256']
    result = dict(old['source_sha256'])
    paths = [OLD / k for k in ('manifest.json', 'meter_results.json', 'train_row_ids.npy',
        'dev_row_ids.npy', 'early_stop_row_ids.npy', 'dev_predictions.parquet', 'standard_clock_context.parquet')]
    for rec in read(OLD / 'meter_results.json'):
        if rec['family'] != FAMILY: continue
        p = OLD / f'{FAMILY}_meter{rec["meter"]}.txt'
        assert sha(p) == rec['model_sha256']; paths.append(p)
    result.update({str(p.resolve()): sha(p) for p in paths})
    return result


def save_arrays(dest, mapping):
    for name, arr in mapping.items(): np.save(dest / (name + '.npy'), arr, allow_pickle=False)


def prepare(dest, release_path):
    release_path, release, frozen = require_release(release_path, 'prepare')
    cfg = read(HERE / 'protocol.json'); versions = verify_versions()
    assert xgb.__version__ == read(RESEARCH / 'stage2/environment.json')['modules']['xgboost']['version']
    frozen.update(input_sources()); frozen[str(release_path)] = sha(release_path)
    dump(dest / 'freeze_before_preparation.json', frozen)
    ids = np.load(STAGE3 / 'preparation/full_clean_train_row_ids.npy', allow_pickle=False)
    early_ids = np.load(OLD / 'early_stop_row_ids.npy', allow_pickle=False)
    np.testing.assert_array_equal(ids, np.load(OLD / 'train_row_ids.npy', allow_pickle=False))
    np.testing.assert_array_equal(early_ids, np.load(RESEARCH / 'experiments/meter_models_v1/early_stop_row_ids.npy', allow_pickle=False))
    train = pd.read_parquet(CACHE / 'train_month01_06.parquet')
    bad = train.building_id.eq(1099) | (train.building_id.le(104) & train.meter.eq(0) & train.timestamp.lt(pd.Timestamp('2016-05-20')))
    train = train.loc[~bad].sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(train.original_row_id.to_numpy(), ids)
    dev = pd.read_parquet(CACHE / 'dev_month07_08.parquet')
    dev_ids = dev.original_row_id.to_numpy(dtype='int64')
    np.testing.assert_array_equal(dev_ids, np.load(OLD / 'dev_row_ids.npy', allow_pickle=False))
    assert len(train) == cfg['train_rows'] and len(dev) == cfg['dev_rows']
    assert np.all(np.diff(ids) > 0) and dev.original_row_id.is_unique and not np.isin(ids, dev_ids).any()
    assert train.timestamp.min() >= pd.Timestamp('2016-01-01') and train.timestamp.max() < pd.Timestamp('2016-07-01')
    assert dev.timestamp.min() >= pd.Timestamp('2016-07-01') and dev.timestamp.max() < pd.Timestamp('2016-09-01')
    early = np.isin(dev_ids, early_ids)
    np.testing.assert_array_equal(dev_ids[early], early_ids)
    assert early.sum() == cfg['early_rows'] and (~early).sum() == cfg['selection_rows']
    y = np.log1p(train.meter_reading.to_numpy(dtype='float32'))
    vy = np.log1p(dev.meter_reading.to_numpy(dtype='float32'))
    assert np.isfinite(y).all() and np.isfinite(vy).all() and (y >= 0).all() and (vy >= 0).all()
    original = pd.read_parquet(OLD / 'dev_predictions.parquet', columns=META + ['target_log', FAMILY, NATIVE])
    pd.testing.assert_frame_equal(original[META], dev[META], check_dtype=False)
    np.testing.assert_array_equal(original.target_log.to_numpy(), vy)
    rows = dev[META].copy(); rows['target_log'] = vy
    rows.to_parquet(dest / 'dev_rows.parquet', index=False)
    original.to_parquet(dest / 'old_clock_predictions.parquet', index=False)
    save_arrays(dest, {'train_row_ids': ids, 'dev_row_ids': dev_ids, 'early_stop_row_ids': early_ids,
        'selection_row_ids': dev_ids[~early], 'early_mask': early})
    weather = pd.read_csv(RESEARCH.parent / 'weather_train.csv', parse_dates=['timestamp'])
    weather.timestamp += pd.to_timedelta(weather.site_id.map(dict(enumerate(STANDARD_OFFSETS))), unit='h')
    context = make_weather_context(weather)
    pd.testing.assert_frame_equal(context, pd.read_parquet(OLD / 'standard_clock_context.parquet'), check_exact=True)
    context.to_parquet(dest / 'standard_clock_context.parquet', index=False)
    cap_prepared = None
    if release.get('reuse_cap_prepared'):
        cap_prepared = Path(release['reuse_cap_prepared']).resolve()
        assert cap_prepared == (CAP / 'prepared_v2').resolve()
        assert sha(cap_prepared / 'manifest.json') == release['cap_prepared_manifest_sha256']
        cm = read(cap_prepared / 'manifest.json')
        assert cm['status'] == 'completed_actual_reconstruction'
        verify_hashes(cm['source_sha256'])
        cap_files = {str((cap_prepared / k).resolve()): v for k, v in cm['artifacts_sha256'].items()}
        verify_hashes(cap_files); frozen.update(cm['source_sha256']); frozen.update(cap_files)
        frozen[str(cap_prepared / 'manifest.json')] = sha(cap_prepared / 'manifest.json')
        dump(dest / 'freeze_before_preparation.json', frozen)
    details = []
    for meter in range(4):
        verify_hashes(frozen)
        tr, va = train.meter.eq(meter).to_numpy(), dev.meter.eq(meter).to_numpy()
        ti, vi = ids[tr], dev_ids[va]; local_early = np.flatnonzero(early[va])
        save_arrays(dest, {f'train_meter{meter}_row_ids': ti, f'dev_meter{meter}_row_ids': vi,
            f'early_meter{meter}_row_ids': vi[local_early], f'early_meter{meter}_local_positions': local_early,
            f'train_meter{meter}_target_log': y[tr]})
        part = rows.loc[va].reset_index(drop=True); part.to_parquet(dest / f'dev_meter{meter}_rows.parquet', index=False)
        if meter == 1 and cap_prepared is not None:
            for name, arr in [('train_meter1_row_ids', ti), ('dev_meter1_row_ids', vi),
                ('early_meter1_local_positions', local_early), ('train_meter1_target_log', y[tr]), ('dev_target_log', vy)]:
                np.testing.assert_array_equal(np.load(cap_prepared / (name + '.npy'), allow_pickle=False), arr)
            ca = read(cap_prepared / 'actual_preflight.json')
            assert ca['status'] == 'PASS_ACTUAL_RECONSTRUCTION' and ca['weather_context_matches_original_exactly']
            matrices = []
            for split in ('train', 'dev'):
                source = cap_prepared / f'{FAMILY}_{split}_meter1_features.parquet'
                target = dest / f'{split}_meter1_features.parquet'
                shutil.copy2(source, target); shutil.copy2(source.with_suffix('.schema.json'), target.with_suffix('.schema.json'))
                x = read_matrix(target)
                assert matrix_sha(x) == ca['families'][FAMILY]['matrices'][split]['matrix_sha256']
                matrices.append(x)
            tx, vx = matrices
            del matrices
        else:
            tx, vx = attach(train.loc[tr], context, weather), attach(dev.loc[va], context, weather)
            for split, x in [('train', tx), ('dev', vx)]:
                p = dest / f'{split}_meter{meter}_features.parquet'; write_matrix(x, p)
                restored = read_matrix(p)
                pd.testing.assert_frame_equal(restored, x.reset_index(drop=True), check_exact=True)
                del restored
        expected = next(r['features'] for r in read(OLD / 'meter_results.json') if r['family'] == FAMILY and r['meter'] == meter)
        assert list(tx.columns) == list(vx.columns) == expected and len(expected) == cfg['features']
        contract = feature_contract(tx)
        validate_contract(vx, contract)
        assert set(contract['categoricals']) == set(CATS)
        dump(dest / f'meter{meter}_feature_contract.json', contract)
        assert len(tx) == len(ti) and len(vx) == len(vi)
        old_model = lgb.Booster(model_str=(OLD / f'{FAMILY}_meter{meter}.txt').read_text(encoding='utf-8'))
        replay = np.maximum(old_model.predict(vx, num_threads=2), 0).astype('float32')
        np.testing.assert_array_equal(replay, original[FAMILY].to_numpy()[va])
        details.append({'meter': meter, 'train_rows': len(ti), 'dev_rows': len(vi), 'early_rows': len(local_early),
            'train_matrix_sha256': matrix_sha(tx), 'dev_matrix_sha256': matrix_sha(vx),
            'all_original_dev_predictions_replay_exact': True, 'reused_cap_meter1': meter == 1 and cap_prepared is not None})
        log(f'PREPARED meter{meter}: {len(ti):,} train, {len(vi):,} dev; original prediction replay PASS')
        del tx, vx, old_model, replay; gc.collect()
    verify_hashes(frozen)
    dump(dest / 'actual_preflight.json', {'status': 'PASS_ALL_FOUR_METERS', 'meters': details,
        'exact_clean_train_ids': True, 'all_raw_dev_retained': True, 'early_and_selection_partition_exact': True,
        'weather_context_exact': True, 'feature_count': 67, 'new_model_fits': 0, 'sealed_labels_read': False})
    artifacts = {p.name: sha(p) for p in dest.iterdir() if p.is_file() and p.name not in ('run.log', 'manifest.json')}
    dump(dest / 'manifest.json', {'status': 'completed_preparation', 'source_sha256': frozen, 'artifacts_sha256': artifacts,
        'versions': {**versions, 'xgboost': xgb.__version__}, 'meters': details, 'new_model_fits': 0})


def feature_contract(frame):
    return {'columns': list(frame.columns), 'categoricals': {c: {'values': frame[c].cat.categories.tolist(),
        'ordered': bool(frame[c].cat.ordered)} for c in frame if isinstance(frame[c].dtype, pd.CategoricalDtype)}}


def validate_contract(frame, contract):
    assert list(frame.columns) == contract['columns'], 'Feature order changed'
    assert feature_contract(frame) == contract, 'Category vocabulary/order changed'


def xgb_array(frame, contract):
    validate_contract(frame, contract)
    values = np.empty((len(frame), len(frame.columns)), dtype='float32')
    types = []
    for j, col in enumerate(frame):
        if col in contract['categoricals']:
            v = frame[col].cat.codes.to_numpy(dtype='float32', copy=True); v[v < 0] = np.nan; types.append('c')
        else:
            v = frame[col].to_numpy(dtype='float32', copy=True); assert not np.isinf(v).any(); types.append('q')
        values[:, j] = v
    return values, types


def xgb_matrix(frame, contract, target=None):
    values, types = xgb_array(frame, contract)
    return xgb.DMatrix(values, label=target, feature_names=list(frame.columns), feature_types=types,
        enable_categorical=True, missing=np.nan, nthread=2)


def peak_working_set_bytes():
    """Whole-process high-water RSS; diagnostic, not a per-model allocation claim."""
    if os.name != 'nt': return None
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
            'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters(); counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError(ctypes.get_last_error(), 'Cannot read process memory counter')
    return int(counters.PeakWorkingSetSize)


class ResourceLimit(RuntimeError): pass


def budget_check(meter_started, family_started, queue_started, budget):
    now = time.perf_counter()
    for label, start in [('meter_fit', meter_started), ('family', family_started), ('queue', queue_started)]:
        if now - start > budget[label + '_seconds']: raise ResourceLimit(f'{label} wall-clock budget exceeded')


class XGBBudget(xgb.callback.TrainingCallback):
    def __init__(self, check): self.check = check
    def after_iteration(self, model, epoch, evals_log):
        self.check()
        if (epoch + 1) % 100 == 0: log(f'RESOURCE round={epoch + 1} process_peak_bytes={peak_working_set_bytes()}')
        return False


def train_one(candidate, tx, y, vx, vy, early, contract, cfg, dest, meter, family_started, queue_started):
    validate_contract(tx, contract); validate_contract(vx, contract)
    assert len(tx) == len(y) and len(vx) == len(vy) and len(early) > 0
    params = parameters(candidate, cfg); name, backend = candidate['name'], candidate['backend']
    started = time.perf_counter()
    check = lambda: budget_check(started, family_started, queue_started, cfg['budget'])
    check(); curve = {}
    if backend == 'lgb':
        def resource_callback(env):
            check()
            if (env.iteration + 1) % 100 == 0: log(f'RESOURCE round={env.iteration + 1} process_peak_bytes={peak_working_set_bytes()}')
        resource_callback.order = 20
        model = lgb.LGBMRegressor(**params)
        model.fit(tx, y, eval_set=[(vx.iloc[early], vy[early])],
            eval_metric=lambda yt, yp: ('rmsle_clipped', rmsle(yt, yp), False),
            callbacks=[resource_callback, lgb.early_stopping(cfg['early_stopping_rounds'], first_metric_only=True, verbose=False), lgb.log_evaluation(100)])
        curve = model.evals_result_; best = int(model.best_iteration_)
        path = dest / f'meter{meter}.txt'; path.write_text(model.booster_.model_to_string(), encoding='utf-8')
        restored = lgb.Booster(model_str=path.read_text(encoding='utf-8'))
        assert restored.num_trees() == best
        np.testing.assert_allclose(model.predict(vx.iloc[:128], num_threads=2), restored.predict(vx.iloc[:128], num_threads=2), rtol=0, atol=1e-12)
        resolved = model.booster_.params
        history = curve['valid_0']['rmsle_clipped']
        train_seconds = time.perf_counter() - started
        predict_start = time.perf_counter(); raw = restored.predict(vx, num_threads=2).astype('float64')
    else:
        a, b = xgb_matrix(tx, contract, y), xgb_matrix(vx.iloc[early], contract, vy[early])
        model = xgb.train(params, a, num_boost_round=cfg['num_boost_round'], evals=[(b, 'early')],
            custom_metric=lambda p, d: ('rmsle_clipped', rmsle(d.get_label(), p)), evals_result=curve, verbose_eval=100,
            callbacks=[XGBBudget(check), xgb.callback.EarlyStopping(rounds=cfg['early_stopping_rounds'],
                metric_name='rmsle_clipped', data_name='early', maximize=False, save_best=True)])
        best = int(model.best_iteration) + 1
        assert model.num_boosted_rounds() == best, 'Save-best must drop patience tail'
        path = dest / f'meter{meter}.json'; path.write_bytes(model.save_raw(raw_format='json'))
        restored = xgb.Booster(params={'nthread': 2}); restored.load_model(bytearray(path.read_bytes()))
        assert restored.num_boosted_rounds() == best
        small = xgb_matrix(vx.iloc[:128], contract)
        np.testing.assert_array_equal(model.predict(small, iteration_range=(0, best)), restored.predict(small, iteration_range=(0, best)))
        resolved = json.loads(model.save_config()); history = curve['early']['rmsle_clipped']
        train_seconds = time.perf_counter() - started
        del a, b, small; gc.collect()
        predict_start = time.perf_counter(); dv = xgb_matrix(vx, contract)
        raw = restored.predict(dv, iteration_range=(0, best)).astype('float64')
        del dv
    assert np.isfinite(raw).all()
    # XGBoost formats custom metric history to six decimals; LGB retains float64.
    assert abs(float(history[best - 1]) - rmsle(vy[early], raw[early])) <= (5.1e-7 if backend == 'xgb' else 2e-10)
    check()
    dump(dest / f'meter{meter}_training_curve.json', curve)
    dump(dest / f'meter{meter}_resolved_parameters.json', resolved)
    info = {'model': name, 'backend': backend, 'meter': meter, 'train_rows': len(y), 'early_rows': len(early),
        'best_iteration_one_based': best, 'evaluated_rounds': len(history), 'hit_cap': len(history) == cfg['num_boost_round'],
        'train_seconds': train_seconds, 'prediction_seconds': time.perf_counter() - predict_start,
        'process_peak_working_set_bytes': peak_working_set_bytes(),
        'model_sha256': sha(path), 'serialization_roundtrip_passed': True, 'selected_best_iteration_prediction_checked': True}
    return raw, info


def scored(rows, prediction, early):
    y = rows.target_log.to_numpy(dtype='float64'); prediction = np.asarray(prediction, dtype='float64')
    assert len(y) == len(prediction) and np.isfinite(prediction).all() and (prediction >= 0).all()
    key = rows.building_id.to_numpy(dtype='int64') * 4 + rows.meter.to_numpy()
    macro = float(np.sqrt(pd.DataFrame({'key': key, 'sq': (prediction - y) ** 2}).groupby('key').sq.mean()).mean())
    return {'full': {**metrics(rows, y, prediction), 'macro_building_meter_rmsle': macro},
        'non_es': {'n': int((~early).sum()), 'rmsle': rmsle(y[~early], prediction[~early])},
        'es': {'n': int(early.sum()), 'rmsle': rmsle(y[early], prediction[early])}}


def choose_winner(records, backend, tolerance=1e-6):
    choices = [r for r in records if r['backend'] == backend]
    minimum = min(r['scores']['non_es']['rmsle'] for r in choices)
    return min((r for r in choices if r['scores']['non_es']['rmsle'] <= minimum + tolerance), key=lambda r: (r['capacity'], r['model']))


def fit(dest, prepared, release_path):
    release_path, release, frozen = require_release(release_path, 'fit')
    cfg = read(HERE / 'protocol.json'); prepared = Path(prepared).resolve()
    assert prepared.parent == HERE.resolve(), 'Preparation must belong to this experiment'
    assert release['prior_fit_lanes_released'] is True
    assert release['prepared_manifest_sha256'] == sha(prepared / 'manifest.json')
    assert release['actual_preflight_sha256'] == sha(prepared / 'actual_preflight.json')
    pm = read(prepared / 'manifest.json')
    assert pm['status'] == 'completed_preparation' and read(prepared / 'actual_preflight.json')['status'] == 'PASS_ALL_FOUR_METERS'
    frozen.update(pm['source_sha256']); frozen.update({str(prepared / k): v for k, v in pm['artifacts_sha256'].items()})
    anchor_run = Path(release['anchor_run']).resolve()
    assert anchor_run.parent == CAP.resolve()
    assert release['anchor_manifest_sha256'] == sha(anchor_run / 'manifest.json')
    assert release['anchor_audit_passed'] is True
    audit_path = Path(release['anchor_audit_path']).resolve()
    assert sha(audit_path) == release['anchor_audit_sha256']
    am = read(anchor_run / 'manifest.json')
    assert am['status'] == 'completed' and am['source_hashes_unchanged'] and am['saved_prediction_reconstruction_passed']
    assert am['parameters'] == cfg['lgb_parameters'] and set(am['completed_refits']) == {FAMILY + '_cap9999', NATIVE + '_cap9999'}
    assert sha(anchor_run / 'dev_predictions.parquet') == am['predictions_sha256']
    frozen.update(am['source_sha256'])
    for p in [prepared / 'manifest.json', release_path, anchor_run / 'manifest.json', anchor_run / 'dev_predictions.parquet', audit_path]:
        frozen[str(p)] = sha(p)
    faithful = release.get('faithful_rank1_reference')
    if faithful:
        assert faithful['status'] == 'completed_and_audited' and faithful['audit_passed'] is True
        for key in ('predictions', 'manifest', 'audit'):
            p = Path(faithful[key + '_path']).resolve()
            assert sha(p) == faithful[key + '_sha256']
            frozen[str(p)] = faithful[key + '_sha256']
        assert read(faithful['manifest_path'])['status'] == 'completed'
    else:
        assert release.get('faithful_reference_absence_reason'), 'Bind completed faithful reference or state why comparator review is incomplete'
    verify_hashes(frozen); versions = verify_versions()
    assert xgb.__version__ == read(RESEARCH / 'stage2/environment.json')['modules']['xgboost']['version']
    dump(dest / 'freeze_before_fit.json', frozen)
    rows = pd.read_parquet(prepared / 'dev_rows.parquet')
    early = np.load(prepared / 'early_mask.npy', allow_pickle=False)
    ids = np.load(prepared / 'dev_row_ids.npy', allow_pickle=False)
    np.testing.assert_array_equal(rows.original_row_id.to_numpy(), ids)
    np.testing.assert_array_equal(ids[~early], np.load(prepared / 'selection_row_ids.npy', allow_pickle=False))
    anchor = pd.read_parquet(anchor_run / 'dev_predictions.parquet', columns=META + ['target_log', cfg['anchor'], NATIVE + '_cap9999'])
    pd.testing.assert_frame_equal(rows, anchor[META + ['target_log']], check_dtype=False)
    output = rows.copy(); output[cfg['anchor']] = anchor[cfg['anchor']].to_numpy()
    records = [{'model': cfg['anchor'], 'backend': 'lgb', 'capacity': 127, 'scores': scored(rows, output[cfg['anchor']], early)}]
    old = pd.read_parquet(prepared / 'old_clock_predictions.parquet')
    pd.testing.assert_frame_equal(rows, old[META + ['target_log']], check_dtype=False)
    references = [{'model': name, 'scores': scored(rows, old[name], early)} for name in (NATIVE, FAMILY)]
    references.extend({'model': name, 'scores': scored(rows, anchor[name], early)} for name in (NATIVE + '_cap9999', cfg['anchor']))
    if faithful:
        faithful_rows = pd.read_parquet(faithful['predictions_path'], columns=META + ['target_log', faithful['prediction_column']])
        pd.testing.assert_frame_equal(rows, faithful_rows[META + ['target_log']], check_dtype=False)
        references.append({'model': faithful['reference_name'], 'scores': scored(rows, faithful_rows[faithful['prediction_column']], early)})
        del faithful_rows
    reference = min(references, key=lambda r: (r['scores']['full']['rmsle'], r['model']))
    dump(dest / 'fixed_reference_scores.json', references)
    manifest = {'status': 'running', 'source_sha256': frozen, 'versions': {**versions, 'xgboost': xgb.__version__},
        'completed_families': [cfg['anchor']], 'new_completed_boosters': [], 'scope': cfg['scope'],
        'selection_scope': cfg['selection'], 'sealed_labels_read': False, 'automatic_promotion': False}
    dump(dest / 'manifest.json', manifest)
    queue_started = time.perf_counter()
    for candidate in cfg['candidates']:
        family_started = time.perf_counter(); directory = dest / candidate['name']; directory.mkdir()
        dump(directory / 'parameters_before_fit.json', parameters(candidate, cfg))
        guess = np.full(len(rows), np.nan, dtype='float32'); details = []
        for meter in range(4):
            verify_hashes(frozen)
            tx = read_matrix(prepared / f'train_meter{meter}_features.parquet')
            vx = read_matrix(prepared / f'dev_meter{meter}_features.parquet')
            evidence = pm['meters'][meter]
            assert matrix_sha(tx) == evidence['train_matrix_sha256'] and matrix_sha(vx) == evidence['dev_matrix_sha256']
            yy = np.load(prepared / f'train_meter{meter}_target_log.npy', allow_pickle=False)
            vi = np.flatnonzero(rows.meter.to_numpy() == meter)
            np.testing.assert_array_equal(ids[vi], np.load(prepared / f'dev_meter{meter}_row_ids.npy', allow_pickle=False))
            early_local = np.load(prepared / f'early_meter{meter}_local_positions.npy', allow_pickle=False)
            np.testing.assert_array_equal(ids[vi][early_local], np.load(prepared / f'early_meter{meter}_row_ids.npy', allow_pickle=False))
            assert np.array_equal(early_local, np.flatnonzero(early[vi]))
            contract = read(prepared / f'meter{meter}_feature_contract.json')
            log(f'FIT {candidate["name"]} meter{meter}: train={len(yy):,}, dev={len(vi):,}, CPU2')
            raw, info = train_one(candidate, tx, yy, vx, rows.target_log.to_numpy()[vi], early_local,
                contract, cfg, directory, meter, family_started, queue_started)
            guess[vi] = np.maximum(raw, 0).astype('float32')
            part = rows.iloc[vi].copy(); part['raw_prediction'] = raw; part[candidate['name']] = guess[vi]
            part.to_parquet(directory / f'dev_meter{meter}_predictions.parquet', index=False)
            info['scores'] = scored(part, guess[vi], early[vi]); details.append(info)
            dump(directory / 'meter_results.json', details)
            manifest['new_completed_boosters'].append([candidate['name'], meter]); dump(dest / 'manifest.json', manifest)
            del tx, vx, yy, raw, part; gc.collect()
        assert np.isfinite(guess).all()
        output[candidate['name']] = guess
        records.append({'model': candidate['name'], 'backend': candidate['backend'], 'capacity': candidate['capacity'], 'scores': scored(rows, guess, early)})
        family_output = rows.copy(); family_output[candidate['name']] = guess
        family_output.to_parquet(directory / 'dev_predictions.parquet', index=False)
        dump(directory / 'manifest.json', {'status': 'completed', 'candidate': candidate, 'completed_meters': [0, 1, 2, 3],
            'parameters': parameters(candidate, cfg), 'scores': records[-1]['scores'],
            'prepared_manifest_sha256': sha(prepared / 'manifest.json'),
            'predictions_sha256': sha(directory / 'dev_predictions.parquet'),
            'model_sha256': {str(r['meter']): r['model_sha256'] for r in details}})
        del family_output
        output.to_parquet(dest / 'dev_predictions.parquet', index=False)
        dump(dest / 'all_family_scores.json', records)
        manifest['completed_families'].append(candidate['name']); dump(dest / 'manifest.json', manifest)
        log(f'COMPLETE {candidate["name"]}: full={records[-1]["scores"]["full"]["rmsle"]:.9f}; non-ES={records[-1]["scores"]["non_es"]["rmsle"]:.9f}')
    assert len(records) == 6 and len(manifest['new_completed_boosters']) == 20
    winners = {backend: choose_winner(records, backend) for backend in ('lgb', 'xgb')}
    dump(dest / 'family_winners_before_secondary.json', {'winners': winners, 'weights': [0.5, 0.5],
        'source_predictions_sha256': sha(dest / 'dev_predictions.parquet'), 'rule': cfg['selection']})
    name = 'fixed_half_lgb_xgb_family_winners'
    output[name] = .5 * output[winners['lgb']['model']].to_numpy(dtype='float64') + .5 * output[winners['xgb']['model']].to_numpy(dtype='float64')
    secondary = {'model': name, 'status': 'secondary_only', 'scores': scored(rows, output[name], early)}
    records_for_gate = [*winners.values(), secondary]
    gate = []
    for rec in records_for_gate:
        score, ref = rec['scores']['full'], reference['scores']['full']
        gain = 1 - score['rmsle'] / ref['rmsle']
        macro_harm = score['macro_building_meter_rmsle'] / ref['macro_building_meter_rmsle'] - 1
        meter_harm = max(score['by_meter'][str(m)] / ref['by_meter'][str(m)] - 1 for m in range(4))
        gate.append({'model': rec['model'], 'full_relative_gain': gain, 'macro_relative_harm': macro_harm,
            'maximum_meter_relative_harm': meter_harm, 'numeric_screen_pass': gain >= .01 and macro_harm <= 0 and meter_harm <= .02,
            'promoted': False, 'status': 'ROOT_REVIEW_REQUIRED_NOT_INDEPENDENT_TEST'})
    output.to_parquet(dest / 'dev_predictions.parquet', index=False)
    dump(dest / 'secondary_result.json', secondary)
    dump(dest / 'search_decision.json', {'family_search_winners': {k: v['model'] for k, v in winners.items()},
        'full_score_ranking': [r['model'] for r in sorted(records, key=lambda r: r['scores']['full']['rmsle'])],
        'non_es_score_ranking': [r['model'] for r in sorted(records, key=lambda r: r['scores']['non_es']['rmsle'])],
        'promotion_reference': reference, 'all_fixed_references': references, 'screen_only': gate, 'automatic_promotion': False,
        'strongest_comparator_review_complete': faithful is not None,
        'faithful_reference_absence_reason': release.get('faithful_reference_absence_reason') if not faithful else None,
        'paired_outcomes_against_all_references': [{'candidate': rec['model'], 'reference': ref['model'],
            'full_relative_gain': 1 - rec['scores']['full']['rmsle'] / ref['scores']['full']['rmsle'],
            'macro_relative_harm': rec['scores']['full']['macro_building_meter_rmsle'] / ref['scores']['full']['macro_building_meter_rmsle'] - 1,
            'meter_relative_harm': {str(m): rec['scores']['full']['by_meter'][str(m)] / ref['scores']['full']['by_meter'][str(m)] - 1 for m in range(4)}}
            for rec in records + [secondary] for ref in references],
        'reused_development_not_holdout': True, 'equal_candidate_count_not_equal_compute': True})
    verify_hashes(frozen)
    manifest.update(status='completed', source_hashes_unchanged=True, predictions_sha256=sha(dest / 'dev_predictions.parquet'),
        end_to_end_fit_queue_seconds=time.perf_counter() - queue_started,
        artifacts_sha256={str(p.relative_to(dest)): sha(p) for p in dest.rglob('*') if p.is_file() and p.name not in ('run.log', 'manifest.json')})
    dump(dest / 'manifest.json', manifest)


def main():
    parser = argparse.ArgumentParser(); mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true'); mode.add_argument('--fit', action='store_true')
    parser.add_argument('--tag', required=True); parser.add_argument('--release', required=True); parser.add_argument('--prepared')
    args = parser.parse_args(); require_release(args.release, 'prepare' if args.prepare else 'fit')
    if args.fit and not args.prepared: parser.error('--fit requires --prepared')
    dest = HERE / local_tag(args.tag)
    if dest.exists(): raise FileExistsError(f'Preserving existing {dest}')
    dest.mkdir()
    with (dest / 'run.log').open('w', encoding='utf-8') as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
            try:
                if args.prepare: prepare(dest, args.release)
                else: fit(dest, args.prepared, args.release)
            except Exception as error:
                traceback.print_exc(); dump(dest / 'failure.json', {'error': repr(error), 'complete': False,
                    'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'no_partial_family_ranking': True}); raise


if __name__ == '__main__': main()
