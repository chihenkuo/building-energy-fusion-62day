"""Selector/full-refit adapters. No runner train_one reuse or outer targets.

Backends are loaded lazily after binding/data/spec checks. Mock tests inject API
doubles and never import or train LightGBM/XGBoost. There is no queue scheduler.
"""
from pathlib import Path
from dataclasses import asdict
import importlib
import json
import os
import re
import time
import numpy as np
import forward_core as core
from preparation_adapter import require_binding, verify_pins, feature_contract, SOURCE_PINS

class ResourceLimit(RuntimeError): pass

class WallBudget:
    def __init__(self, seconds, *, clock=time.perf_counter):
        core.need(isinstance(seconds, (float, int)) and np.isfinite(seconds) and seconds > 0, 'Root must bind a positive meter-fit budget')
        self.seconds, self.clock = float(seconds), clock
        self.started = clock()
    def check(self):
        if self.clock() - self.started > self.seconds: raise ResourceLimit('Meter wall-clock budget exceeded; preserve incomplete run')

def immutable_tag(parent, tag, binding):
    require_binding(binding)
    core.need(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', tag) is not None, 'New local output tag required')
    core.need(tag.upper() not in {'CON', 'PRN', 'AUX', 'NUL', *('COM'+str(i) for i in range(1,10)), *('LPT'+str(i) for i in range(1,10))}, 'Reserved Windows tag')
    path = Path(parent).resolve()/tag
    path.mkdir(parents=True, exist_ok=False)
    return path

def dump_new(path, value):
    with Path(path).open('x', encoding='utf-8') as f: json.dump(value, f, indent=2, ensure_ascii=False)

def metric(y, prediction):
    return float(np.sqrt(np.mean((np.asarray(y, dtype='float64')-np.maximum(np.asarray(prediction, dtype='float64'), 0))**2)))

def xgb_matrix(api, frame, contract, target=None):
    core.need(feature_contract(frame) == contract, 'Feature/category contract changed')
    values = np.empty(frame.shape, dtype='float32'); types = []
    for j, col in enumerate(frame):
        if col in contract['categoricals']:
            v = frame[col].cat.codes.to_numpy(dtype='float32', copy=True); v[v < 0] = np.nan; types.append('c')
        else:
            v = frame[col].to_numpy(dtype='float32', copy=True); core.need(not np.isinf(v).any(), 'Infinite numeric feature'); types.append('q')
        values[:, j] = v
    return api.DMatrix(values, label=target, feature_names=list(frame.columns), feature_types=types,
                       enable_categorical=True, missing=np.nan, nthread=2)

def _meter(role, meter, *, target):
    take = role.metadata.meter.eq(meter).to_numpy()
    x = role.features.loc[take].reset_index(drop=True)
    core.need(len(role.metadata) == len(role.features), 'Feature/metadata row alignment lost')
    if target:
        core.need(role.target_log is not None and len(role.target_log) == len(role.metadata), 'Prior target alignment lost')
        y = np.asarray(role.target_log)[take]
        core.need(np.isfinite(y).all() and (y >= 0).all(), 'Invalid native targets')
    else:
        core.need(role.target_log is None, 'Outer target must remain unavailable to adapter')
        y = None
    return x, y, role.metadata.loc[take].reset_index(drop=True)

def fit_meter(binding, prepared, family, meter, *, phase, seed, destination, source_pins,
              budget_seconds, round_choice=None, backend_api=None, verifier=verify_pins, clock=time.perf_counter):
    """Return selector RoundChoice or full-refit target-free predictions.

    destination is one NEW per-family/meter/phase/seed tag directory. Caller
    orchestrates sequential execution; this function does not spawn workers.
    """
    require_binding(binding)
    core.need(prepared.binding_sha256 == binding.release_sha256, 'Preparation belongs to another root binding')
    spec = core.estimator_spec(binding, family, prepared.origin, meter, phase=phase, seed=seed,
        splits=prepared.splits, rounds=round_choice)
    core.need(spec['parameters'].get('n_jobs', spec['parameters'].get('nthread')) == 2, 'Only CPU2 backend configuration')
    core.need(spec['parameters'].get('device', 'cpu') == 'cpu', 'GPU is forbidden')
    tx, y, trainmeta = _meter(prepared.roles['inner_fit' if phase == 'round_selector' else 'full_refit'], meter, target=True)
    core.need(feature_contract(tx) == prepared.contract and len(tx) == spec['train_rows'], 'Prepared fit contract/rows changed')
    if phase == 'round_selector':
        vx, vy, evalmeta = _meter(prepared.roles['inner_es'], meter, target=True)
        core.need(len(vx) == spec['inner_es_rows'] and len(vx) > 0, 'Wrong inner ES sample')
    else:
        vx, vy, evalmeta = _meter(prepared.roles['score_raw'], meter, target=False)
        core.need(vy is None, 'Full refit cannot receive outer labels')
    np.testing.assert_array_equal(trainmeta.original_row_id, prepared.splits['inner_fit' if phase == 'round_selector' else 'full_refit'].loc[
        lambda f: f.meter.eq(meter), 'original_row_id'])
    np.testing.assert_array_equal(evalmeta.original_row_id, prepared.splits['inner_es' if phase == 'round_selector' else 'score_raw'].loc[
        lambda f: f.meter.eq(meter), 'original_row_id'])
    core.need(feature_contract(vx) == prepared.contract, 'Evaluation public dictionary differs from fit')
    need_paths = [Path(__file__).resolve(), Path(__file__).resolve().parent/'preparation_adapter.py', Path(__file__).resolve().parent/'forward_core.py']
    research = Path(__file__).resolve().parents[2]
    for rel, expected in SOURCE_PINS.items():
        core.need(source_pins.get(str((research/rel).resolve())) == expected, 'Helper/clarification source pin missing/changed')
    core.need(bool(source_pins), 'Pinned code/input/prepared identities required')
    core.need(all(str(p) in source_pins for p in need_paths), 'Adapter/core source pins required')
    verifier(source_pins, [Path(p) for p in source_pins])
    budget = WallBudget(budget_seconds, clock=clock); budget.check()
    dest = Path(destination)
    core.need(dest.is_dir() and not any(dest.iterdir()), 'A new empty immutable tag directory is required')
    # Environment changes apply to this adapter process only; no existing job is touched.
    if backend_api is None:
        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[key] = '2'
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        backend_api = importlib.import_module('lightgbm' if spec['backend'] == 'lgb' else 'xgboost')
    api = backend_api; mock_mode = getattr(api, '_synthetic_mock', False) is True
    core.need(api.__version__ == ('4.7.0' if spec['backend'] == 'lgb' else '2.0.3'), 'Backend version differs from the selected recipe')
    dump_new(dest/'fit_spec.json', {**spec, 'root_binding_sha256': binding.release_sha256, 'adapter_implemented': True,
                                  'backend_execution_mode': 'mock_only' if mock_mode else 'real_backend'})
    curve = {}; choice = None
    try:
        if spec['backend'] == 'lgb':
            def resource_callback(env): budget.check()
            resource_callback.order = 20
            model = api.LGBMRegressor(**spec['parameters'])
            if phase == 'round_selector':
                model.fit(tx, y, eval_set=[(vx, vy)], eval_metric=lambda yt, yp: ('rmsle_clipped', metric(yt, yp), False),
                    callbacks=[resource_callback, api.early_stopping(core.PATIENCE, first_metric_only=True, verbose=False)])
                curve = model.evals_result_; history = curve['valid_0']['rmsle_clipped']
                choice = core.freeze_rounds(family, meter, prepared.origin, train_rows=len(tx), es_rows=len(vx), curve=history)
                core.need(model.best_iteration_ == choice.rounds, 'LGB reported best iteration is not the frozen earliest minimum')
                n = choice.rounds
            else:
                # No eval_set, metric callback, or early-stopping callback in a full refit.
                model.fit(tx, y, callbacks=[resource_callback]); n = spec['num_boost_round']
            budget.check(); text = model.booster_.model_to_string(num_iteration=n)
            with (dest/'model.txt').open('x', encoding='utf-8') as f: f.write(text)
            restored = api.Booster(model_str=(dest/'model.txt').read_text(encoding='utf-8'))
            core.need(restored.num_trees() == n and restored.feature_name() == prepared.contract['columns'], 'LGB saved model rounds/features differ')
            raw = np.asarray(restored.predict(vx, num_iteration=n, num_threads=2), dtype='float64')
            replay = model.predict(vx.iloc[:128], num_iteration=n, num_threads=2)
            np.testing.assert_allclose(raw[:128], replay, rtol=0, atol=1e-12)
        else:
            class BudgetCallback(api.callback.TrainingCallback):
                def after_iteration(self, model, epoch, evals_log): budget.check(); return False
            trainmatrix = xgb_matrix(api, tx, prepared.contract, y)
            evaluation = xgb_matrix(api, vx, prepared.contract, vy if phase == 'round_selector' else None)
            if phase == 'round_selector':
                model = api.train(spec['parameters'], trainmatrix, num_boost_round=core.CAP, evals=[(evaluation, 'early')],
                    custom_metric=lambda p, d: ('rmsle_clipped', metric(d.get_label(), p)), evals_result=curve, verbose_eval=False,
                    callbacks=[BudgetCallback(), api.callback.EarlyStopping(rounds=core.PATIENCE, metric_name='rmsle_clipped', data_name='early', maximize=False, save_best=True)])
                history = curve['early']['rmsle_clipped']
                choice = core.freeze_rounds(family, meter, prepared.origin, train_rows=len(tx), es_rows=len(vx), curve=history)
                core.need(int(model.best_iteration)+1 == choice.rounds, 'XGB best iteration differs from frozen first minimum')
                n = choice.rounds
            else:
                # No evals, custom metric, or early-stopping callback in a full refit.
                model = api.train(spec['parameters'], trainmatrix, num_boost_round=spec['num_boost_round'],
                    verbose_eval=False, callbacks=[BudgetCallback()]); n = spec['num_boost_round']
            budget.check(); core.need(model.num_boosted_rounds() == n, 'XGB save-best tail or fixed-round count mismatch')
            with (dest/'model.json').open('xb') as f: f.write(model.save_raw(raw_format='json'))
            restored = api.Booster(params={'nthread': 2}); restored.load_model(bytearray((dest/'model.json').read_bytes()))
            core.need(restored.num_boosted_rounds() == n and restored.feature_names == prepared.contract['columns'], 'XGB saved model rounds/features differ')
            core.need(restored.feature_types == ['c' if name in prepared.contract['categoricals'] else 'q' for name in prepared.contract['columns']], 'XGB saved categorical types differ')
            raw = np.asarray(restored.predict(evaluation, iteration_range=(0, n)), dtype='float64')
            tiny = xgb_matrix(api, vx.iloc[:128], prepared.contract)
            np.testing.assert_array_equal(raw[:128], model.predict(tiny, iteration_range=(0, n)))
        budget.check(); core.need(len(raw) == len(vx) and np.isfinite(raw).all(), 'Invalid model prediction shape/value')
        if phase == 'round_selector':
            tol = 5.1e-7 if spec['backend'] == 'xgb' else 2e-10
            core.need(abs(metric(vy, raw)-history[n-1]) <= tol, 'Saved best model does not reproduce its ES curve metric')
            dump_new(dest/'training_curve.json', curve); dump_new(dest/'frozen_rounds.json', asdict(choice))
        verifier(source_pins, [Path(p) for p in source_pins]); budget.check()
        receipt = {'status': ('MOCK_ONLY_' if mock_mode else '') + ('COMPLETED_SELECTOR' if phase == 'round_selector' else 'COMPLETED_FIXED_ROUND_REFIT'),
            'family': family, 'meter': meter, 'seed': seed, 'origin': prepared.origin, 'rounds': n,
            'train_rows': len(tx), 'prediction_rows': len(raw), 'outer_targets_available': False,
            'model_serialization_roundtrip_passed': True, 'source_pins_unchanged': True, 'cpu_threads': 2,
            'GPU_used': False, 'source_sha256': source_pins}
        receipt['real_model_fit_executed'] = not mock_mode
        dump_new(dest/'receipt.json', receipt)
        # No metric or target attachment to outer predictions; scorer remains separate.
        predictions = evalmeta.copy(); predictions['prediction_log'] = np.maximum(raw, 0).astype('float32')
        return {'choice': choice, 'predictions_without_targets': predictions, 'receipt': receipt}
    except Exception as exc:
        if not (dest/'failure.json').exists(): dump_new(dest/'failure.json', {'status': 'INCOMPLETE', 'error': repr(exc), 'no_automatic_retry': True})
        raise
