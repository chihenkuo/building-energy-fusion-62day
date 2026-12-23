"""New validation-policy control; never represented as the original bound run.

Only pure backend utilities and the earliest-minimum rule are reused. The caller
authenticates the original prepared rows and recipes, then separately authorizes
this control. No raw-data reader, outer-target loader, or scheduler is present.
"""
import copy
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FORWARD = HERE.parent / 'forward_validation_runner'
sys.path.insert(0, str(FORWARD))
import forward_core as core
import preparation_adapter as prep
from estimator_adapter import WallBudget, metric, xgb_matrix
from eligibility import ARMS, ORIGINS, validation_mask

FAMILIES = ('full_clock_lgb255', 'full_clock_xgb10')
SEED = 20261009


def dump(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def row_hash(values):
    return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()


def meter_role(prepared, name):
    role = prepared.roles[name]
    core.need(len(role.features) == len(role.metadata), 'Feature/metadata rows differ')
    np.testing.assert_array_equal(role.metadata.original_row_id, prepared.splits[name].original_row_id)
    take = role.metadata.meter.eq(0).to_numpy()
    x = role.features.loc[take].reset_index(drop=True)
    meta = role.metadata.loc[take].reset_index(drop=True)
    core.need(len(x) > 0 and prep.feature_contract(x) == prepared.contract, 'Feature contract differs or empty meter')
    if name == 'score_raw':
        core.need(role.target_log is None, 'Outer labels are forbidden')
        y = None
    else:
        values = np.asarray(role.target_log)
        core.need(values.shape == (len(role.metadata),) and values.dtype == np.dtype('float32'), 'Wrong prior-target representation')
        y = values[take]
        core.need(np.isfinite(y).all() and (y >= 0).all(), 'Invalid prior labels')
    return x, y, meta


def fit_control(*, prepared, family, arm, phase, original_spec, expected_roster,
                destination, source_pins, selection=None, backend_api=None,
                budget_seconds=5400, verifier=prep.verify_pins, clock=time.perf_counter):
    core.need(family in FAMILIES and arm in ARMS and prepared.origin in ORIGINS, 'Undeclared control')
    core.need(phase in ('round_selector', 'full_refit'), 'Unknown phase')
    core.need(len(prepared.contract['columns']) == 67, 'Requires original 67 features')
    core.need(original_spec['family'] == family and original_spec['meter'] == 0 and
              original_spec['origin'] == prepared.origin and original_spec['phase'] == phase, 'Wrong original recipe')
    backend = 'lgb' if family == FAMILIES[0] else 'xgb'
    core.need(original_spec['backend'] == backend, 'Wrong backend')
    params = copy.deepcopy(original_spec['parameters'])
    core.need(params.get('n_jobs', params.get('nthread')) == 2 and params.get('device', 'cpu') == 'cpu', 'CPU2 required')
    core.need(params.get('random_state', params.get('seed')) == SEED, 'Only declared seed')
    core.need(bool(source_pins) and str(Path(__file__).resolve()) in source_pins, 'Pinned control source required')
    verifier(source_pins, [Path(p) for p in source_pins])
    tx, y, trainmeta = meter_role(prepared, 'inner_fit' if phase == 'round_selector' else 'full_refit')
    vx, vy, evalmeta = meter_role(prepared, 'inner_es' if phase == 'round_selector' else 'score_raw')
    core.need(len(tx) == original_spec['train_rows'], 'Original training rows changed')
    core.need(expected_roster['origin'] == prepared.origin and expected_roster['arm'] == arm, 'Wrong roster identity')
    if phase == 'round_selector':
        core.need(selection is None and original_spec['num_boost_round'] == core.CAP and
                  original_spec['early_stopping_rounds'] == core.PATIENCE, 'Selector recipe changed')
        core.need(len(vx) == original_spec['inner_es_rows'] == expected_roster['original_rows'], 'Raw ES population changed')
        take = validation_mask(trainmeta, evalmeta, prepared.origin, arm)
        core.need(int(take.sum()) == expected_roster['selected_rows'] and
                  row_hash(evalmeta.loc[take, 'original_row_id']) == expected_roster['selected_ids_sha256'], 'Eligibility differs from metadata preflight')
        vx, vy, evalmeta = vx.loc[take].reset_index(drop=True), vy[take], evalmeta.loc[take].reset_index(drop=True)
        n = None
    else:
        core.need(vy is None and selection is not None, 'Refit requires frozen selector and no outer labels')
        core.need(all(selection[k] == v for k, v in {'family':family, 'arm':arm, 'origin':prepared.origin}.items()), 'Wrong selector identity')
        n = selection['rounds']
        core.need(type(n) is int and 1 <= n <= core.CAP and original_spec['num_boost_round'] == n, 'Wrong fixed round count')
        core.need(selection['selected_ids_sha256'] == expected_roster['selected_ids_sha256'], 'Selector roster changed')
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    budget = WallBudget(budget_seconds, clock=clock)
    started = clock()
    if backend_api is None:
        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ[key] = '2'
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        backend_api = importlib.import_module('lightgbm' if backend == 'lgb' else 'xgboost')
    api = backend_api
    mock = getattr(api, '_synthetic_mock', False) is True
    core.need(api.__version__ == ('4.7.0' if backend == 'lgb' else '2.0.3'), 'Backend version differs')
    dump(dest/'fit_spec.json', {'control':'validation_support_control', 'arm':arm, 'original_recipe':original_spec,
         'original_binding_used_only_for_comparability':True, 'eligibility':expected_roster,
         'actual_train_rows':len(tx), 'actual_prediction_rows':len(vx), 'phase':phase,
         'backend_execution_mode':'mock_only' if mock else 'real_backend'})
    curve = {}
    try:
        if backend == 'lgb':
            def resource_callback(env): budget.check()
            resource_callback.order = 20
            model = api.LGBMRegressor(**params)
            if phase == 'round_selector':
                model.fit(tx, y, eval_set=[(vx, vy)], eval_metric=lambda a,b: ('rmsle_clipped',metric(a,b),False),
                          callbacks=[resource_callback, api.early_stopping(core.PATIENCE, first_metric_only=True, verbose=False)])
                curve = model.evals_result_
                history = curve['valid_0']['rmsle_clipped']
                choice = core.freeze_rounds(family, 0, prepared.origin, train_rows=len(tx), es_rows=len(vx), curve=history)
                n = choice.rounds
                core.need(model.best_iteration_ == n, 'LGB earliest-minimum mismatch')
            else:
                core.need(params['n_estimators'] == n, 'Refit parameter count differs')
                model.fit(tx, y, callbacks=[resource_callback])
            fit_finished = clock()
            budget.check()
            with (dest/'model.txt').open('x', encoding='utf8') as f:
                f.write(model.booster_.model_to_string(num_iteration=n))
            restored = api.Booster(model_str=(dest/'model.txt').read_text(encoding='utf8'))
            core.need(restored.num_trees() == n and restored.feature_name() == prepared.contract['columns'], 'Saved LGB rounds/features differ')
            predict_started = clock()
            raw = np.asarray(restored.predict(vx, num_iteration=n, num_threads=2), dtype='float64')
            predict_seconds = clock()-predict_started
            np.testing.assert_allclose(raw[:128], model.predict(vx.iloc[:128], num_iteration=n, num_threads=2), rtol=0, atol=1e-12)
        else:
            class BudgetCallback(api.callback.TrainingCallback):
                def after_iteration(self, model, epoch, evals_log): budget.check(); return False
            train = xgb_matrix(api, tx, prepared.contract, y)
            evaluate = xgb_matrix(api, vx, prepared.contract, vy)
            if phase == 'round_selector':
                model = api.train(params, train, num_boost_round=core.CAP, evals=[(evaluate,'early')],
                    custom_metric=lambda p,d: ('rmsle_clipped',metric(d.get_label(),p)), evals_result=curve, verbose_eval=False,
                    callbacks=[BudgetCallback(), api.callback.EarlyStopping(rounds=core.PATIENCE, metric_name='rmsle_clipped', data_name='early', maximize=False, save_best=True)])
                history = curve['early']['rmsle_clipped']
                choice = core.freeze_rounds(family, 0, prepared.origin, train_rows=len(tx), es_rows=len(vx), curve=history)
                n = choice.rounds
                core.need(int(model.best_iteration)+1 == n, 'XGB earliest-minimum mismatch')
            else:
                model = api.train(params, train, num_boost_round=n, verbose_eval=False, callbacks=[BudgetCallback()])
            fit_finished = clock()
            budget.check()
            core.need(model.num_boosted_rounds() == n, 'Unexpected XGB tree tail')
            with (dest/'model.json').open('xb') as f: f.write(model.save_raw(raw_format='json'))
            restored = api.Booster(params={'nthread':2})
            restored.load_model(bytearray((dest/'model.json').read_bytes()))
            core.need(restored.num_boosted_rounds() == n and restored.feature_names == prepared.contract['columns'], 'Saved XGB rounds/features differ')
            core.need(restored.feature_types == ['c' if c in prepared.contract['categoricals'] else 'q' for c in prepared.contract['columns']], 'Saved categorical types differ')
            predict_started = clock()
            raw = np.asarray(restored.predict(evaluate, iteration_range=(0,n)), dtype='float64')
            predict_seconds = clock()-predict_started
            tiny = xgb_matrix(api, vx.iloc[:128], prepared.contract)
            np.testing.assert_array_equal(raw[:128], model.predict(tiny, iteration_range=(0,n)))
        core.need(raw.shape == (len(vx),) and np.isfinite(raw).all(), 'Invalid predictions')
        selected = selection
        if phase == 'round_selector':
            core.need(abs(metric(vy,raw)-history[n-1]) <= (5.1e-7 if backend == 'xgb' else 2e-10), 'Saved ES score differs')
            selected = {'family':family, 'arm':arm, 'origin':prepared.origin, 'rounds':n,
                        'evaluated_rounds':len(history), 'selected_ids_sha256':expected_roster['selected_ids_sha256']}
            dump(dest/'training_curve.json', curve)
            dump(dest/'selection.json', selected)
        verifier(source_pins, [Path(p) for p in source_pins])
        budget.check()
        receipt = {'status':('MOCK_ONLY_' if mock else '')+'COMPLETE_VALIDATION_SUPPORT_'+phase.upper(),
            'family':family, 'arm':arm, 'origin':prepared.origin, 'meter':0, 'seed':SEED, 'phase':phase,
            'rounds':n, 'train_rows':len(tx), 'prediction_rows':len(vx),
            'train_ids_sha256':row_hash(trainmeta.original_row_id), 'prediction_ids_sha256':row_hash(evalmeta.original_row_id),
            'eligibility':expected_roster, 'seconds':clock()-started, 'source_sha256':source_pins,
            'training_and_backend_preparation_wall_seconds':fit_finished-started,
            'restored_model_prediction_wall_seconds':predict_seconds,
            'serialized_model_bytes':(dest/('model.txt' if backend == 'lgb' else 'model.json')).stat().st_size,
            'real_model_fit_executed':not mock, 'outer_targets_available':False,
            'model_serialization_roundtrip_passed':True, 'cpu_threads':2, 'GPU_used':False}
        dump(dest/'receipt.json', receipt)
        predictions = evalmeta.copy()
        predictions['prediction_log'] = np.maximum(raw,0).astype('float32')
        return {'selection':selected, 'predictions_without_targets':predictions, 'receipt':receipt}
    except Exception as exc:
        dump(dest/'failure.json', {'status':'INCOMPLETE_NO_AUTOMATIC_RESTART', 'error':repr(exc)})
        raise
