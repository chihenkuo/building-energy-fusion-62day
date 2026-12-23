"""Ordinary hurdle heads with the forward reference's LGBM training recipe.

No queue, raw-data loader, threshold search, calibration, or outer scorer.
This module is not connected to the running forward/external pipelines.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

COMMON = dict(metric='None', learning_rate=.05, num_leaves=127,
              min_child_samples=80, colsample_bytree=.9, subsample=.8,
              subsample_freq=1, reg_lambda=2, reg_alpha=.1, n_jobs=2,
              verbosity=-1, random_state=20261009, deterministic=True,
              force_col_wise=True)
CAP, PATIENCE = 9999, 60


def need(condition, message):
    if not condition:
        raise ValueError(message)


def target(value, rows):
    y = np.asarray(value)
    need(y.ndim == 1 and len(y) == rows, 'Target/feature rows differ')
    need(np.isfinite(y).all() and (y >= 0).all(), 'Invalid nonnegative log target')
    return y


def combine(probability_positive, conditional_positive_log):
    p = np.asarray(probability_positive, dtype='float64')
    mu = np.asarray(conditional_positive_log, dtype='float64')
    need(p.ndim == 1 and mu.shape == p.shape, 'Head prediction shapes differ')
    need(np.isfinite(p).all() and np.isfinite(mu).all(), 'Nonfinite head prediction')
    need(((p >= 0) & (p <= 1)).all(), 'Invalid occurrence probabilities')
    return np.maximum(p * mu, 0).astype('float32')


def subset_for_head(x, y, head, *, require_both=True):
    y = target(y, len(x))
    need(head in ('occurrence', 'positive_log'), 'Unknown hurdle head')
    if head == 'occurrence':
        labels = (y > 0).astype('int8')
        if require_both: need(len(np.unique(labels)) == 2, 'Training requires both occurrence classes')
        return x, labels
    positive = y > 0
    need(positive.any(), 'Conditional head has no positive observations')
    return x.loc[positive], y[positive]


def binary_metric(y, p):
    p = np.clip(np.asarray(p, dtype='float64'), 1e-15, 1-1e-15)
    y = np.asarray(y)
    return 'binary_logloss', float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))), False


def positive_metric(y, p):
    return 'positive_log_rmse_clipped', float(np.sqrt(np.mean(
        (np.asarray(y, dtype='float64')-np.maximum(p, 0))**2))), False


def fit_head(*, head, phase, train_features, train_log_target, predict_features,
             destination, inner_es_log_target=None, fixed_rounds=None,
             seed=20261009, budget_seconds=5400):
    """Fit one selector OR one refit; caller owns chronology and input identities.

    Selector receives prior-period validation labels and returns a round count.
    Refit refuses validation labels and receives a previously frozen round count.
    Returns restored-model head predictions, never outer scores.
    """
    need(phase in ('selector', 'refit'), 'Unknown phase')
    need(list(train_features.columns) == list(predict_features.columns), 'Feature order differs')
    need(list(train_features.columns) == ['hour_sin','hour_cos','week_sin','week_cos','year_sin','year_cos','air_temperature','air_temperature_missing','hour','day_of_week','month','building_id'], 'Requires the unchanged COFACTOR12-feature contract')
    need(train_features.dtypes.equals(predict_features.dtypes), 'Feature/category dictionaries differ')
    need(np.isfinite(budget_seconds) and budget_seconds > 0, 'Invalid time budget')
    if phase == 'selector':
        need(inner_es_log_target is not None and fixed_rounds is None, 'Selector needs prior ES targets only')
    else:
        need(inner_es_log_target is None, 'Refit must not receive outer labels')
        need(type(fixed_rounds) is int and 1 <= fixed_rounds <= CAP, 'Frozen round count required')
    tx, ty = subset_for_head(train_features, train_log_target, head)
    if phase == 'selector':
        ex, ey = subset_for_head(predict_features, inner_es_log_target, head, require_both=False)
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def timeout_callback(env):
        need(time.perf_counter()-started <= budget_seconds, 'Hurdle head exceeded wall budget')
    timeout_callback.order = 20

    def save_json(name, value):
        with (dest/name).open('x', encoding='utf8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

    try:
        import lightgbm as lgb
        need(lgb.__version__ == '4.7.0', 'Backend differs from reference')
        params = dict(COMMON, random_state=seed, n_estimators=CAP if phase == 'selector' else fixed_rounds,
                      objective='binary' if head == 'occurrence' else 'regression')
        save_json('fit_spec.json', dict(head=head, phase=phase, parameters=params,
                  full_train_rows=len(train_features), head_train_rows=len(tx),
                  prediction_rows=len(predict_features), outer_labels_received=False,
                  selector_validation_rows=len(ex) if phase == 'selector' else None))
        model = lgb.LGBMClassifier(**params) if head == 'occurrence' else lgb.LGBMRegressor(**params)
        if phase == 'selector':
            evaluate = binary_metric if head == 'occurrence' else positive_metric
            model.fit(tx, ty, eval_set=[(ex, ey)], eval_metric=evaluate,
                      callbacks=[timeout_callback, lgb.early_stopping(PATIENCE, first_metric_only=True, verbose=False)])
            history = model.evals_result_['valid_0'][evaluate(ey[:1], np.array([.5]))[0]]
            need(np.isfinite(history).all(), 'Nonfinite selector history')
            rounds = int(np.argmin(history)) + 1
            need(rounds == model.best_iteration_, 'Backend/frozen best rounds differ')
            save_json('selector.json', dict(rounds=rounds, evaluated_rounds=len(history), metric_history=history))
        else:
            model.fit(tx, ty, callbacks=[timeout_callback])
            rounds = fixed_rounds
        timeout_callback(None)
        with (dest/'model.txt').open('x', encoding='utf8') as f:
            f.write(model.booster_.model_to_string(num_iteration=rounds))
        restored = lgb.Booster(model_str=(dest/'model.txt').read_text(encoding='utf8'))
        need(restored.num_trees() == rounds, 'Serialized tree count differs')
        need(restored.feature_name() == list(train_features.columns), 'Serialized feature order differs')
        pred = np.asarray(restored.predict(predict_features, num_iteration=rounds, num_threads=2), dtype='float64')
        replay = model.predict_proba(predict_features.iloc[:128], num_iteration=rounds, num_threads=2)[:, 1] if head == 'occurrence' else model.predict(predict_features.iloc[:128], num_iteration=rounds, num_threads=2)
        np.testing.assert_allclose(pred[:128], replay, rtol=0, atol=1e-12)
        need(len(pred) == len(predict_features) and np.isfinite(pred).all(), 'Invalid restored predictions')
        if head == 'occurrence':
            need(((pred >= 0) & (pred <= 1)).all(), 'Invalid classifier probabilities')
        if phase == 'selector':
            selector_pred = restored.predict(ex, num_iteration=rounds, num_threads=2)
            need(abs(evaluate(ey, selector_pred)[1]-history[rounds-1]) <= 2e-10, 'Restored ES metric differs')
        timeout_callback(None)
        receipt = dict(status='COMPLETED_HURDLE_HEAD', head=head, phase=phase, rounds=rounds,
                       train_rows=len(tx), prediction_rows=len(pred), cpu_threads=2,
                       elapsed_seconds=time.perf_counter()-started, outer_labels_received=False,
                       restored_model_replay_passed=True,
                       script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       model_sha256=hashlib.sha256((dest/'model.txt').read_bytes()).hexdigest())
        save_json('receipt.json', receipt)
        return dict(prediction=pred, rounds=rounds, receipt=receipt)
    except Exception as exc:
        save_json('failure.json', dict(status='INCOMPLETE_NO_AUTOMATIC_RETRY', error=repr(exc)))
        raise
