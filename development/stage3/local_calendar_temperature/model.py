"""Conventional local calendar/temperature ridge comparator; no score reader.

Minimize sum_i w_i (y_i - a[h_i] - x_i @ beta)^2
       + lambda_calendar ||a||^2 + lambda_weather ||beta[1:]||^2.
The intercept beta[0] is unpenalized. Solve the small Schur complement of
the diagonal 168-calendar block, algebraically identical to dense ridge.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import numpy as np
import pandas as pd

ARMS = ('local_calendar', 'local_temperature')


def need(ok, message):
    if not ok: raise ValueError(message)


def design(temperature, thermal):
    t = np.asarray(temperature, dtype='float64')
    need(t.ndim == 1 and not np.isinf(t).any(), 'Invalid temperature array')
    if not thermal: return np.ones((len(t), 1))
    missing = np.isnan(t)
    t = np.where(missing, 18.0, t)
    return np.column_stack((np.ones(len(t)), np.maximum(18-t, 0)/10,
                            np.maximum(t-18, 0)/10, missing.astype('float64')))


def solve(hour, x, y, weight, calendar_penalty=4.0, temperature_penalty=168.0):
    h = np.asarray(hour)
    x, y, w = (np.asarray(a, dtype='float64') for a in (x, y, weight))
    need(h.ndim == 1 and np.issubdtype(h.dtype, np.integer) and ((h >= 0) & (h < 168)).all(), 'Bad calendar index')
    need(len(h) > 0 and y.shape == w.shape == h.shape and x.ndim == 2 and len(x) == len(h), 'Bad solve shapes')
    need(np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(w).all() and (w > 0).all(), 'Invalid finite solve input')
    need(np.array_equal(x[:, 0], np.ones(len(h))) and calendar_penalty > 0 and temperature_penalty > 0, 'Bad intercept/penalty')
    d = np.bincount(h, weights=w, minlength=168) + calendar_penalty
    r = np.bincount(h, weights=w*y, minlength=168)
    cross = np.column_stack([np.bincount(h, weights=w*x[:, j], minlength=168) for j in range(x.shape[1])])
    normal = x.T @ (w[:, None]*x)
    normal += np.diag([0.0] + [temperature_penalty]*(x.shape[1]-1))
    rhs = x.T @ (w*y)
    schur = normal - cross.T @ (cross/d[:, None])
    beta = np.linalg.solve(schur, rhs-cross.T @ (r/d))
    calendar = (r-cross @ beta)/d
    need(np.isfinite(beta).all() and np.isfinite(calendar).all(), 'Nonfinite coefficients')
    return calendar, beta


def validate_meta(meta):
    need(all(c in meta for c in ('original_row_id', 'building_id', 'meter', 'timestamp')), 'Missing metadata')
    need(meta.original_row_id.is_unique and not meta.duplicated(['building_id', 'meter', 'timestamp']).any(), 'Duplicate identity/time')
    need(meta.meter.isin(range(4)).all() and meta.building_id.ge(0).all(), 'Invalid stream key')
    need(pd.api.types.is_datetime64_any_dtype(meta.timestamp) and meta.timestamp.dt.tz is None and not meta.timestamp.isna().any(), 'Invalid timestamp')
    return meta.building_id.to_numpy(dtype='int64')*4 + meta.meter.to_numpy(dtype='int64')


def fit(meta, features, target, origin, arm):
    need(arm in ARMS, 'Undeclared arm')
    keys = validate_meta(meta)
    cutoff = pd.Timestamp(origin)
    need(len(meta) > 0 and meta.timestamp.lt(cutoff).all(), 'Training target at or beyond forecast origin')
    need(list(features.columns) == ['hour_of_week', 'air_temperature'] and len(features) == len(meta), 'Feature contract differs')
    y = np.asarray(target, dtype='float64')
    need(y.shape == keys.shape and np.isfinite(y).all() and (y >= 0).all(), 'Invalid native log targets')
    used = (meta.timestamp >= cutoff-pd.Timedelta(days=90)).to_numpy()
    selected = np.flatnonzero(used)
    order = selected[np.argsort(keys[selected], kind='stable')]
    ids, starts, counts = np.unique(keys[order], return_index=True, return_counts=True)
    coef, calendar, support = [], [], []
    age = ((cutoff-meta.timestamp)/pd.Timedelta(days=1)).to_numpy(dtype='float64')
    hour = features.hour_of_week.to_numpy()
    need(np.issubdtype(hour.dtype, np.integer) and ((hour >= 0) & (hour < 168)).all(), 'Invalid hour of week')
    temp = features.air_temperature.to_numpy(dtype='float64')
    for start, n in zip(starts, counts):
        take = order[start:start+n]
        w = np.exp2(-age[take]/28.0)
        a, b = solve(hour[take], design(temp[take], arm == 'local_temperature'), y[take], w)
        calendar.append(a); coef.append(b)
        support.append([int(n), float(w.sum()), float(w.sum()**2/(w@w)),
                        float(age[take].min()), float(age[take].max())])
    k = 4 if arm == 'local_temperature' else 1
    return {'keys': ids, 'calendar': np.asarray(calendar).reshape(-1, 168),
            'coefficients': np.asarray(coef).reshape(-1, k), 'support': np.asarray(support).reshape(-1, 5),
            'origin': np.asarray(origin), 'arm': np.asarray(arm),
            'used_original_row_ids': meta.original_row_id.to_numpy(dtype='int64')[used]}


def predict(model, meta, features, fallback):
    keys = validate_meta(meta)
    origin, arm = str(model['origin']), str(model['arm'])
    need(arm in ARMS and meta.timestamp.ge(origin).all() and
         meta.timestamp.lt(pd.Timestamp(origin)+pd.Timedelta(days=62)).all(), 'Prediction outside declared horizon')
    need(list(features.columns) == ['hour_of_week', 'air_temperature'] and len(features) == len(meta), 'Feature contract differs')
    pred = np.asarray(fallback, dtype='float64').copy()
    need(pred.shape == keys.shape and np.isfinite(pred).all() and (pred >= 0).all(), 'Invalid fallback')
    trained = model['keys']
    need(np.array_equal(trained, np.unique(trained)), 'Unsorted or repeated model keys')
    pos = np.searchsorted(trained, keys)
    seen = pos < len(trained)
    seen[seen] &= trained[pos[seen]] == keys[seen]
    rows = np.flatnonzero(seen)
    h = features.hour_of_week.to_numpy()
    need(np.issubdtype(h.dtype, np.integer) and ((h >= 0) & (h < 168)).all(), 'Invalid prediction calendar')
    for start in range(0, len(rows), 100000):
        take = rows[start:start+100000]; idx = pos[take]
        x = design(features.air_temperature.to_numpy(dtype='float64')[take], arm == 'local_temperature')
        pred[take] = model['calendar'][idx, h[take]] + np.einsum('ij,ij->i', x, model['coefficients'][idx])
    need(np.isfinite(pred).all(), 'Nonfinite predictions')
    return np.maximum(pred, 0).astype('float32'), seen
