"""Pure features for the fixed rank-1 static-GTE comparator; NO file I/O.

The caller must verify the authorized fitting IDs and protocol/source hashes.
fit_static_gte(frame, z) uses positional, already transformed float32 targets;
its state has one global_mean and nine group_stats DataFrames (plain key columns,
n, mu_mle, sig2_mle, mu_prior, posterior), suitable for Parquet serialization.
transform_static_gte reads only timestamp/building_id/meter, never any target.

make_features returns exact FEATURES, float32 continuous fields and int32 CATS.
Pass categorical_feature=CATS to LightGBM: the integers are stable categorical
identities, NOT ordinal features. primary_use_values is the frozen unique string
vocabulary. primary_use may be labels or its already encoded integer positions;
missing/unknown labels use -1 (LightGBM missing category). No per-frame recoding.
All transforms preserve the caller's exact index, including duplicate indices.
Weather uses actual rows, including gaps, with centered ROW windows as specified.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

FEATURES = [
    'square_feet', 'year_built', 'floor_count', 'building_id', 'site_id',
    'primary_use', 'hour', 'weekday', 'weekday_hour', 'building_weekday_hour',
    'building_weekday', 'building_hour', 'air_temperature', 'cloud_coverage',
    'dew_temperature', 'precip_depth_1_hr', 'sea_level_pressure', 'wind_direction',
    'wind_speed', 'air_temperature_mean_lag7', 'air_temperature_std_lag7',
    'air_temperature_mean_lag73', 'air_temperature_std_lag73', 'weekday_x',
    'weekday_y', 'is_holiday', 'gte_meter_building_id_hour',
    'gte_meter_building_id_weekday',
]
CATS = ['building_id', 'site_id', 'primary_use', 'hour', 'weekday',
        'weekday_hour', 'building_weekday_hour', 'building_weekday', 'building_hour']
WEATHER = ['air_temperature', 'cloud_coverage', 'dew_temperature',
           'precip_depth_1_hr', 'sea_level_pressure', 'wind_direction', 'wind_speed']
WEATHER_STATS = ['air_temperature_mean_lag7', 'air_temperature_std_lag7',
                 'air_temperature_mean_lag73', 'air_temperature_std_lag73']
FINAL_GTE = ['gte_meter_building_id_hour', 'gte_meter_building_id_weekday']
STANDARD_OFFSETS = [-5, 0, -7, -5, -8, 0, -5, -5, -5, -6, -7, -5, 0, -6, -5, -5]
PRIOR_PRECISION = 1e-6
# Order is a dependency graph; only these ancestors reach the two final features.
GROUPS = [
    ('gte_hour', ['hour'], []),
    ('gte_weekday', ['weekday'], []),
    ('gte_building_id', ['building_id'], []),
    ('gte_meter', ['meter'], []),
    ('gte_meter_hour', ['meter', 'hour'], ['gte_meter', 'gte_hour']),
    ('gte_meter_weekday', ['meter', 'weekday'], ['gte_meter', 'gte_weekday']),
    ('gte_meter_building_id', ['meter', 'building_id'], ['gte_meter', 'gte_building_id']),
    ('gte_meter_building_id_hour', ['meter', 'building_id', 'hour'],
     ['gte_meter_building_id', 'gte_meter_hour']),
    ('gte_meter_building_id_weekday', ['meter', 'building_id', 'weekday'],
     ['gte_meter_building_id', 'gte_meter_weekday']),
]


def _require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def _ints(values, name, upper=None):
    a = np.asarray(values)
    _require(a.ndim == 1, f'{name} must be one-dimensional')
    try:
        f = a.astype('float64')
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be finite nonnegative integers') from exc
    _require(np.isfinite(f).all() and (f >= 0).all() and (f == np.floor(f)).all(),
             f'{name} must be finite nonnegative integers')
    _require((f <= np.iinfo(np.int32).max).all(), f'{name} exceeds int32 category range')
    if upper is not None:
        _require((f < upper).all(), f'{name} out of range')
    return f.astype('int64')


def _timestamps(values):
    t = pd.DatetimeIndex(pd.to_datetime(values, errors='raise'))
    _require(t.tz is None and not t.hasnans, 'timestamps must be finite timezone-naive')
    _require((t == t.floor('h')).all(), 'timestamps must be hourly')
    return t


def _keys(frame):
    t = _timestamps(frame['timestamp'])
    return pd.DataFrame({'building_id': _ints(frame['building_id'], 'building_id'),
                         'meter': _ints(frame['meter'], 'meter', 4),
                         'hour': t.hour.to_numpy(dtype='int64'),
                         'weekday': t.dayofweek.to_numpy(dtype='int64')})


def unit_factor(frame):
    """Positional float64 conversion factors; native input is never changed."""
    site = _ints(frame['site_id'], 'site_id', len(STANDARD_OFFSETS))
    meter = _ints(frame['meter'], 'meter', 4)
    return np.where((site == 0) & (meter == 0), 0.2931, 1.0)


def _paired(values, factors):
    a, c = np.asarray(values, dtype='float64'), np.asarray(factors, dtype='float64')
    _require(a.ndim == c.ndim == 1 and len(a) == len(c), 'values/factors shape mismatch')
    _require(np.isfinite(a).all(), 'values must be finite')
    _require(np.isfinite(c).all() and (c > 0).all(), 'factors must be finite positive')
    return a, c


def transform_target(raw_y, factors):
    """Float64 multiply/log1p, then the protocol's float32 regression target."""
    y, c = _paired(raw_y, factors)
    _require((y >= 0).all(), 'native readings must be nonnegative')
    with np.errstate(over='ignore', invalid='ignore'):
        result = np.log1p(y * c).astype('float32')
    _require(np.isfinite(result).all(), 'transformed target overflow')
    return result


def inverse_native_log(raw_z, factors):
    """Stable log1p(expm1(max(z,0))/c), float64, with every row inverted."""
    z, c = _paired(raw_z, factors)
    z = np.maximum(z, 0.0)
    # log(expm1(z)) = z + log(1-exp(-z)); avoids exp overflow for large z.
    with np.errstate(divide='ignore', invalid='ignore'):
        log_positive = z + np.log(-np.expm1(-z)) - np.log(c)
    result = np.logaddexp(0.0, log_positive)
    _require(np.isfinite(result).all() and (result >= 0).all(), 'native log inversion failed')
    return result


def _row_prior(encodings, parents, n, global_mean):
    if not parents:
        return np.full(n, global_mean, dtype='float64')
    return (encodings[parents[0]] + encodings[parents[1]]) / 2.0


def _lookup(keys, columns, table, prior):
    _require(not table.duplicated(columns).any(), 'duplicate group-stat keys')
    if len(columns) == 1:
        idx = pd.Index(table[columns[0]]).get_indexer(keys[columns[0]])
    else:
        idx = pd.MultiIndex.from_frame(table[columns]).get_indexer(
            pd.MultiIndex.from_frame(keys[columns]))
    out = np.asarray(prior, dtype='float64').copy()
    found = idx >= 0
    values = table['posterior'].to_numpy(dtype='float64')[idx[found]]
    positions = np.flatnonzero(found)
    good = np.isfinite(values)
    out[positions[good]] = values[good]
    # Unknown/degenerate groups use each query row's frozen parent prior.
    return out


def fit_static_gte(frame, z):
    """Fit all nine group tables on the caller-authorized pool, in-sample."""
    keys = _keys(frame)
    _require(np.asarray(z).dtype == np.dtype('float32'),
             'z must be the same float32 transformed target used by regression')
    target = np.asarray(z, dtype='float64')
    _require(target.ndim == 1 and len(target) == len(keys) and len(target) > 0,
             'fit requires a nonempty positional target matching rows')
    _require(np.isfinite(target).all() and (target >= 0).all(), 'invalid transformed targets')
    global_mean = float(target.mean(dtype='float64'))
    state = {'schema_version': 1, 'global_mean': global_mean,
             'prior_precision': PRIOR_PRECISION, 'variance_ddof': 1,
             'fit_rows': len(keys), 'group_stats': {}}
    encoded = {}
    for name, columns, parents in GROUPS:
        prior = _row_prior(encoded, parents, len(keys), global_mean)
        working = keys[columns].copy()
        working['y'] = target
        working['prior'] = prior
        table = working.groupby(columns, sort=True, observed=True, dropna=False).agg(
            n=('y', 'count'), mu_mle=('y', 'mean'), sig2_mle=('y', 'var'),
            mu_prior=('prior', 'mean')).reset_index()
        n = table.n.to_numpy(dtype='float64')
        variance = table.sig2_mle.to_numpy(dtype='float64')
        good = (n >= 2) & np.isfinite(variance) & (variance > 0)
        posterior = np.full(len(table), np.nan, dtype='float64')
        v, count = variance[good], n[good]
        posterior[good] = (PRIOR_PRECISION * table.mu_prior.to_numpy()[good] * v +
                           count * table.mu_mle.to_numpy()[good]) / (PRIOR_PRECISION * v + count)
        posterior[~np.isfinite(posterior)] = np.nan
        table['posterior'] = posterior
        state['group_stats'][name] = table
        encoded[name] = _lookup(keys, columns, table, prior)
    return state


def transform_static_gte(frame, state):
    """Frozen transform; only timestamp/building_id/meter are inspected."""
    keys = _keys(frame)
    global_mean = float(state['global_mean'])
    _require(np.isfinite(global_mean), 'invalid fitted global mean')
    _require(state['schema_version'] == 1 and state['prior_precision'] == PRIOR_PRECISION
             and state['variance_ddof'] == 1, 'incompatible fitted state')
    _require(set(state['group_stats']) == {name for name, _, _ in GROUPS}, 'invalid group tables')
    encoded = {}
    for name, columns, parents in GROUPS:
        prior = _row_prior(encoded, parents, len(keys), global_mean)
        encoded[name] = _lookup(keys, columns, state['group_stats'][name], prior)
    return pd.DataFrame({name: encoded[name] for name in FINAL_GTE}, index=frame.index)


def build_weather_features(rawweather):
    """Shift UTC to fixed standard local time; centered 7/73 actual-row windows."""
    w = rawweather[['site_id', 'timestamp'] + WEATHER].copy()
    w['site_id'] = _ints(w.site_id, 'site_id', len(STANDARD_OFFSETS))
    t = _timestamps(w.timestamp)
    w['timestamp'] = t + pd.to_timedelta(np.asarray(STANDARD_OFFSETS)[w.site_id], unit='h')
    _require(not w.duplicated(['site_id', 'timestamp']).any(), 'duplicate weather keys')
    w = w.sort_values(['site_id', 'timestamp'], kind='stable').reset_index(drop=True)
    for col in WEATHER:
        a = w[col].to_numpy(dtype='float64')
        _require(not np.isinf(a).any(), 'weather cannot contain infinity')
        w[col] = a.astype('float32')
    for col in WEATHER_STATS:
        w[col] = np.nan
    for _, positions in w.groupby('site_id', sort=False).indices.items():
        air = pd.Series(w.loc[positions, 'air_temperature'].to_numpy(dtype='float64'))
        for size in (7, 73):
            rolling = air.rolling(size, center=True, min_periods=1)
            w.loc[positions, f'air_temperature_mean_lag{size}'] = rolling.mean().to_numpy()
            w.loc[positions, f'air_temperature_std_lag{size}'] = rolling.std(ddof=1).to_numpy()
    w[WEATHER_STATS] = w[WEATHER_STATS].astype('float32')
    return w[['site_id', 'timestamp'] + WEATHER + WEATHER_STATS]


def _primary_codes(values, primary_use_values):
    vocabulary = list(primary_use_values)
    _require(len(vocabulary) > 0 and all(isinstance(x, str) for x in vocabulary)
             and len(set(vocabulary)) == len(vocabulary), 'primary_use_values must be unique strings')
    if pd.api.types.is_numeric_dtype(values.dtype):
        raw = values.to_numpy(dtype='float64', na_value=np.nan)
        raw = np.where(np.isnan(raw), -1, raw)
        _require(np.isfinite(raw).all() and (raw == np.floor(raw)).all() and
                 (raw >= -1).all() and (raw < len(vocabulary)).all(), 'invalid primary_use codes')
        return raw.astype('int32')
    return pd.Categorical(values, categories=vocabulary).codes.astype('int32')


def make_features(frame, weather_features, state, primary_use_values):
    """Exact 28 columns; replace weather by aligned key lookup, never use targets."""
    keys = _keys(frame)
    site = _ints(frame['site_id'], 'site_id', len(STANDARD_OFFSETS))
    t = _timestamps(frame['timestamp'])
    weather_columns = WEATHER + WEATHER_STATS
    _require(not weather_features.duplicated(['site_id', 'timestamp']).any(), 'duplicate weather keys')
    weather_idx = pd.MultiIndex.from_frame(weather_features[['site_id', 'timestamp']])
    query_idx = pd.MultiIndex.from_arrays([site, t], names=['site_id', 'timestamp'])
    positions = weather_idx.get_indexer(query_idx)
    out = pd.DataFrame(index=frame.index)
    for col in ['square_feet', 'year_built', 'floor_count']:
        a = frame[col].to_numpy(dtype='float64', na_value=np.nan)
        _require(not np.isinf(a).any(), f'infinite metadata: {col}')
        out[col] = (a - 1900 if col == 'year_built' else a).astype('float32')
    building = keys.building_id.to_numpy()
    meter = keys.meter.to_numpy()
    hour, weekday = keys.hour.to_numpy(), keys.weekday.to_numpy()
    bm = building * 4 + meter
    categories = {'building_id': building, 'site_id': site,
                  'primary_use': _primary_codes(frame['primary_use'], primary_use_values),
                  'hour': hour, 'weekday': weekday, 'weekday_hour': weekday * 24 + hour,
                  'building_weekday_hour': bm * 168 + weekday * 24 + hour,
                  'building_weekday': bm * 7 + weekday, 'building_hour': bm * 24 + hour}
    for name, values in categories.items():
        _require((values <= np.iinfo(np.int32).max).all(), f'category overflow: {name}')
        out[name] = values.astype('int32')
    for col in weather_columns:
        values = np.full(len(frame), np.nan, dtype='float32')
        found = positions >= 0
        values[found] = weather_features[col].to_numpy(dtype='float32')[positions[found]]
        out[col] = values
    hours = (t - pd.Timestamp('2016-01-01')) / pd.Timedelta(hours=1)
    out['weekday_x'] = np.cos(2 * np.pi * hours / 168).astype('float32')
    out['weekday_y'] = np.sin(2 * np.pi * hours / 168).astype('float32')
    holidays = USFederalHolidayCalendar().holidays('2015-12-31', '2019-01-01')
    out['is_holiday'] = t.normalize().isin(holidays).astype('float32')
    gte = transform_static_gte(frame, state)
    for col in FINAL_GTE:
        out[col] = gte[col].to_numpy(dtype='float32')
    return out[FEATURES]
