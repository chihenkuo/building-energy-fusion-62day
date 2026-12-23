"""Pure cutoff-frozen feature functions. No file I/O, fitted model or pooling.

Caller responsibility: clean_history must contain ONLY the authorized full-clean
training ID pool. The caller verifies its source hashes and IDs before calling.
This module supports smaller synthetic pools and therefore cannot establish that
external provenance itself. Meter readings are native nonnegative values.

build_snapshots(clean_history, pair_metadata, origins):
  clean_history: META plus meter_reading; unique IDs and pair/hour keys.
  pair_metadata: unique building_id/meter roster, including desired cold pairs.
  origins: mapping {integer index: timezone-naive hourly timestamp}.
  returns one row per roster pair/origin, with origin_timestamp and feature cols.

attach_snapshots(meta, origin_index, horizon, snapshots):
  origin_index and horizon are positional one-dimensional integer arrays.
  Returns only engineered columns with EXACT input row order and index. All keys
  must exist in snapshots, including explicit empty-history entries for cold pairs.
"""
from collections.abc import Mapping
import numpy as np
import pandas as pd

META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
KEY_COLUMNS = ['building_id', 'meter', 'origin_index']
CUTOFF_COLUMNS = ['forecast_horizon_hours', 'cutoff_month']
LEVEL_COLUMNS = [
    'history_mean_log_7d', 'history_mean_log_30d', 'history_mean_log_90d',
    'history_std_log_30d', 'history_std_log_90d', 'history_last_log',
    'history_log1p_count_7d', 'history_log1p_count_30d', 'history_log1p_count_90d',
    'history_age_hours', 'history_missing',
]
STATE_COLUMNS = [
    'history_zero_fraction_7d', 'history_zero_fraction_30d', 'history_zero_fraction_90d',
    'history_latest_zero', 'history_log1p_spell_hours', 'history_spell_left_censored',
]
ENGINEERED_COLUMNS = CUTOFF_COLUMNS + LEVEL_COLUMNS + STATE_COLUMNS
HOUR_NS = 3_600_000_000_000


def _require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def _hourly_ns(values, label):
    dt = pd.to_datetime(values, errors='raise')
    _require(dt.dt.tz is None, label + ' must be timezone-naive')
    _require(not dt.isna().any(), label + ' contains missing timestamps')
    ns = dt.to_numpy(dtype='datetime64[ns]').view('int64')
    _require(np.all(ns % HOUR_NS == 0), label + ' must lie on exact hourly grid')
    return ns


def _integer_array(values, length, label):
    array = np.asarray(values)
    _require(array.ndim == 1 and len(array) == length, label + ' must match input row count')
    _require(array.dtype.kind in 'iu', label + ' must have integer dtype')
    return array.astype('int64', copy=False)


def _origins(mapping):
    _require(isinstance(mapping, Mapping) and len(mapping) > 0, 'origins must be a nonempty mapping')
    result = []
    for index, value in mapping.items():
        _require(isinstance(index, (int, np.integer)) and not isinstance(index, bool),
                 'origin index must be an integer')
        _require(0 <= int(index) <= 32767, 'origin index out of range')
        timestamp = pd.Timestamp(value)
        _require(not pd.isna(timestamp) and timestamp.tz is None, 'origin must be finite and timezone-naive')
        _require(timestamp.value % HOUR_NS == 0, 'origin must lie on exact hourly grid')
        result.append((int(index), timestamp))
    _require(len({x[1] for x in result}) == len(result), 'origin timestamps must be unique')
    return sorted(result)


def _empty_features():
    row = {column: np.nan for column in LEVEL_COLUMNS + STATE_COLUMNS}
    for days in (7, 30, 90):
        row[f'history_log1p_count_{days}d'] = 0.0
    row['history_missing'] = 1.0
    return row


def _summarize_strict_past(group, timestamp_ns, cutoff):
    """Read target values only after selecting the strict pre-cutoff slice."""
    end = int(np.searchsorted(timestamp_ns, cutoff.value, side='left'))
    if end == 0:
        return _empty_features()
    past_ns = timestamp_ns[:end]
    _require(np.all(past_ns < cutoff.value), 'internal strict-cutoff failure')
    y = group.iloc[:end]['meter_reading'].to_numpy(dtype='float64')
    _require(np.isfinite(y).all() and (y >= 0).all(), 'eligible historical readings must be finite and nonnegative')
    z = np.log1p(y)
    zero = y == 0
    row = _empty_features()
    row['history_missing'] = 0.0
    row['history_last_log'] = float(z[-1])
    row['history_latest_zero'] = float(zero[-1])
    row['history_age_hours'] = float((cutoff.value-int(past_ns[-1]))//HOUR_NS)
    for days in (7, 30, 90):
        begin_ns = cutoff.value-days*24*HOUR_NS
        begin = int(np.searchsorted(past_ns, begin_ns, side='left'))
        values = z[begin:]
        row[f'history_log1p_count_{days}d'] = float(np.log1p(len(values)))
        if len(values):
            row[f'history_mean_log_{days}d'] = float(values.mean())
            row[f'history_zero_fraction_{days}d'] = float(zero[begin:].mean())
            if days in (30, 90):
                row[f'history_std_log_{days}d'] = float(values.std(ddof=0))
    start = end-1
    while (start > 0 and past_ns[start]-past_ns[start-1] == HOUR_NS
           and zero[start] == zero[start-1]):
        start -= 1
    left_censored = (start == 0 or past_ns[start]-past_ns[start-1] != HOUR_NS)
    row['history_log1p_spell_hours'] = float(np.log1p(end-start))
    row['history_spell_left_censored'] = float(left_censored)
    return row


def build_snapshots(clean_history, pair_metadata, origins):
    """Build requested pair/origin snapshots from strictly earlier clean rows.

    Metadata validation may inspect all input timestamps/IDs. Energy validation
    and summaries occur only inside each strict pre-cutoff slice. Thus arbitrary
    future/current energy values cannot influence an earlier snapshot.
    """
    _require(set(META+['meter_reading']).issubset(clean_history.columns), 'clean_history lacks required columns')
    _require({'building_id', 'meter'}.issubset(pair_metadata.columns), 'pair_metadata lacks pair keys')
    _require(not clean_history[META].isna().any().any(), 'clean history metadata contains missing values')
    _require(clean_history.original_row_id.is_unique, 'duplicate original_row_id in clean history')
    _require(not clean_history.duplicated(['building_id','meter','timestamp']).any(), 'duplicate pair/timestamp in clean history')
    _require(not pair_metadata[['building_id','meter']].isna().any().any(), 'missing roster pair key')
    _require(not pair_metadata.duplicated(['building_id','meter']).any(), 'duplicate roster pair key')
    _require(clean_history.meter.isin([0,1,2,3]).all() and pair_metadata.meter.isin([0,1,2,3]).all(), 'meter out of range')
    _require(clean_history.building_id.ge(0).all() and pair_metadata.building_id.ge(0).all(), 'negative building ID')
    origin_items = _origins(origins)
    history = clean_history[META+['meter_reading']].copy()
    history['timestamp'] = pd.to_datetime(history.timestamp)
    _hourly_ns(history.timestamp, 'history timestamp')
    history = history.sort_values(['building_id','meter','timestamp'])
    groups = {tuple(map(int,key)): g for key,g in history.groupby(['building_id','meter'], sort=False)}
    roster = pair_metadata[['building_id','meter']].sort_values(['building_id','meter'])
    records = []
    for building, meter in roster.itertuples(index=False, name=None):
        group = groups.get((int(building),int(meter)))
        ns = None if group is None else _hourly_ns(group.timestamp, 'pair timestamp')
        for index, cutoff in origin_items:
            features = _empty_features() if group is None else _summarize_strict_past(group, ns, cutoff)
            records.append({'building_id':int(building), 'meter':int(meter), 'origin_index':index,
                            'origin_timestamp':cutoff, **features})
    columns = KEY_COLUMNS+['origin_timestamp']+LEVEL_COLUMNS+STATE_COLUMNS
    result = pd.DataFrame(records, columns=columns)
    for column in KEY_COLUMNS:
        result[column] = result[column].astype('int64')
    result['origin_timestamp'] = pd.to_datetime(result.origin_timestamp)
    result[LEVEL_COLUMNS+STATE_COLUMNS] = result[LEVEL_COLUMNS+STATE_COLUMNS].astype('float64')
    _require(not result.duplicated(KEY_COLUMNS).any(), 'internal duplicate snapshot key')
    return result


def attach_snapshots(meta, origin_index, horizon, snapshots):
    """Attach by pair/origin keys; never use input labels or positional join order."""
    _require(set(META).issubset(meta.columns), 'meta lacks required metadata columns')
    index = _integer_array(origin_index, len(meta), 'origin_index')
    lead = _integer_array(horizon, len(meta), 'horizon')
    _require(np.all((lead >= 0)&(lead < 1488)), 'horizon must be in 0..1487 hours')
    columns = KEY_COLUMNS+['origin_timestamp']+LEVEL_COLUMNS+STATE_COLUMNS
    _require(set(columns).issubset(snapshots.columns), 'snapshots lack required columns')
    _require(not snapshots.duplicated(KEY_COLUMNS).any(), 'duplicate snapshot key')
    origin_map = snapshots[['origin_index','origin_timestamp']].drop_duplicates()
    _require(not origin_map.origin_index.duplicated().any(), 'one origin index maps to multiple timestamps')
    left = pd.DataFrame({'building_id':meta.building_id.to_numpy(), 'meter':meta.meter.to_numpy(),
                         'origin_index':index, '_input_position':np.arange(len(meta),dtype='int64')})
    attached = left.merge(snapshots[columns], on=KEY_COLUMNS, how='left', sort=False, validate='many_to_one', indicator=True)
    attached = attached.sort_values('_input_position').reset_index(drop=True)
    _require(attached['_merge'].eq('both').all(), 'missing snapshot key; include cold pairs in pair_metadata')
    _require(np.array_equal(attached._input_position.to_numpy(),np.arange(len(meta))), 'attachment changed row order')
    target_ns = _hourly_ns(meta.timestamp, 'target timestamp')
    cutoff_ns = _hourly_ns(attached.origin_timestamp, 'attached origin')
    _require(np.array_equal(target_ns-cutoff_ns, lead*HOUR_NS), 'horizon does not match target timestamp minus origin')
    result = attached[LEVEL_COLUMNS+STATE_COLUMNS].copy()
    result.insert(0, 'cutoff_month', attached.origin_timestamp.dt.month.to_numpy(dtype='float64'))
    result.insert(0, 'forecast_horizon_hours', lead.astype('float64'))
    result.index = meta.index.copy()
    _require(list(result.columns)==ENGINEERED_COLUMNS, 'unexpected engineered feature schema')
    return result.astype('float64')
