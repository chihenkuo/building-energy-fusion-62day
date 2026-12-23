"""Timestamp-aligned adaptation support; not an unchanged RC02 reproduction.

Only creates arrays. No model imports, file reads, fitting, or scoring. Features
follow the archived author's choices, while lags/horizons use elapsed hours.
Rolling observations through each issue time are allowed. This is not the
main study's 62-day fixed-origin, no-target-feedback evaluation protocol.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

DIRECT_FEATURES = ('lag_1', 'lag_24', 'lag_168', 'airTemperature',
                   'dewTemperature', 'windSpeed', 'hour_sin', 'hour_cos',
                   'dow_sin', 'dow_cos', 'is_weekend', 'month')
SEQUENCE_FEATURES = ('y', 'airTemperature', 'dewTemperature', 'windSpeed', 'hour_sin')
GAN_FEATURES = ('y',) + DIRECT_FEATURES


@dataclass
class Samples:
    keys: pd.DataFrame
    direct: np.ndarray
    sequence: np.ndarray
    target: np.ndarray
    coverage: dict


def _hour_index(frame, name):
    if 'timestamp' not in frame:
        raise ValueError(f'{name} lacks timestamp')
    index = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, errors='raise'))
    if index.hasnans or index.has_duplicates:
        raise ValueError(f'{name} timestamps must be finite and unique')
    if index.tz is not None:
        raise ValueError('Resolve time zones upstream to one documented hourly clock')
    if not index.equals(index.floor('h')):
        raise ValueError('Hourly timestamps required')
    result = frame.drop(columns='timestamp').copy()
    result.index = index
    return result.sort_index()


def build_features(energy, weather):
    """One building. Missing hours remain explicit; no imputation or row collapse."""
    e = _hour_index(energy, 'energy')
    w = _hour_index(weather, 'weather')
    if len(e) == 0 or 'y' not in e:
        raise ValueError('Nonempty energy with y required')
    weather_columns = ('airTemperature', 'dewTemperature', 'windSpeed')
    if not set(weather_columns).issubset(w.columns):
        raise ValueError('Weather columns missing')
    y = pd.to_numeric(e.y, errors='raise').to_numpy(dtype=np.float64)
    if np.isinf(y).any() or (y[np.isfinite(y)] < 0).any():
        raise ValueError('Energy must be nonnegative; only NaN can mark missing')
    grid = pd.date_range(e.index.min(), e.index.max(), freq='h')
    frame = pd.DataFrame(index=grid)
    frame['y'] = pd.Series(y, index=e.index).reindex(grid)
    for col in weather_columns:
        values = pd.to_numeric(w[col], errors='raise')
        if np.isinf(values.to_numpy(dtype=np.float64)).any():
            raise ValueError('Infinite weather value')
        frame[col] = values.reindex(grid)
    for lag in (1, 24, 168):
        # Shift on the complete hourly grid, never on complete-case row order.
        frame[f'lag_{lag}'] = frame.y.shift(lag)
    frame['hour_sin'] = np.sin(2 * np.pi * grid.hour / 24)
    frame['hour_cos'] = np.cos(2 * np.pi * grid.hour / 24)
    frame['dow_sin'] = np.sin(2 * np.pi * grid.dayofweek / 7)
    frame['dow_cos'] = np.cos(2 * np.pi * grid.dayofweek / 7)
    frame['is_weekend'] = (grid.dayofweek >= 5).astype(int)
    frame['month'] = grid.month
    return frame


def make_common_samples(frame, building, horizon, lookback=168,
                        issue_start=None, target_end=None,
                        sequence_features=SEQUENCE_FEATURES):
    """Return both model inputs on exactly the same issue/target roster.

    issue_start is inclusive and target_end exclusive. For evaluation, issue_start
    must be at or after the model's latest training-label availability time.
    All sequence observations are at or before issue_time. Target values only
    enter the separate target array, not feature arrays.
    The archived LSTM uses 5 sequence features; its GAN uses 13. Explicitly
    pass GAN_FEATURES for GAN comparisons, including the nested lag history.
    """
    for value, name in ((horizon, 'horizon'), (lookback, 'lookback')):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    idx = frame.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.hasnans or idx.has_duplicates or idx.tz is not None:
        raise ValueError('Unique naive datetime index required')
    if len(idx) and not idx.equals(pd.date_range(idx[0], periods=len(idx), freq='h')):
        raise ValueError('Complete hourly grid required; use build_features')
    direct = frame[list(DIRECT_FEATURES)].to_numpy(dtype=np.float64)
    sequence_features = tuple(sequence_features)
    if not sequence_features or len(set(sequence_features)) != len(sequence_features):
        raise ValueError('Sequence feature names must be nonempty and unique')
    if not set(sequence_features).issubset(frame.columns):
        raise ValueError('Missing requested sequence feature')
    sequence = frame[list(sequence_features)].to_numpy(dtype=np.float64)
    y = frame.y.to_numpy(dtype=np.float64)
    possible = np.arange(lookback - 1, max(lookback - 1, len(frame) - horizon), dtype=int)
    if issue_start is not None:
        possible = possible[idx[possible] >= pd.Timestamp(issue_start)]
    if target_end is not None:
        possible = possible[idx[possible + horizon] < pd.Timestamp(target_end)]
    direct_valid = np.isfinite(direct).all(axis=1)
    seq_bad = ~np.isfinite(sequence).all(axis=1)
    bad_prefix = np.r_[0, np.cumsum(seq_bad)]
    window_valid = (bad_prefix[possible + 1] - bad_prefix[possible - lookback + 1]) == 0
    target_valid = np.isfinite(y[possible + horizon])
    common = direct_valid[possible] & window_valid & target_valid
    origins = possible[common]
    targets = origins + horizon
    keys = pd.DataFrame({'building_id': building, 'issue_time': idx[origins],
                         'target_time': idx[targets], 'horizon_hours': horizon})
    xseq = np.stack([sequence[i - lookback + 1:i + 1] for i in origins]) if len(origins) else np.empty(
        (0, lookback, len(sequence_features)), dtype=np.float64)
    return Samples(keys, direct[origins], xseq, y[targets], {
        'possible_issue_target_pairs_after_bounds': len(possible),
        'direct_complete_and_target_available': int((direct_valid[possible] & target_valid).sum()),
        'sequence_complete_and_target_available': int((window_valid & target_valid).sum()),
        'common_pairs': len(origins),
        'sequence_features': list(sequence_features),
        'mask_policy': 'Intersection fixed by input completeness before model fitting; failures never shrink scoring roster',
    })


def align_predictions(expected_keys, predictions):
    """Strict keyed join: reject missing/extra rows, duplicates, and NaN results."""
    columns = ['building_id', 'issue_time', 'target_time', 'horizon_hours']
    if not set(columns + ['prediction']).issubset(predictions.columns):
        raise ValueError('Prediction keys missing')
    if expected_keys[columns].isna().any().any() or predictions[columns].isna().any().any():
        raise ValueError('Null prediction key')
    if expected_keys.duplicated(columns).any() or predictions.duplicated(columns).any():
        raise ValueError('Duplicate prediction key')
    expected = expected_keys[columns].copy()
    expected['_order'] = np.arange(len(expected))
    joined = expected.merge(predictions[columns + ['prediction']], how='outer',
                            on=columns, validate='one_to_one', indicator=True)
    if not (joined['_merge'] == 'both').all():
        raise ValueError('Prediction coverage differs from the fixed common roster')
    values = joined.sort_values('_order').prediction.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite prediction')
    return values
