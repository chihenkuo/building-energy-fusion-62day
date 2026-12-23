"""Date-parameterized version of the established trailing weather representation.

This does not fit models or read energy observations. grid_start sets the history
boundary, not just the requested prediction window: callers must retain available
pre-origin weather history (2016-01-01 in the current study).
"""
import numpy as np
import pandas as pd


def make_weather_context(weather, *, grid_start, grid_end_exclusive):
    start, end = pd.Timestamp(grid_start), pd.Timestamp(grid_end_exclusive)
    if start.tz is not None or end.tz is not None:
        raise ValueError('Use the study naive standard-clock time coordinate')
    if start >= end or start.floor('h') != start or end.floor('h') != end:
        raise ValueError('Require ordered, whole-hour exclusive bounds')
    required = ['timestamp', 'site_id', 'air_temperature', 'dew_temperature']
    if not set(required).issubset(weather.columns):
        raise ValueError('Missing weather columns')
    if weather[['site_id', 'timestamp']].isna().any().any():
        raise ValueError('Missing site/time key')
    weather = weather.loc[weather.timestamp.lt(end), required].copy()
    if weather.empty:
        raise ValueError('No weather sites observed before the grid end')
    if weather.duplicated(['site_id', 'timestamp']).any():
        raise ValueError('Duplicate site/time weather keys')
    if not weather.timestamp.eq(weather.timestamp.dt.floor('h')).all():
        raise ValueError('Weather timestamps must be on the hourly grid')
    grid = pd.date_range(start, end, inclusive='left', freq='h')
    blocks = []
    for site, group in weather.groupby('site_id', observed=True):
        group = group.set_index('timestamp').sort_index().reindex(grid)
        out = pd.DataFrame({'timestamp': grid, 'site_id': site})
        for column in ['air_temperature', 'dew_temperature']:
            value = group[column].astype('float64')
            for lag in (3, 24, 72):
                out[f'{column}_lag{lag}'] = value.shift(lag).to_numpy()
                roll = value.rolling(lag, min_periods=max(1, lag // 4))
                out[f'{column}_mean{lag}'] = roll.mean().to_numpy()
                out[f'{column}_range{lag}'] = (roll.max() - roll.min()).to_numpy()
                out[f'{column}_support{lag}'] = value.notna().rolling(lag, min_periods=1).mean().to_numpy()
            out[f'{column}_delta24'] = (value - value.shift(24)).to_numpy()
        air = group.air_temperature.astype('float64')
        for hours in (24, 72):
            out[f'heating_degree_mean{hours}'] = (18-air).clip(lower=0).rolling(hours, min_periods=hours//4).mean().to_numpy()
            out[f'cooling_degree_mean{hours}'] = (air-18).clip(lower=0).rolling(hours, min_periods=hours//4).mean().to_numpy()
        for column in out.columns.difference(['timestamp', 'site_id']):
            out[column] = out[column].astype('float32')
        blocks.append(out)
    return pd.concat(blocks, ignore_index=True)


def check_synthetic():
    times = pd.date_range('2016-09-25', periods=200, freq='h')
    weather = pd.DataFrame({'timestamp': times, 'site_id': 3,
                            'air_temperature': np.arange(200, dtype='float64'),
                            'dew_temperature': np.arange(200, dtype='float64') / 2})
    kwargs = dict(grid_start=times[0], grid_end_exclusive=times[-1]+pd.Timedelta(hours=1))
    full = make_weather_context(weather, **kwargs)
    assert len(full) == 200 and full.timestamp.iloc[-1] == times[-1]
    assert full.loc[24, 'air_temperature_lag24'] == 0
    assert full.loc[23, 'air_temperature_mean24'] == 11.5
    assert full.loc[3, 'air_temperature_lag3'] == 0
    assert full.loc[72, 'air_temperature_lag72'] == 0
    assert full.loc[23, 'air_temperature_support24'] == 1
    perturbed = weather.copy()
    perturbed.loc[perturbed.timestamp > times[100], ['air_temperature', 'dew_temperature']] += 10000
    changed = make_weather_context(perturbed, **kwargs)
    pd.testing.assert_frame_equal(full.iloc[:101], changed.iloc[:101], check_exact=True)
    shorter = make_weather_context(weather, grid_start=times[0], grid_end_exclusive=times[100])
    pd.testing.assert_frame_equal(full.iloc[:100], shorter, check_exact=True)
    missing = make_weather_context(weather.drop(index=10), **kwargs)
    assert np.isnan(missing.loc[34, 'air_temperature_lag24'])
    assert np.isclose(missing.loc[23, 'air_temperature_support24'], 23/24)
    assert np.isclose(missing.loc[23, 'air_temperature_mean24'], (sum(range(24))-10)/23)
    missing_time = weather.copy()
    missing_time.loc[0, 'timestamp'] = pd.NaT
    for invalid in [pd.concat([weather, weather.iloc[[0]]]), weather.assign(site_id=np.nan), missing_time]:
        try:
            make_weather_context(invalid, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid site/time keys accepted')
    return {'status': 'PASS_SYNTHETIC_ONLY', 'future_of_t_perturbation_invariant': True,
            'longer_grid_preserves_prefix_exactly': True, 'September_October_not_truncated': True,
            'exclusive_end_and_hourly_lags': True, 'missing_hour_support_and_mean': True,
            'invalid_site_time_keys_rejected': True, 'energy_rows_read': 0, 'model_fits': 0}


if __name__ == '__main__':
    import json
    print(json.dumps(check_synthetic(), indent=2))
