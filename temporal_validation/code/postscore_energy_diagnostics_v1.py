"""Pure, descriptive energy diagnostics supplied only after frozen final scoring.

No file readers, model fitting, correction, routing or model selection. Native
point forecasts are expm1 of the already sealed log predictions. This operation
does not by construction estimate the native conditional mean. Do not turn these
diagnostics into evidence of realized savings, tariff benefits or control quality.
"""
import numpy as np
import pandas as pd
from score_kernel_v2 import META, UNITS, need, validate_grid, align, primary_transform

STREAM = ['building_id', 'meter', 'site_id']
FIELDS = ['hourly_native', 'daily_total', 'daily_max_hour_interval']


def error_summary(true, predicted):
    true = np.asarray(true, dtype='float64')
    predicted = np.asarray(predicted, dtype='float64')
    need(true.shape == predicted.shape, 'Metric populations differ')
    if not len(true):
        return dict(n=0, mae=None, rmse=None, mean_signed_error=None,
                    aggregate_bias_pct=None, true_sum=0., predicted_sum=0.)
    error = predicted - true
    with np.errstate(over='ignore', invalid='ignore'):
        squared = error * error
    need(np.isfinite(squared).all(), 'Squared native errors overflow')
    total = float(true.sum()); forecast_total = float(predicted.sum())
    need(np.isfinite(total) and np.isfinite(forecast_total), 'Native sums overflow')
    return dict(n=len(true), mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt(squared.mean())),
                mean_signed_error=float(error.mean()),
                aggregate_bias_pct=float(100 * (forecast_total-total)/total) if total > 0 else None,
                true_sum=total, predicted_sum=forecast_total)


def summarize(frame, daily):
    observed = frame.target_native.notna()
    complete = daily.observed_hours.eq(24)
    return dict(metadata_hours=len(frame), observed_hours=int(observed.sum()),
                missing_hours=int((~observed).sum()), metadata_days=len(daily),
                complete_observed_days=int(complete.sum()),
                excluded_incomplete_days=int((~complete).sum()),
                zero_observed_hours=int(frame.loc[observed, 'target_native'].eq(0).sum()),
                hourly_native=error_summary(frame.loc[observed, 'target_native'],
                                            frame.loc[observed, 'prediction_native']),
                daily_total=error_summary(daily.loc[complete, 'target_total'],
                                         daily.loc[complete, 'predicted_total']),
                daily_max_hour_interval=error_summary(daily.loc[complete, 'target_max'],
                                                      daily.loc[complete, 'predicted_max']))


def analyze(ledger, predictions, truth, *, dataset, origin, target_unit):
    need(dataset in UNITS and target_unit == UNITS[dataset], 'Incompatible native-unit contract')
    meta = validate_grid(ledger, dataset, origin)
    log_prediction = align(predictions, meta, 'prediction_log')
    native = align(truth, meta, 'target_native')
    need(np.isfinite(log_prediction).all() and (log_prediction >= 0).all(), 'Invalid sealed predictions')
    observed = ~np.isnan(native)
    need(observed.any(), 'No observed targets in window')
    need(np.isfinite(native[observed]).all() and (native[observed] >= 0).all(), 'Invalid observed native readings')
    need(dataset != 'cofactor2021' or meta.meter.eq(0).all(), 'COFACTOR electricity meter only')
    with np.errstate(over='ignore', invalid='ignore'):
        forecast = np.expm1(log_prediction)
    need(np.isfinite(forecast).all(), 'Inverse-log overflow; do not silently clip')
    frame = meta.copy()
    frame['target_native'] = native; frame['prediction_native'] = forecast
    frame['day'] = frame.timestamp.dt.floor('D')
    frame['log_squared_error'] = np.nan
    frame.loc[observed, 'log_squared_error'] = (
        log_prediction[observed]-primary_transform(native[observed], dataset))**2
    daily = frame.groupby(STREAM+['day'], sort=True).agg(
        metadata_hours=('original_row_id', 'size'), observed_hours=('target_native', 'count'),
        target_total=('target_native', 'sum'), predicted_total=('prediction_native', 'sum'),
        target_max=('target_native', 'max'), predicted_max=('prediction_native', 'max')).reset_index()
    need(daily.metadata_hours.eq(24).all(), 'Daily metadata must contain exactly24source-clock hours')
    # A partial target day cannot define a full daily total or daily maximum.
    # Keep it visible in coverage; suppress its aggregates in the inspectable CSV.
    incomplete = daily.observed_hours.ne(24)
    daily.loc[incomplete, ['target_total', 'target_max']] = np.nan
    by_meter=[]; streams=[]
    for meter, group in frame.groupby('meter', sort=True):
        day_group = daily.loc[daily.meter.eq(meter)]
        units = dict(hourly_native='competition_native_meter_units',
                     daily_total='sum_of24native_hour_interval_readings',
                     daily_max_hour_interval='native_meter_units_per_hour_interval')
        if dataset == 'cofactor2021':
            units = dict(hourly_native='kWh_per_hour_interval', daily_total='kWh_per_day',
                         daily_max_hour_interval='kW_mean_over_one_hour')
        by_meter.append(dict(meter=int(meter), units=units, **summarize(group, day_group)))
    # All streams, including all-missing ones, remain in the coverage table.
    day_lookup = {key:value for key,value in daily.groupby(STREAM, sort=True)}
    for key, group in frame.groupby(STREAM, sort=True):
        counts = summarize(group, day_lookup[key])
        log_errors = group.log_squared_error.dropna()
        streams.append(dict(zip(STREAM, map(int, key))) | counts | dict(
            log_squared_error_sum=float(log_errors.sum()),
            stream_rmsle=float(np.sqrt(log_errors.mean())) if len(log_errors) else None))
    report=dict(dataset=dataset, origin=origin, target_unit=target_unit,
        status='DESCRIPTIVE_INVERSE_LOG_ENERGY_DIAGNOSTICS', by_meter=by_meter,
        cross_meter_native_aggregation_performed=False, missing_hour_imputation_performed=False,
        daily_policy='Exactly24observed hourly target readings required; incomplete days excluded with counts.',
        clock_policy='Existing naive source-clock calendar, with no timezone or DST reinterpretation.',
        prediction_policy='expm1 of fixed sealed predictions; no native-mean or bias correction.',
        inference_policy='Descriptive secondary diagnostics, no new hypothesis test or model selection.',
        limitations=['BDG mixed-meter native units are not converted or pooled into kWh.',
            'COFACTOR maximum is an hourly mean-power proxy, not an instantaneous peak or billing demand.',
            'Complete-day comparisons may have different coverage from hourly RMSLE.',
            'No claim of realized energy, tariff, carbon or control savings.',
            'Caller must enforce completed full independent scoring before supplying real targets.'])
    return report, pd.DataFrame(streams), daily
