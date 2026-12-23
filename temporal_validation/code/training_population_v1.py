"""Common cleaned history and 28-day selector splits for final tree runners.

No source reading, fitting, forecast scoring or automatic experiment launch.
Accepts native-scale history already bounded by an audited caller.
"""
import numpy as np
import pandas as pd
from calendar_policy import window, calibration_windows
from history_cleaning_v1 import clean_history, contract
from score_kernel_v2 import META, UNITS, primary_transform, need


def prepare(metadata, native, *, dataset, outer_origin, target_unit, seed,
            fit_origin=None, validation_cap=None):
    bounds = window(dataset, outer_origin)
    outer = pd.Timestamp(bounds['origin'])
    origin = outer if fit_origin is None else pd.Timestamp(fit_origin)
    permitted = [outer] + [pd.Timestamp(x['origin']) for x in calibration_windows(dataset, outer_origin)]
    need(origin in permitted, 'Fit origin must be outer or one of two historical calibration origins')
    need(target_unit == UNITS[dataset], 'Wrong native target units')
    need(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0, 'Explicit integer selection seed required')
    expected_cap = 300000 if dataset == 'bdg2017' else None
    need(validation_cap == expected_cap, 'Selection cap must match established dataset policy')
    retained, refit_audit = clean_history(metadata, native, dataset=dataset, cutoff=origin, role='refit')
    need(metadata.timestamp.ge(pd.Timestamp(bounds['history_start'])).all(), 'History precedes declared dataset coverage')
    # A namespace error can otherwise silently connect forecasts to wrong years.
    if dataset == 'bdg2017':
        years = metadata.timestamp.dt.year.to_numpy()
        need(np.isin(years, [2016, 2017]).all(), 'Unexpected BDG history year')
        ids = metadata.original_row_id.to_numpy()
        base = np.where(years == 2017, 1 << 48, 0)
        need(((ids >= base) & (ids < base + (1 << 48))).all(), 'BDG row identity namespace differs from timestamp year')
    selected = metadata.loc[retained].copy()
    selected['target_native'] = np.asarray(native)[retained]
    selected = selected.sort_values('original_row_id').reset_index(drop=True)
    need(len(selected) > 0, 'No clean history remains')
    cutoff = origin - pd.Timedelta(hours=672)
    inner = selected.timestamp.lt(cutoff).to_numpy()
    early_full = ~inner
    need(inner.any() and early_full.any(), 'Empty historical selector partition')
    # Reapply the same policy to both roles; excluded values cannot enter selector.
    receipts = {'refit': refit_audit}
    for role, take, end in [('selection_fit', inner, cutoff),
                            ('selection_validation', early_full, origin)]:
        keep, receipt = clean_history(selected.loc[take, META], selected.loc[take, 'target_native'].to_numpy(),
                                      dataset=dataset, cutoff=end, role=role)
        need(keep.all(), 'Historical role cleaning differs from refit')
        receipts[role] = receipt
    # Sample AFTER cleaning, once across meters, then partition into meter workers.
    early_positions = np.flatnonzero(early_full)
    if validation_cap is not None and len(early_positions) > validation_cap:
        early_positions = np.sort(np.random.default_rng(seed).choice(early_positions, validation_cap, replace=False))
    early = np.zeros(len(selected), dtype=bool)
    early[early_positions] = True
    target = primary_transform(selected.target_native.to_numpy(), dataset).astype('float32')
    result = selected[META].copy()
    result['target_log'] = target
    result['selection_fit'] = inner
    result['selection_validation'] = early
    # Nonselected validation observations still belong in the complete refit.
    report = dict(dataset=dataset, outer_origin=str(outer), fit_origin=str(origin),
                  selection_fit_end_exclusive=str(cutoff), refit_end_exclusive=str(origin),
                  clean_rows=len(result), validation_rows_before_sampling=int(early_full.sum()),
                  validation_rows_after_sampling=int(early.sum()), validation_cap=validation_cap,
                  selection_seed=seed, sampling='One sorted clean population across all meters',
                  roles=receipts, cleaning_policy=contract(), target_unit=target_unit,
                  target_transform='Dataset-specific established log1p rounding order',
                  source_read_authorization=False, final_release_frozen=False)
    return result, report


def meter_views(population, meter):
    """Positions into the already prepared global population; never resample."""
    need(isinstance(meter, int) and meter in range(4), 'Invalid meter worker')
    need(list(population) == META + ['target_log', 'selection_fit', 'selection_validation'], 'Unexpected prepared projection')
    take = population.meter.eq(meter).to_numpy()
    refit = np.flatnonzero(take)
    fit = np.flatnonzero(take & population.selection_fit.to_numpy())
    validation = np.flatnonzero(take & population.selection_validation.to_numpy())
    need(len(refit) > 0 and len(fit) > 0 and len(validation) > 0, 'Meter lacks a complete historical selector split')
    need(not np.intersect1d(fit, validation).size, 'Overlapping selector roles')
    return dict(refit=refit, selection_fit=fit, selection_validation=validation)
