"""Metadata-only eligibility for a new development early-stopping control."""
import numpy as np
import pandas as pd

META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
ORIGINS = ('2016-06-01', '2016-07-01', '2016-08-01')
ARMS = ('clean_validation', 'clean_seen_validation')

def validation_mask(inner_fit, inner_es, origin, arm):
    if origin not in ORIGINS or arm not in ARMS:
        raise ValueError('Undeclared origin or arm; final-test periods are unsupported')
    start = pd.Timestamp(origin)
    split = start - pd.Timedelta(days=28)
    for data in (inner_fit, inner_es):
        if list(data.columns) != META or data.isna().any().any() or not data.original_row_id.is_unique:
            raise ValueError('Exact target-free metadata with unique IDs required')
        if not pd.api.types.is_datetime64_any_dtype(data.timestamp) or data.timestamp.dt.tz is not None:
            raise ValueError('Naive study timestamps required')
        if not data.timestamp.eq(data.timestamp.dt.floor('h')).all():
            raise ValueError('Hourly metadata required')
        if not data.timestamp.ge('2016-01-01').all():
            raise ValueError('Undeclared prior period')
        for name in META[:-1]:
            if not pd.api.types.is_integer_dtype(data[name]) or not data[name].ge(0).all():
                raise ValueError('Invalid metadata integer')
        if not data.meter.eq(0).all():
            raise ValueError('This limited control changes electricity only')
        if data.duplicated(['building_id', 'meter', 'timestamp']).any():
            raise ValueError('Duplicate observed building-meter hour')
    if len(inner_fit) == 0 or len(inner_es) == 0:
        raise ValueError('Empty control inputs')
    if not inner_fit.timestamp.lt(split).all():
        raise ValueError('Inner fitting crosses the time split')
    if not (inner_es.timestamp.ge(split) & inner_es.timestamp.lt(start)).all():
        raise ValueError('Validation crosses its prior-only interval')
    if np.intersect1d(inner_fit.original_row_id, inner_es.original_row_id).size:
        raise ValueError('Fitting and validation IDs overlap')
    def clean(data):
        return ~(data.building_id.eq(1099) | (data.building_id.le(104) & data.timestamp.lt('2016-05-20')))
    if not clean(inner_fit).all():
        raise ValueError('Original inner-fitting population is not clean')
    take = clean(inner_es).to_numpy(copy=True)
    if arm == 'clean_seen_validation':
        # Metadata only: no target values, weather, outer rows, or fitted errors.
        keys = ['building_id', 'meter']
        seen = pd.MultiIndex.from_frame(inner_es[keys]).isin(pd.MultiIndex.from_frame(inner_fit[keys]))
        take &= seen
    if not take.any():
        raise ValueError('No eligible validation rows; stop instead of choosing a fallback')
    return take
