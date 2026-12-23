"""Proposed common historical-population policy; no file or target readers.

This does not change existing frozen experiments. A future final runner must
bind this implementation and use it for each historical fitting/calibration role.
Forecast ledgers and scored target populations are not filtered by this module.
"""
import numpy as np
import pandas as pd
from score_kernel import META, need

ROLES=('selection_fit','selection_validation','refit','gate_calibration')
DATASETS=('bdg2017','cofactor2021')

def contract():
    return dict(schema='common_historical_cleaning_v1', datasets=list(DATASETS), roles=list(ROLES),
        observed_values='NaN is missing; observed values must be finite and nonnegative; observed zero is retained',
        bdg2017=dict(excluded_building_ids=[1099],
            early_electricity=dict(max_building_id=104,meter=0,before='2016-05-20T00:00:00',required_site=0)),
        cofactor2021=dict(metadata_exclusions=[]),
        timing='All supplied history timestamps must precede the role cutoff; cleaning precedes sampling',
        evaluation='Forecast metadata population unchanged; score every valid observed target under the separate score policy',
        state='PROPOSED_RULE_NOT_A_FINAL_EXPERIMENT_RELEASE')

def metadata_mask(metadata, *, dataset, cutoff):
    need(dataset in DATASETS,'Unknown historical dataset')
    need(list(metadata)==META,'Exact historical metadata projection required')
    need(len(metadata)>0 and metadata.notna().all().all(),'Empty or missing history metadata')
    for name in META[:-1]:
        need(metadata[name].dtype.kind in 'iu','Historical keys must remain integer')
        need((metadata[name]>=0).all(),'Negative historical metadata key')
    need(metadata.original_row_id.is_unique,'Duplicate historical row ID')
    need(not metadata.duplicated(['building_id','meter','timestamp']).any(),'Duplicate historical stream-hour')
    time=metadata.timestamp
    need(pd.api.types.is_datetime64_any_dtype(time) and time.dt.tz is None,'Naive source timestamps required')
    limit=pd.Timestamp(cutoff)
    need(limit.tzinfo is None and limit==limit.floor('h'),'Naive hourly cutoff required')
    need(time.eq(time.dt.floor('h')).all() and time.lt(limit).all(),'Future or nonhourly history supplied')
    need(metadata.groupby(['building_id','meter']).site_id.nunique().eq(1).all(),'Historical stream changes site')
    building=np.zeros(len(metadata),dtype=bool);early=building.copy()
    if dataset=='bdg2017':
        building=metadata.building_id.eq(1099).to_numpy()
        early=(metadata.building_id.le(104)&metadata.meter.eq(0)&time.lt('2016-05-20')).to_numpy()
        need(metadata.loc[early,'site_id'].eq(0).all(),'Building mapping differs from declared early site-0 rule')
    return ~(building|early),dict(building1099_rows=int(building.sum()),early_site0_electricity_rows=int(early.sum()),
                                metadata_excluded_rows=int((building|early).sum()))

def clean_history(metadata, values, *, dataset, cutoff, role):
    """Reject invalid observations; retain true zero; return positional mask.

    The caller must parse only allowed historical windows before calling this
    function. Rejecting future metadata here cannot undo an earlier target read.
    """
    need(role in ROLES,'Unregistered historical role')
    mask,counts=metadata_mask(metadata,dataset=dataset,cutoff=cutoff)
    native=np.asarray(values)
    need(native.ndim==1 and len(native)==len(metadata) and native.dtype.kind in 'fiu','Aligned numeric history vector required')
    observed=~np.isnan(native)
    need(np.isfinite(native[observed]).all() and (native[observed]>=0).all(),'Invalid observed history target')
    retained=mask&observed
    return retained,dict(dataset=dataset,cutoff=str(pd.Timestamp(cutoff)),role=role,input_rows=len(mask),
        missing_target_rows=int((~observed).sum()),retained_rows=int(retained.sum()),
        retained_zero_rows=int(((native==0)&retained).sum()),**counts)
