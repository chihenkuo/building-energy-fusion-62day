"""Pure scoring kernel for separately frozen future evaluation runners.

No filesystem readers, model calls or release bypasses. A future orchestrator
must seal every candidate forecast before supplying real reserved outcomes.
"""
import numpy as np
import pandas as pd
from calendar_policy import window

META=['original_row_id','building_id','meter','site_id','timestamp']
UNITS={'bdg2017':'competition_native_mixed_meter_units',
       'cofactor2021':'kWh_per_hour_interval'}

def need(ok,message):
    if not ok:raise ValueError(message)

def validate_grid(ledger,dataset,origin):
    bounds=window(dataset,origin)
    need(list(ledger)==META,'Exact target-free ledger projection required')
    need(len(ledger)>0 and ledger.notna().all().all(),'Empty or incomplete ledger')
    for name in META[:-1]:
        need(ledger[name].dtype.kind in 'iu','Metadata keys must remain integers')
    need((ledger.original_row_id>=0).all() and ledger.original_row_id.is_unique,'Invalid/duplicate row identity')
    times=ledger.timestamp
    need(pd.api.types.is_datetime64_any_dtype(times) and times.dt.tz is None,'Naive dataset clock required')
    need(times.eq(times.dt.floor('h')).all(),'Nonhourly timestamp')
    need(times.ge(bounds['origin']).all() and times.lt(bounds['end_exclusive']).all(),'Outside forecast interval')
    need(not ledger.duplicated(['building_id','meter','timestamp']).any(),'Duplicate stream-hour')
    groups=ledger.groupby(['building_id','meter'],sort=False)
    need(groups.size().eq(1488).all(),'Incomplete62day metadata stream; do not silently subset')
    need(groups.site_id.nunique().eq(1).all(),'Stream changes site')
    return ledger.sort_values('original_row_id').reset_index(drop=True)

def align(frame,ledger,value_column):
    need(list(frame)==META+[value_column],'Unexpected scoring projection')
    need(frame.original_row_id.dtype.kind in 'iu' and frame.original_row_id.is_unique,'Invalid scoring row identity')
    need(len(frame)==len(ledger),'Scoring population count differs')
    ordered=frame.sort_values('original_row_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered[META],ledger,check_dtype=False,check_exact=True)
    need(pd.api.types.is_numeric_dtype(ordered[value_column]),'Numeric values required after separately audited parsing')
    return ordered[value_column].to_numpy(dtype='float64')

def primary_transform(native, dataset):
    """Preserve each development scorer's exact rounding order."""
    native=np.asarray(native,dtype='float64')
    need(dataset in UNITS,'Unknown transform dataset')
    need(np.isfinite(native).all() and (native>=0).all(),'Invalid target for log transform')
    if dataset=='bdg2017':
        # Existing ASHRAE scorer rounds native readings before log1p.
        with np.errstate(over='ignore'):
            y=np.log1p(native.astype('float32')).astype('float64')
    else:
        # Existing COFACTOR scorer logs native float64 kWh, then rounds the log.
        y=np.log1p(native).astype('float32').astype('float64')
    need(np.isfinite(y).all(),'Target overflows established primary transform')
    return y


def score(ledger,predictions,truth,*,dataset,origin,target_unit):
    need(dataset in UNITS and target_unit==UNITS[dataset],'Unbound/incompatible target-unit label')
    meta=validate_grid(ledger,dataset,origin)
    p=align(predictions,meta,'prediction_log')
    need(np.isfinite(p).all() and (p>=0).all(),'Every grid row needs a finite nonnegative prediction, including missing targets')
    native=align(truth,meta,'target_native')
    observed=~np.isnan(native)
    need(observed.any(),'No observed targets in window')
    need(np.isfinite(native[observed]).all() and (native[observed]>=0).all(),
         'Invalid observed target; do not silently drop negative or infinite values')
    # Dataset-specific rounding order is retained; float64 sensitivity is separate.
    y=primary_transform(native[observed],dataset)
    errors=(p[observed]-y)**2
    selected=meta.loc[observed].copy()
    grouped=selected[['building_id','meter','site_id']].copy()
    grouped['n']=1;grouped['sse']=errors
    grouped=grouped.groupby(['building_id','meter','site_id'],as_index=False)[['n','sse']].sum()
    observed_zero=native[observed]==0
    elapsed=((selected.timestamp-pd.Timestamp(origin))/pd.Timedelta(hours=1)).to_numpy()
    masks={'zero':observed_zero,'positive':~observed_zero,
           'horizon_days1_7':elapsed<168,
           'horizon_days8_28':(elapsed>=168)&(elapsed<672),
           'horizon_days29_62':elapsed>=672}
    strata={name:{'n':int(mask.sum()),'sse':float(errors[mask].sum()),
                  'rmsle':float(np.sqrt(errors[mask].mean())) if mask.any() else None}
            for name,mask in masks.items()}
    result=dict(dataset=dataset,origin=str(pd.Timestamp(origin).date()),target_unit=target_unit,
        metadata_rows=len(meta),observed_rows=int(observed.sum()),missing_target_rows=int((~observed).sum()),
        scored_streams=len(grouped),metadata_streams=meta.groupby(['building_id','meter']).ngroups,
        rmsle=float(np.sqrt(errors.mean())),macro_stream_rmsle=float(np.sqrt(grouped.sse/grouped.n).mean()),
        sse=float(errors.sum()),float64_target_sensitivity_rmsle=float(np.sqrt(np.mean(
            (p[observed]-np.log1p(native[observed]))**2))),strata=strata,
        scope='Scoring arithmetic only; caller is responsible for frozen source/unit provenance and release barriers.')
    return result,grouped

def equal_origin_mean(results,*,dataset,expected_origins):
    expected={str(pd.Timestamp(o).date()) for o in expected_origins}
    need(expected and len(expected)==len(expected_origins),'Invalid/duplicate expected origins')
    need(len(results)==len(expected) and {r['origin'] for r in results}==expected,'Incomplete/duplicate origin roster')
    need(all(r['dataset']==dataset and r['target_unit']==UNITS[dataset] for r in results),'Mixed dataset or units')
    for r in results:
        window(dataset,r['origin'])
        need(np.isfinite(r['rmsle']) and r['rmsle']>=0 and r['observed_rows']>0,'Invalid origin metric')
    return float(np.mean([r['rmsle'] for r in results]))
