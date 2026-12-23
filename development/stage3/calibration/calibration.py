"""Fixed forward residual statistics and target-agnostic correction lookup."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import hashlib,json
import numpy as np
import pandas as pd

PARAMS={'meter_prior':5000.,'site_prior':2000.,'building_prior':200.,
        'half_life_days':45.,'cap_log':.5,'stability_epsilon':.05,'minimum_origins':2}
BASE_COLUMN='meter_lgb_forward_baseline'
META=['original_row_id','building_id','meter','site_id','timestamp']

def canonical(state):return json.dumps(state,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def digest(state):return hashlib.sha256(canonical(state)).hexdigest()

def membership(sorted_values,query):
    ix=np.searchsorted(sorted_values,query)
    if not len(sorted_values):return np.zeros(len(query),dtype=bool)
    safe=np.minimum(ix,len(sorted_values)-1)
    return (ix<len(sorted_values))&(sorted_values[safe]==query)

def mark_eligible(frame,full_clean_ids,fit_pair_keys):
    pairs=frame.building_id.to_numpy(dtype='int64')*4+frame.meter.to_numpy(dtype='int64')
    clean=membership(full_clean_ids,frame.original_row_id.to_numpy(dtype='int64'))
    seen=membership(np.sort(np.unique(fit_pair_keys)),pairs)
    return clean&seen,clean,seen

def half_life_weights(timestamp,asof):
    age=(pd.Timestamp(asof)-timestamp).dt.total_seconds().to_numpy(dtype='float64')/86400.
    assert (age>0).all()
    return np.exp2(-age/PARAMS['half_life_days'])

def fit_state(history,asof):
    """Filter future and ineligible rows BEFORE accessing their target values."""
    cutoff=pd.Timestamp(asof)
    mask=(history.timestamp<cutoff)&history.eligible
    past=history.loc[mask].copy()
    state={'asof':cutoff.isoformat(),'parameters':dict(PARAMS),'fit_rows':len(past),
        'fit_origins':sorted(past.origin_month.unique().astype(int).tolist()),
        'c1_meter':{},'c2_meter':{},'c2_site_meter':{},'c2_building_meter':{},
        'stability':{},'origin_means':[],'support_meter':{},'support_site_meter':{},'support_building_meter':{}}
    ids=np.sort(past.original_row_id.to_numpy(dtype='int64'))
    assert len(ids)==len(np.unique(ids))
    state['fit_ids_sha256_int64le']=hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
    if not len(past):return state,ids
    assert (past.timestamp<cutoff).all()
    past['residual']=past.target_log.to_numpy(dtype='float64')-past[BASE_COLUMN].to_numpy(dtype='float64')
    assert np.isfinite(past.residual.to_numpy()).all()
    past['weight']=half_life_weights(past.timestamp,cutoff)
    past['weighted_residual']=past.weight*past.residual
    past['site_meter']=past.site_id.astype('int64')*4+past.meter.astype('int64')
    past['building_meter']=past.building_id.astype('int64')*4+past.meter.astype('int64')
    assert int(past.groupby('building_meter').site_meter.nunique().max())==1
    mg=past.groupby('meter',sort=True).agg(n=('residual','size'),s=('residual','sum'),w=('weight','sum'),ws=('weighted_residual','sum'))
    for key,row in mg.iterrows():
        state['c1_meter'][str(int(key))]=float(row.s/(row.n+PARAMS['meter_prior']))
        state['c2_meter'][str(int(key))]=float(row.ws/(row.w+PARAMS['meter_prior']))
        state['support_meter'][str(int(key))]={'rows':int(row.n),'sum_weights':float(row.w),'residual_sum':float(row.s),'weighted_residual_sum':float(row.ws)}
    sg=past.groupby('site_meter',sort=True).agg(w=('weight','sum'),ws=('weighted_residual','sum'),meter=('meter','first'),n=('residual','size'))
    for key,row in sg.iterrows():
        parent=state['c2_meter'][str(int(row.meter))]
        state['c2_site_meter'][str(int(key))]=float((row.ws+PARAMS['site_prior']*parent)/(row.w+PARAMS['site_prior']))
        state['support_site_meter'][str(int(key))]={'rows':int(row.n),'sum_weights':float(row.w),'weighted_residual_sum':float(row.ws),'parent_meter':int(row.meter)}
    bg=past.groupby('building_meter',sort=True).agg(w=('weight','sum'),ws=('weighted_residual','sum'),site_meter=('site_meter','first'),n=('residual','size'))
    for key,row in bg.iterrows():
        parent=state['c2_site_meter'][str(int(row.site_meter))]
        state['c2_building_meter'][str(int(key))]=float((row.ws+PARAMS['building_prior']*parent)/(row.w+PARAMS['building_prior']))
        state['support_building_meter'][str(int(key))]={'rows':int(row.n),'sum_weights':float(row.w),'weighted_residual_sum':float(row.ws),'parent_site_meter':int(row.site_meter)}
    monthly=past.groupby(['building_meter','origin_month'],sort=True).residual.agg(['mean','size']).reset_index()
    for key,group in monthly.groupby('building_meter',sort=True):
        means=group['mean'].to_numpy(dtype='float64');n=len(means)
        same=bool((means>0).all() or (means<0).all())
        avg=float(means.mean());std=float(means.std(ddof=0))
        factor=abs(avg)/(abs(avg)+std+PARAMS['stability_epsilon']) if n>=PARAMS['minimum_origins'] and same else 0.
        state['stability'][str(int(key))]={'n_origins':n,'same_nonzero_sign':same,'mean_of_origin_means':avg,'std_of_origin_means_ddof0':std,'factor':float(factor)}
    state['origin_means']=[{'building_meter':int(row.building_meter),'origin_month':int(row.origin_month),'mean_residual':float(row.mean),'rows':int(row.size)} for row in monthly.itertuples(index=False)]
    state['fit_timestamp_min']=past.timestamp.min().isoformat();state['fit_timestamp_max']=past.timestamp.max().isoformat()
    state['effective_weight_sum']=float(past.weight.sum())
    return state,ids

def map_values(keys,mapping,default=0.):
    parsed={int(k):float(v) for k,v in mapping.items()}
    return pd.Series(keys).map(parsed).fillna(default).to_numpy(dtype='float64',copy=True)

def corrections(state,frame):
    # Neither target_log nor any base prediction is inspected by this function.
    assert state['parameters']==PARAMS
    if len(frame):assert frame.timestamp.min()>=pd.Timestamp(state['asof'])
    meter=frame.meter.to_numpy(dtype='int64')
    site=frame.site_id.to_numpy(dtype='int64')*4+meter
    pair=frame.building_id.to_numpy(dtype='int64')*4+meter
    c1=map_values(meter,state['c1_meter'])
    c2=map_values(meter,state['c2_meter'])
    for keys,name in [(site,'c2_site_meter'),(pair,'c2_building_meter')]:
        mapping={int(k):v for k,v in state[name].items()}
        local=pd.Series(keys).map(mapping).to_numpy(dtype='float64')
        present=np.isfinite(local);c2[present]=local[present]
    cap=state['parameters']['cap_log']
    c1=np.clip(c1,-cap,cap);c2=np.clip(c2,-cap,cap)
    stability=map_values(pair,{k:v['factor'] for k,v in state['stability'].items()})
    c3=np.clip(c2*stability,-cap,cap)
    out=np.column_stack([c1,c2,c3])
    assert np.isfinite(out).all() and (np.abs(out)<=cap).all()
    return out

def synthetic_tests():
    # Two meters in the same building must retain separate signed residuals.
    rows=[];idx=0
    for month in (4,5,6):
        for building,meter,values in [(10,0,[1.,2.]),(10,1,[-2.,-1.]),(11,0,[1.,-1.] if month==5 else [2.,2.])]:
            for j,value in enumerate(values):
                rows.append({'original_row_id':idx,'building_id':building,'meter':meter,'site_id':0,
                    'timestamp':pd.Timestamp(2016,month,10+j),'origin_month':month,'eligible':True,
                    'target_log':10.+value,BASE_COLUMN:10.});idx+=1
    history=pd.DataFrame(rows)
    clean=history.original_row_id.to_numpy(dtype='int64')[1:]
    elig,inclean,seen=mark_eligible(history,clean,np.array([40,41]))
    assert not elig[0] and not elig[history.building_id.eq(11)].any()
    assert np.array_equal(elig,inclean&seen)
    may,may_ids=fit_state(history,'2016-05-01');june,june_ids=fit_state(history,'2016-06-01')
    assert set(history.set_index('original_row_id').loc[may_ids].origin_month)=={4}
    assert set(history.set_index('original_row_id').loc[june_ids].origin_month)=={4,5}
    assert may['stability']['40']['factor']==0
    assert june['stability']['40']['factor']>0 and june['stability']['41']['factor']>0
    assert june['stability']['44']['factor']==0  # May mean is zero, so no strict same sign.
    modified=history.copy();modified.loc[modified.origin_month>=5,'target_log']+=10000
    other,_=fit_state(modified,'2016-05-01');assert digest(other)==digest(may)
    modified=history.copy();modified.loc[modified.origin_month==6,'target_log']-=10000
    other,_=fit_state(modified,'2016-06-01');assert digest(other)==digest(june)
    future=history.loc[history.origin_month==6].copy()
    p=corrections(june,future)
    future['target_log']=-99999;np.testing.assert_array_equal(p,corrections(june,future))
    np.testing.assert_array_equal(p,corrections(json.loads(canonical(june)),future))
    assert (p[future.meter.eq(0),0]>=0).all() and (p[future.meter.eq(1),0]<0).all()
    cold=future.copy();cold['building_id']=999
    cp=corrections(june,cold);assert np.all(cp[:,2]==0) and np.any(cp[:,1]!=0)
    ages=pd.Series(pd.to_datetime(['2016-04-30','2016-03-16']))
    w=half_life_weights(ages,'2016-05-01');assert abs(w[1]/w[0]-.5)<1e-12
    huge=history.copy();huge['target_log']=1e8
    capped,_=fit_state(huge,'2016-06-01');assert (np.abs(corrections(capped,future))<=.5).all()
    return {'status':'passed','same_building_different_meters_separated':True,'clean_and_origin_fit_seen_intersection':True,
        'strict_prior_origin_fit':True,'stability_uses_actual_distinct_origin_means':True,'future_target_perturbations_invariant':True,
        'application_ignores_targets':True,'unsupported_C3_zero_C2_pool_fallback':True,'45_days_is_half_life':True,
        'cap_and_JSON_roundtrip':True}
