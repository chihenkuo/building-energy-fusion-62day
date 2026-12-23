"""Narrow independent audit of completed naive baseline outputs only."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import hashlib,json,math,sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(2);pa.set_io_thread_count(2)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'stage3/naive_baselines'
RUN=SOURCE/'run_v1'
MODELS=['last_observed','seasonal_daily','seasonal_weekly','weekly_profile_28d']
META=['original_row_id','building_id','meter','site_id','timestamp']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def independent_score(y,p,keys):
    se=(np.asarray(y,dtype='float64')-np.maximum(np.asarray(p,dtype='float64'),0))**2
    count=np.bincount(keys);sse=np.bincount(keys,weights=se,minlength=len(count));valid=count>0
    return dict(rows=len(y),sse=float(se.sum()),rmsle=float(np.sqrt(se.sum()/len(y))),
        macro_building_meter_rmsle=float(np.sqrt(sse[valid]/count[valid]).mean()))

def main():
    assert not (HERE/'audit.json').exists(),'Do not overwrite prior audit'
    manifest=read(RUN/'manifest.json');receipt=read(RUN/'prediction_receipt.json')
    assert manifest['status']=='complete' and manifest['models']==MODELS
    assert manifest['train_rows']==9543337 and manifest['development_rows']==3460272
    assert receipt['development_target_columns_decoded_before_predictions']==[]
    predpath=RUN/'predictions_without_targets.parquet'
    assert pq.read_schema(predpath).names==META+MODELS
    assert sha(predpath)==manifest['predictions_sha256']==receipt['sha256']
    for path,digest in manifest['source_sha256'].items():assert sha(path)==digest,path
    paths=[Path(__file__),RUN/'manifest.json',RUN/'prediction_receipt.json',RUN/'results.json',RUN/'strata.csv',predpath,
        ROOT/'data_cache/dev_month07_08.parquet',ROOT/'data_cache/train_month01_06.parquet',
        ROOT/'stage3/preparation/full_clean_train_row_ids.npy',ROOT/'stage3/cutoff_history_preparation/run_v2/dev_row_ids.npy']
    hashes={str(p):sha(p) for p in paths}
    dump(HERE/'input_hashes_before_audit.json',dict(scope='Completed naive outputs only; no candidate tree outcomes',source_sha256=hashes,
        phase_lookup_plan='One late-August observed row from first building>=105 in meter0 and meter1, each with eligible history; independently recompute four direct phase/level values.'))
    pred=pd.read_parquet(predpath)
    raw=pd.read_parquet(ROOT/'data_cache/dev_month07_08.parquet',columns=META+['meter_reading']).sort_values('original_row_id').reset_index(drop=True)
    assert len(pred)==len(raw)==3460272 and pred.original_row_id.is_unique
    expected_ids=np.load(ROOT/'stage3/cutoff_history_preparation/run_v2/dev_row_ids.npy',allow_pickle=False)
    np.testing.assert_array_equal(pred.original_row_id.to_numpy(),expected_ids)
    for c in META:np.testing.assert_array_equal(pred[c].to_numpy(),raw[c].to_numpy(),err_msg=c)
    assert raw.timestamp.min()==pd.Timestamp('2016-07-01') and raw.timestamp.max()==pd.Timestamp('2016-08-31 23:00')
    native=raw.meter_reading.to_numpy(dtype='float32');assert np.isfinite(native).all() and (native>=0).all()
    y=np.log1p(native);keys=raw.building_id.to_numpy(dtype='int64')*4+raw.meter.to_numpy(dtype='int64')
    saved={r['model']:r for r in read(RUN/'results.json')};saved_strata=pd.read_csv(RUN/'strata.csv')
    hrs=((raw.timestamp-pd.Timestamp('2016-07-01')).dt.total_seconds()/3600).to_numpy(dtype='int64')
    masks={'all':np.ones(len(raw),bool),'zero':y==0,'positive':y>0,'July':raw.timestamp.dt.month.to_numpy()==7,
        'August':raw.timestamp.dt.month.to_numpy()==8,'days01_07':hrs<168,'days08_30':(hrs>=168)&(hrs<720),'days31_62':hrs>=720}
    masks.update({f'meter{k}':raw.meter.to_numpy()==k for k in range(4)})
    results=[];strata=[]
    for model in MODELS:
        p=pred[model].to_numpy();assert p.dtype==np.dtype('float32') and np.isfinite(p).all() and (p>=0).all()
        assert sum(manifest['support'][model]['source_counts'].values())==len(raw)
        for name,mask in masks.items():
            result=independent_score(y[mask],p[mask],keys[mask]);strata.append(dict(model=model,stratum=name,**result))
            given=saved_strata.loc[saved_strata.model.eq(model)&saved_strata.stratum.eq(name)].iloc[0]
            assert result['rows']==given.rows
            for metric in ['rmsle','macro_building_meter_rmsle']:assert abs(result[metric]-given[metric])<1e-12
            assert math.isclose(result['sse'],float(given.sse),rel_tol=1e-12,abs_tol=1e-9)
            if name=='all':
                for metric in ['rmsle','macro_building_meter_rmsle']:assert abs(result[metric]-saved[model][metric])<1e-12
                results.append(dict(model=model,**result))
    # Two metadata-selected phase examples, independent of forecast() implementation.
    clean_ids=np.load(ROOT/'stage3/preparation/full_clean_train_row_ids.npy',allow_pickle=False)
    assert len(clean_ids)==9543337 and np.all(np.diff(clean_ids)>0)
    cutoff=pd.Timestamp('2016-07-01');lookups=[]
    for meter in [0,1]:
        candidates=raw.loc[raw.meter.eq(meter)&raw.building_id.ge(105),'building_id'].sort_values().unique()
        for building in candidates:
            history=pd.read_parquet(ROOT/'data_cache/train_month01_06.parquet',columns=['original_row_id','timestamp','meter_reading'],
                filters=[('building_id','==',int(building)),('meter','==',meter)])
            history=history.loc[history.original_row_id.isin(clean_ids)].sort_values('timestamp')
            if len(history):break
        assert history.timestamp.lt(cutoff).all()
        row_index=raw.index[raw.building_id.eq(building)&raw.meter.eq(meter)][-1]
        ts=raw.loc[row_index,'timestamp'];assert ts.month==8
        z=np.log1p(history.meter_reading.to_numpy(dtype='float32'))
        hour=history.timestamp.dt.hour.to_numpy();weekday=history.timestamp.dt.weekday.to_numpy()
        same_hour=hour==ts.hour;same_weekly=same_hour&(weekday==ts.weekday())
        trailing28=history.timestamp.ge(cutoff-pd.Timedelta(days=28)).to_numpy()
        assert same_hour.any() and same_weekly.any() and (same_weekly&trailing28).any()
        expected={'last_observed':float(z[-1]),'seasonal_daily':float(z[np.flatnonzero(same_hour)[-1]]),
            'seasonal_weekly':float(z[np.flatnonzero(same_weekly)[-1]]),
            'weekly_profile_28d':float(np.float32(z[same_weekly&trailing28].astype('float64').mean()))}
        observed={model:float(pred.loc[row_index,model]) for model in MODELS}
        for model in MODELS:assert abs(expected[model]-observed[model])<=2e-6,(model,expected,observed)
        lookups.append(dict(building_id=int(building),meter=meter,forecast_timestamp=str(ts),
            forecast_row_id=int(raw.loc[row_index,'original_row_id']),eligible_history_rows=len(history),
            latest_history=str(history.timestamp.iloc[-1]),daily_source=str(history.timestamp.iloc[np.flatnonzero(same_hour)[-1]]),
            weekly_source=str(history.timestamp.iloc[np.flatnonzero(same_weekly)[-1]]),
            weekly_profile_28d_matching_observations=int((same_weekly&trailing28).sum()),expected=expected,observed=observed,
            tolerance_log_absolute=2e-6,max_absolute_difference=max(abs(expected[m]-observed[m]) for m in MODELS)))
    for path,digest in hashes.items():assert sha(path)==digest,path
    pd.DataFrame(results).to_csv(HERE/'independent_comparison.csv',index=False)
    pd.DataFrame(strata).to_csv(HERE/'independent_strata.csv',index=False)
    dump(HERE/'audit.json',dict(status='passed',all_raw_rows=3460272,exact_original_ids_and_metadata=True,
        raw_cache_targets_independently_transformed=True,models=results,strata_checks=len(strata),
        independent_phase_examples=lookups,source_sha256=hashes,
        naive_source_sha256=manifest['source_sha256'][str(SOURCE/'run_naive.py')],
        predictions_sha256=manifest['predictions_sha256'],no_candidate_tree_outputs_read=True,
        no_model_fits=True,no_fallback_tuning=True,no_sealed_sources_read=True))
    print(json.dumps({'status':'passed','rows':len(raw),'strata_checks':len(strata),'phase_examples':len(lookups),
        'scores':{r['model']:r['rmsle'] for r in results}}))

if __name__=='__main__':main()
