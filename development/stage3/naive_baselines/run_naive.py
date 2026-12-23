"""Fixed simple history baselines. Write predictions before opening dev targets."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse, hashlib, json, time, sys
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2); pa.set_io_thread_count(2)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
META=['original_row_id','building_id','meter','site_id','timestamp']
MODELS=['last_observed','seasonal_daily','seasonal_weekly','weekly_profile_28d']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
    return h.hexdigest()

def write(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')

def keyed(frame, table, keys):
    index=pd.MultiIndex.from_frame(frame[keys]) if len(keys)>1 else pd.Index(frame[keys[0]])
    assert table.index.is_unique
    return table.reindex(index).to_numpy(dtype='float64')

def forecast(history, meta, cutoff):
    h=history.loc[history.timestamp.lt(cutoff)].copy()
    assert not h.empty and not h[['building_id','meter','timestamp']].duplicated().any()
    assert np.isfinite(h.meter_reading).all() and h.meter_reading.ge(0).all()
    h=h.sort_values(['timestamp','original_row_id'])
    h['z']=np.log1p(h.meter_reading.to_numpy(dtype='float32'))
    h['hour']=h.timestamp.dt.hour.astype('int16')
    h['how']=(h.timestamp.dt.weekday*24+h.timestamp.dt.hour).astype('int16')
    d=meta.copy(); d['hour']=d.timestamp.dt.hour.astype('int16')
    d['how']=(d.timestamp.dt.weekday*24+d.timestamp.dt.hour).astype('int16')
    pair=['building_id','meter']
    pairall=h.groupby(pair,observed=True).z.mean()
    pair30=h.loc[h.timestamp.ge(cutoff-pd.Timedelta(days=30))].groupby(pair,observed=True).z.mean()
    meterall=h.groupby('meter',observed=True).z.mean()
    backfills=[keyed(d,pair30,pair),keyed(d,pairall,pair),keyed(d,meterall,['meter'])]
    out=meta.copy();support={}
    for model in MODELS:
        if model=='weekly_profile_28d':
            sub=h.loc[h.timestamp.ge(cutoff-pd.Timedelta(days=28))]
            stats=sub.groupby(pair+['how'],observed=True).z.mean()
            pred=keyed(d,stats,pair+['how'])
            direct_age=None
        else:
            keys=pair+([] if model=='last_observed' else ['hour'] if model=='seasonal_daily' else ['how'])
            last=h.drop_duplicates(keys,keep='last').set_index(keys)
            pred=keyed(d,last.z,keys)
            # Audit source age at the fixed origin, never at a refreshed future origin.
            age=(cutoff-last.timestamp).dt.total_seconds()/3600
            direct_age=keyed(d,age,keys)
            assert (direct_age[np.isfinite(direct_age)]>0).all()
        used=np.full(len(d),'direct',dtype='U16')
        for label,back in zip(['pair30','pairall','meterall'],backfills):
            use=~np.isfinite(pred)&np.isfinite(back)
            pred[use]=back[use];used[use]=label
        assert np.isfinite(pred).all() and (pred>=0).all()
        out[model]=pred.astype('float32')
        support[model]={'source_counts':pd.Series(used).value_counts().to_dict()}
        if direct_age is not None:
            valid=np.isfinite(direct_age)
            support[model]['direct_source_age_hours_at_cutoff']={
                'min':float(direct_age[valid].min()),'max':float(direct_age[valid].max()),
                'older_than_168h_rows':int(np.sum(direct_age[valid]>168))}
    return out,support

def score(meta,y,p):
    se=(np.asarray(y,dtype='float64')-np.asarray(p,dtype='float64'))**2
    g=pd.DataFrame({'b':meta.building_id.to_numpy(),'m':meta.meter.to_numpy(),'se':se})
    return {'rows':len(y),'sse':float(se.sum()),'rmsle':float(np.sqrt(se.mean())),
            'macro_building_meter_rmsle':float(np.sqrt(g.groupby(['b','m'],observed=True).se.mean()).mean())}

def synthetic_check():
    c=pd.Timestamp('2016-07-01')
    hist=pd.DataFrame({'original_row_id':[1,2,3,4], 'building_id':[1]*4,'meter':[0]*4,
        'timestamp':pd.to_datetime(['2016-06-23 23:00','2016-06-24 00:00','2016-06-30 23:00','2016-07-01 00:00']),
        'meter_reading':[3.,7.,15.,999.]})
    meta=pd.DataFrame({'original_row_id':[7,8,9], 'building_id':[1,1,2],'meter':[0,0,0], 'site_id':[0]*3,
        'timestamp':pd.to_datetime(['2016-07-01 00:00','2016-07-07 23:00','2016-07-08 00:00'])})
    p,s=forecast(hist,meta,c)
    z=np.log1p(np.array([3,7,15],dtype='float32'))
    np.testing.assert_allclose(p.last_observed,[z[2],z[2],z.mean()],rtol=1e-6)
    np.testing.assert_allclose(p.seasonal_weekly,[z[1],z[2],z.mean()],rtol=1e-6)
    np.testing.assert_allclose(p.weekly_profile_28d,[z[1],(z[0]+z[2])/2,z.mean()],rtol=1e-6)
    hist.loc[3,'meter_reading']=0
    pd.testing.assert_frame_equal(p,forecast(hist,meta,c)[0])
    assert s['last_observed']['source_counts']=={'direct':2,'meterall':1}
    assert score(meta,np.zeros(3),np.array([1.,2.,3.]))['sse']==14
    return {'strict_cutoff':True,'weekly_phase':True,'profile_mean':True,'cold_fallback':True,'metric':True}

def main(tag):
    checks=synthetic_check()
    assert Path(tag).name==tag
    dest=HERE/tag;dest.mkdir(exist_ok=False)
    start=time.perf_counter();cutoff=pd.Timestamp('2016-07-01')
    trainp=ROOT/'data_cache/train_month01_06.parquet'
    devp=ROOT/'data_cache/dev_month07_08.parquet'
    idp=ROOT/'stage3/preparation/full_clean_train_row_ids.npy'
    sources=[Path(__file__),HERE/'protocol.json',trainp,devp,idp]
    frozen={str(p):sha(p) for p in sources};write(dest/'freeze_before_prediction.json',frozen)
    ids=np.load(idp);h=pd.read_parquet(trainp,columns=META+['meter_reading'])
    pos=pd.Index(h.original_row_id).get_indexer(ids);assert (pos>=0).all()
    h=h.iloc[pos].copy();assert np.array_equal(h.original_row_id,ids) and len(h)==9543337
    assert h.timestamp.lt(cutoff).all() and h.original_row_id.is_unique
    d=pd.read_parquet(devp,columns=META).sort_values('original_row_id').reset_index(drop=True)
    assert len(d)==3460272 and d.original_row_id.is_unique
    assert d.timestamp.ge(cutoff).all() and d.timestamp.lt('2016-09-01').all()
    p,support=forecast(h,d,cutoff)
    assert p[META].equals(d[META])
    p.to_parquet(dest/'predictions_without_targets.parquet',index=False)
    write(dest/'prediction_receipt.json',{'development_target_columns_decoded_before_predictions':[],
        'sha256':sha(dest/'predictions_without_targets.parquet'),'support':support,'synthetic_checks':checks})
    # The only development-target read occurs after all four predictions are fixed.
    actual=pd.read_parquet(devp,columns=['original_row_id','meter_reading']).set_index('original_row_id').reindex(d.original_row_id)
    assert np.isfinite(actual.meter_reading).all() and actual.meter_reading.ge(0).all()
    y=np.log1p(actual.meter_reading.to_numpy(dtype='float32'))
    results=[];strata=[]
    days=((d.timestamp-cutoff).dt.total_seconds()/86400).to_numpy()
    masks={'all':np.ones(len(d),dtype=bool),'zero':y==0,'positive':y>0,
        'July':d.timestamp.dt.month.to_numpy()==7,'August':d.timestamp.dt.month.to_numpy()==8,
        'days01_07':days<7,'days08_30':(days>=7)&(days<30),'days31_62':days>=30}
    masks.update({f'meter{m}':d.meter.to_numpy()==m for m in range(4)})
    for model in MODELS:
        results.append({'model':model,**score(d,y,p[model].to_numpy())})
        for group,mask in masks.items():
            strata.append({'model':model,'stratum':group,**score(d.loc[mask],y[mask],p.loc[mask,model].to_numpy())})
    pd.DataFrame(results).to_csv(dest/'comparison.csv',index=False)
    pd.DataFrame(strata).to_csv(dest/'strata.csv',index=False)
    for source,digest in frozen.items():assert sha(source)==digest,source
    write(dest/'results.json',results)
    write(dest/'manifest.json',{'status':'complete','scope':'Reused development; standard forecasting comparators, no tuning',
        'train_rows':len(h),'development_rows':len(d),'models':MODELS,'source_sha256':frozen,
        'predictions_sha256':sha(dest/'predictions_without_targets.parquet'),'synthetic_checks':checks,
        'support':support,'seconds':time.perf_counter()-start,'sealed_labels_read':False,'gpu':False,
        'versions':{'executable':sys.executable,'numpy':np.__version__,'pandas':pd.__version__,'pyarrow':pa.__version__}})
    print(json.dumps(results),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);args=ap.parse_args();main(args.tag)
