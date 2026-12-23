"""Fixed stage-2 climate profiles and two per-meter LightGBM families."""
from pathlib import Path
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='2'
import argparse, contextlib, gc, hashlib, json, pickle, platform, sys, time, traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import lightgbm as lgb
import scipy
import sklearn
pa.set_cpu_count(2)
pa.set_io_thread_count(2)

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
EXP=RESEARCH/'experiments'
sys.path.insert(0,str(EXP))
from run_screen import ROOT,CACHE,SEED,features,enrich,metrics,rmsle,dump,log
from climate_profile import (fit_pair,predict,leave_month_out,invariant_tests,
                             TIME_NAMES,CLIMATE_NAMES,RIDGES)
BASE=EXP/'meter_models_v1'
FAMILIES=('meter_climate_features_clean','meter_climate_residual_clean')

class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,text):
        for stream in self.streams: stream.write(text);stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def idsha(ids):return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()

def read_fit():
    ids=np.load(BASE/'train_row_ids.npy',allow_pickle=False)
    # Arrow pushes the explicit ID predicate into the scan; only selected rows
    # are materialized into the training DataFrame and used by any statistic.
    frame=ds.dataset(CACHE/'train_month01_06.parquet',format='parquet').to_table(
        filter=ds.field('original_row_id').isin(ids)).to_pandas()
    frame=frame.sort_values('original_row_id').reset_index(drop=True)
    assert np.array_equal(frame.original_row_id.to_numpy(),ids)
    assert len(frame)==1156805
    assert frame.timestamp.min()>=pd.Timestamp('2016-01-01')
    assert frame.timestamp.max()<pd.Timestamp('2016-07-01')
    return frame,ids

def synthetic_test():
    rng=np.random.default_rng(SEED)
    n=2400; building=np.arange(n)%16
    months=np.repeat(np.arange(1,7),n//6)
    ts=pd.to_datetime({'year':np.full(n,2016),'month':months,'day':np.arange(n)%20+1,'hour':np.arange(n)%24})
    temp=rng.normal(15,12,n);temp[::13]=np.nan
    frame=pd.DataFrame({'building_id':building,'meter':building%4,'site_id':building%3,
        'primary_use':np.where(building%2,'Office','Education'),'timestamp':ts,
        'air_temperature':temp,'meter_reading':np.exp(rng.normal(3,.2,n))-1})
    y=np.log1p(frame.meter_reading.to_numpy())
    uses=['Education','Office']
    checks=invariant_tests(frame,y,uses)
    before=leave_month_out(frame,y,uses)
    changed=y.copy();mask=months==2;changed[mask]+=71
    after=leave_month_out(frame,changed,uses)
    for left,right in zip(before,after): assert np.array_equal(left[mask],right[mask])
    checks['actual_lmo_wrapper_heldout_label_invariance']=True
    return checks

def add_profile(x,profile):
    out=x.copy()
    for k,name in enumerate(('climate_building','climate_pool','climate_log_count')):
        out[name]=profile[:,k]
    return out

def paired(y,left,right):
    a=(y.astype('float64')-left.astype('float64'))**2
    b=(y.astype('float64')-right.astype('float64'))**2
    zero=y==0
    out={'left_rmsle':float(np.sqrt(a.mean())),'right_rmsle':float(np.sqrt(b.mean())),
         'delta_sse_left_minus_right':float((a-b).sum()),
         'zero_delta_sse':float((a[zero]-b[zero]).sum()),
         'positive_delta_sse':float((a[~zero]-b[~zero]).sum())}
    assert np.isclose(out['delta_sse_left_minus_right'],out['zero_delta_sse']+out['positive_delta_sse'],rtol=1e-10,atol=1e-7)
    return out

def run(dest,tests_only=False):
    began=time.perf_counter()
    source_paths=[HERE/'protocol.md',HERE.parent/'protocol.json',HERE/'climate_profile.py',Path(__file__),EXP/'run_screen.py',BASE/'manifest.json',BASE/'train_row_ids.npy',BASE/'early_stop_row_ids.npy']
    sources={str(p.relative_to(RESEARCH)):sha(p) for p in source_paths}
    base_manifest=json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))
    log('load exact authorized clean training IDs via Arrow predicate')
    train,ids=read_fit()
    assert idsha(ids)==base_manifest['train_id_sha256']
    y=np.log1p(train.meter_reading.to_numpy(dtype='float32'))
    uses=sorted(pd.read_csv(ROOT/'building_metadata.csv').primary_use.dropna().unique())
    assert len(uses)<31
    log('run synthetic and 24,000-row authorized real invariants')
    real_ix=np.sort(np.random.default_rng(SEED).choice(len(train),24000,replace=False))
    tests={'synthetic':synthetic_test(),'real':invariant_tests(train.iloc[real_ix],y[real_ix],uses),
           'source_hashes':sources,'python_executable':sys.executable,
           'numpy':np.__version__,'pandas':pd.__version__}
    dump(dest/'invariant_tests.json',tests)
    np.save(dest/'invariant_test_train_row_ids.npy',ids[real_ix])
    log('all leakage/cold-start/serialization invariants passed')
    if tests_only:return
    dev=pd.read_parquet(CACHE/'dev_month07_08.parquet')
    assert dev.timestamp.min()>=pd.Timestamp('2016-07-01') and dev.timestamp.max()<pd.Timestamp('2016-09-01')
    dev_ids=dev.original_row_id.to_numpy(dtype='int64')
    assert not np.isin(dev_ids,ids).any()
    vy=np.log1p(dev.meter_reading.to_numpy(dtype='float32'))
    early_ids=np.load(BASE/'early_stop_row_ids.npy',allow_pickle=False)
    early=np.searchsorted(dev_ids,early_ids)
    assert np.array_equal(dev_ids[early],early_ids)
    assert idsha(early_ids)==base_manifest['early_stop_ids_sha256']
    params=dict(base_manifest['parameters_both_families'])
    assert params['n_jobs']==2 and params['n_estimators']==800 and params['num_leaves']==127
    for name,array in [('train_row_ids',ids),('dev_row_ids',dev_ids),('early_stop_row_ids',early_ids)]:np.save(dest/(name+'.npy'),array)
    manifest={'status':'running','scope':'stage2 development only; hypothesis, not novelty claim',
        'train_rows':len(train),'dev_rows':len(dev),'train_id_sha256':idsha(ids),
        'dev_id_sha256':idsha(dev_ids),'early_stop_ids_sha256':idsha(early_ids),
        'parameters_both_families':params,'profile_ridges':RIDGES,
        'time_basis':TIME_NAMES,'climate_added_basis':CLIMATE_NAMES,
        'profile_encoding':'entire-month-excluded fit of weather imputation and all hierarchy levels',
        'source_hashes':sources,'python':sys.version,'python_executable':sys.executable,
        'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,
        'lightgbm':lgb.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,
        'cache_inputs':[{'path':str(p.relative_to(RESEARCH)),'sha256':sha(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in (CACHE/'train_month01_06.parquet',CACHE/'dev_month07_08.parquet')],
        'completed_models':[],'september_december_2017_labels_or_confirmation_predictions_accessed':False,
        'thread_ceiling':2,'gpu_used':False}
    dump(dest/'manifest.json',manifest)
    start=time.perf_counter()
    time_oof,climate_oof=leave_month_out(train,y,uses,logger=log)
    log('fit both full-sample profiles and predict all development rows')
    time_model,climate_model=fit_pair(train,y,uses)
    time_dev=predict(time_model,dev);climate_dev=predict(climate_model,dev)
    profile_seconds=time.perf_counter()-start
    for name,model in [('time_profile',time_model),('climate_profile',climate_model)]:
        path=dest/(name+'.pkl');path.write_bytes(pickle.dumps(model,protocol=5))
        assert np.array_equal(predict(model,dev.iloc[:256]),predict(pickle.loads(path.read_bytes()),dev.iloc[:256]))
    pd.DataFrame({'original_row_id':ids,'time_profile_oof':time_oof[:,0],
        'climate_profile_oof':climate_oof[:,0],'climate_pool_oof':climate_oof[:,1],
        'climate_log_count_oof':climate_oof[:,2]}).to_parquet(dest/'train_oof_profiles.parquet',index=False)
    predictions=dev[['original_row_id','building_id','meter','site_id','timestamp']].copy()
    predictions['target_log']=vy
    predictions['time_only_profile_clean']=time_dev[:,0]
    predictions['climate_profile_clean']=climate_dev[:,0]
    predictions['climate_pool_clean']=climate_dev[:,1]
    predictions['climate_log_count']=climate_dev[:,2]
    predictions.to_parquet(dest/'dev_profiles.parquet',index=False)
    existing=pd.read_parquet(BASE/'dev_predictions.parquet',columns=['original_row_id','target_log','seasonal_profile_clean','meter_lgb_clean','meter_profile_residual_clean'])
    assert np.array_equal(existing.original_row_id.to_numpy(),dev_ids)
    assert np.array_equal(existing.target_log.to_numpy(),vy)
    records=[{'model':name,**metrics(dev,vy,pred),'evaluation_scope':'all raw Jul-Aug development rows'} for name,pred in [('time_only_profile_clean',time_dev[:,0]),('climate_profile_clean',climate_dev[:,0]),('stage1_weekly_profile_clean',existing.seasonal_profile_clean.to_numpy())]]
    diagnostics={'profile_comparisons':{
        'climate_vs_matched_time':paired(vy,climate_dev[:,0],time_dev[:,0]),
        'climate_vs_stage1_weekly':paired(vy,climate_dev[:,0],existing.seasonal_profile_clean.to_numpy())}}
    dump(dest/'profile_diagnostics.json',diagnostics)
    dump(dest/'results.json',records)
    manifest['profile_fit_transform_seconds']=profile_seconds
    dump(dest/'manifest.json',manifest)
    log('pure profile metrics: '+json.dumps(records,default=str))
    values={family:np.full(len(dev),np.nan,dtype='float32') for family in FAMILIES}
    train_meter=train.meter.to_numpy();dev_meter=dev.meter.to_numpy()
    meter_records=[]
    for meter in range(4):
        ti=np.flatnonzero(train_meter==meter);vi=np.flatnonzero(dev_meter==meter)
        ev=early[dev_meter[early]==meter];local=np.searchsorted(vi,ev)
        assert np.array_equal(vi[local],ev)
        tr=train.iloc[ti];va=dev.iloc[vi]
        start=time.perf_counter()
        tx=add_profile(enrich(features(tr),tr),climate_oof[ti])
        vx=add_profile(enrich(features(va),va),climate_dev[vi])
        feature_seconds=time.perf_counter()-start
        yy=y[ti];vv=vy[vi]
        for family in FAMILIES:
            residual=family=='meter_climate_residual_clean'
            fit_y=yy-climate_oof[ti,0] if residual else yy
            eval_y=vv-climate_dev[vi,0] if residual else vv
            offset=climate_dev[ev,0] if residual else 0
            def metric(y_true,y_pred):return 'reconstructed_clipped_rmsle',rmsle(y_true+offset,y_pred+offset),False
            log(f'fit {family} meter={meter} n={len(ti):,} early={len(local):,}')
            model=lgb.LGBMRegressor(**params)
            start=time.perf_counter()
            model.fit(tx,fit_y,eval_set=[(vx.iloc[local],eval_y[local])],eval_metric=metric,
                callbacks=[lgb.early_stopping(60,first_metric_only=True,verbose=False),lgb.log_evaluation(200)])
            train_seconds=time.perf_counter()-start
            modelpath=dest/f'{family}_meter{meter}.txt'
            modelpath.write_text(model.booster_.model_to_string(),encoding='utf-8')
            restored=lgb.Booster(model_str=modelpath.read_text(encoding='utf-8'))
            assert np.allclose(model.predict(vx.iloc[:128],num_threads=2),restored.predict(vx.iloc[:128],num_threads=2),rtol=0,atol=1e-12)
            start=time.perf_counter()
            pred=model.predict(vx,num_threads=2).astype('float32')
            if residual:pred+=climate_dev[vi,0]
            pred=np.maximum(pred,0)
            assert np.isfinite(pred).all()
            prediction_seconds=time.perf_counter()-start
            values[family][vi]=pred
            rec={'family':family,'meter':meter,'train_rows':len(ti),'early_rows':len(local),
                 **metrics(va,vv,pred),'train_seconds':train_seconds,'prediction_seconds':prediction_seconds,
                 'shared_meter_feature_seconds':feature_seconds,'best_iteration':model.best_iteration_,
                 'feature_names':list(tx.columns),'model_sha256':sha(modelpath),'serialized_prediction_roundtrip_passed':True}
            meter_records.append(rec);dump(dest/'meter_results.json',meter_records)
            pd.DataFrame({'original_row_id':dev_ids[vi],'target_log':vv,family:pred}).to_parquet(dest/f'{family}_meter{meter}_predictions.parquet',index=False)
            pd.DataFrame({'feature':model.feature_name_,'gain':model.booster_.feature_importance('gain')}).sort_values('gain',ascending=False).to_csv(dest/f'{family}_meter{meter}_importance.csv',index=False)
            manifest['completed_models'].append(f'{family}_meter{meter}');dump(dest/'manifest.json',manifest)
            log(json.dumps({k:v for k,v in rec.items() if k!='feature_names'},default=str))
            del model,restored;gc.collect()
        del tx,vx,tr,va;gc.collect()
    for family in FAMILIES:
        assert np.isfinite(values[family]).all()
        predictions[family]=values[family]
        rows=[r for r in meter_records if r['family']==family]
        rec={'model':family,**metrics(dev,vy,values[family]),'train_seconds':sum(r['train_seconds'] for r in rows),
             'prediction_seconds':sum(r['prediction_seconds'] for r in rows),
             'best_iterations_by_meter':{str(r['meter']):r['best_iteration'] for r in rows},
             'evaluation_scope':'all raw Jul-Aug development rows'}
        records.append(rec)
        diagnostics[family]={baseline:paired(vy,values[family],existing[baseline].to_numpy()) for baseline in ('meter_lgb_clean','meter_profile_residual_clean')}
        diagnostics[family]['by_meter_vs_strongest']={str(m):paired(vy[dev_meter==m],values[family][dev_meter==m],existing.meter_lgb_clean.to_numpy()[dev_meter==m]) for m in range(4)}
    predictions.to_parquet(dest/'dev_predictions.parquet',index=False)
    dump(dest/'results.json',records);dump(dest/'paired_diagnostics.json',diagnostics)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in records]).to_csv(dest/'summary.csv',index=False)
    # Independent formula check against saved parquet, not the in-memory metric helper.
    saved=pd.read_parquet(dest/'dev_predictions.parquet')
    assert np.array_equal(saved.original_row_id.to_numpy(),dev_ids)
    for r in records:
        name=r['model']
        if name in saved:
            value=float(np.sqrt(np.mean(np.square(saved[name].to_numpy(dtype='float64')-saved.target_log.to_numpy(dtype='float64')))))
            assert abs(value-r['rmsle'])<1e-12
    for p in source_paths:assert sha(p)==sources[str(p.relative_to(RESEARCH))]
    artifact_paths=[p for p in dest.iterdir() if p.is_file() and p.name not in ('manifest.json','run.log')]
    manifest.update(status='completed',end_to_end_seconds=time.perf_counter()-began,
        artifact_sha256={p.name:sha(p) for p in artifact_paths},
        validation={'exact_train_and_early_ids':True,'exact_stage1_dev_ids_and_targets':True,
                    'saved_prediction_metric_recompute':True,'source_hashes_unchanged':True,
                    'all_model_unicode_roundtrips':True,'paired_sse_partitions_reconcile':True})
    dump(dest/'manifest.json',manifest)
    lines=['# Climate profile development results','',
        'All results below use the same clean January–June sample and all raw July–August rows. Development only; no future labels or confirmation predictions were accessed.','',
        '| Model | RMSLE | Zero RMSLE | Positive RMSLE |','|---|---:|---:|---:|']
    for r in records:lines.append(f"| {r['model']} | {r['rmsle']:.9f} | {r['zero_rmsle']:.9f} | {r['positive_rmsle']:.9f} |")
    lines.extend(['','Strongest stage-1 per-meter direct baseline and paired SSE differences are in `paired_diagnostics.json`. The matched time-only versus climate profile isolates the added climate basis under the same hierarchy; the LightGBM comparisons include extra preprocessing capacity and are not pure single-module ablations. Zeros do not automatically indicate faulty meters.','',f'End-to-end seconds: {manifest["end_to_end_seconds"]:.2f}. Profile fit/transform seconds: {profile_seconds:.2f}. All source hashes and serialization/row identity checks passed.'])
    (dest/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    log('STAGE2 CLIMATE COMPLETE '+json.dumps(records,default=str))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tests-only',action='store_true');ap.add_argument('--output',default='run_v1');args=ap.parse_args()
    dest=HERE/args.output
    if dest.exists() and any(dest.iterdir()):raise RuntimeError(f'Refusing overwrite: {dest}')
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'run.log').open('w',encoding='utf-8') as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout,stream)),contextlib.redirect_stderr(Tee(sys.stderr,stream)):
            try:run(dest,args.tests_only)
            except Exception as error:
                traceback.print_exc();dump(dest/'failure.json',{'error':repr(error),'when_utc':pd.Timestamp.now(tz='UTC').isoformat()});raise

if __name__=='__main__':main()
