"""Fixed CPU baseline experiments; only Jan-Jun fit and Jul-Aug development labels.

Use --smoke for a synthetic API/serialization check, then --family catboost or
xgboost with the root-approved isolated Python. Never opens confirmation data.
"""
from pathlib import Path
import os,sys
sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parent
RESEARCH=BASE.parents[1]
EXP=RESEARCH/'experiments'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['NUMBA_NUM_THREADS']='2'
os.environ['NUMBA_CACHE_DIR']=str(BASE/'numba_cache')
import argparse,contextlib,gc,hashlib,json,platform,time,traceback
import importlib.metadata
import numpy as np
import pandas as pd
import pyarrow as pa
import catboost as cb
import xgboost as xgb
pa.set_cpu_count(2);pa.set_io_thread_count(2)
sys.path.insert(0,str(EXP))
from run_screen import features,enrich,metrics,rmsle

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def idsha(ids):return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()

def write(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.writing')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    tmp.replace(path)

def log(msg):print(time.strftime('%Y-%m-%d %H:%M:%S'),msg,flush=True)

def versions():
    result={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
            'numpy':np.__version__,'pandas':pd.__version__,'pyarrow':pa.__version__,
            'catboost':cb.__version__,'xgboost':xgb.__version__}
    result['module_files']={n:str(m.__file__) for n,m in [('numpy',np),('pandas',pd),('pyarrow',pa),('catboost',cb),('xgboost',xgb)]}
    result['distribution_metadata_versions']={n:importlib.metadata.version(n) for n in result['module_files']}
    result['metadata_version_mismatches']=[n for n in result['module_files'] if result[n]!=result['distribution_metadata_versions'][n]]
    return result

class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,text):
        for stream in self.streams:stream.write(text);stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams:stream.flush()

class ClippedLogRMSE:
    def is_max_optimal(self):return False
    def evaluate(self,approxes,target,weight):
        # The isolated runtime has no optional Numba. Vectorized arithmetic
        # avoids a Python loop over hundreds of thousands of rows per round.
        diff=np.maximum(np.asarray(approxes[0],dtype='float64'),0)-np.asarray(target,dtype='float64')
        if weight is None:return float(np.sum(diff*diff)),float(len(diff))
        w=np.asarray(weight,dtype='float64')
        return float(np.sum(diff*diff*w)),float(w.sum())
    def get_final_error(self,error,weight):return (error/max(weight,1e-38))**0.5

def xgb_metric(pred,dmatrix):return 'rmsle_clipped',rmsle(dmatrix.get_label(),pred)

def prepare_features(frame,family):
    x=enrich(features(frame),frame)
    forbidden={'target','target_log','meter_reading','original_row_id','row_id','timestamp'}
    assert not forbidden.intersection(x.columns)
    cats=[c for c in x if isinstance(x[c].dtype,pd.CategoricalDtype)]
    assert set(cats)=={'building_id','site_id','meter','primary_use','building_meter'}
    mapping={c:[str(v) for v in x[c].cat.categories] for c in cats}
    names=list(x.columns)
    if family=='catboost':
        for c in cats:x[c]=x[c].astype('object').where(x[c].notna(),'__MISSING__').map(str).astype(object)
        for c in x:
            if c not in cats:x[c]=x[c].astype('float32').replace([np.inf,-np.inf],np.nan)
        return x,cats,mapping,names
    arr=np.empty((len(x),len(names)),dtype='float32')
    for j,c in enumerate(names):
        if c in cats:
            values=x[c].cat.codes.to_numpy(dtype='float32',copy=True);values[values<0]=np.nan
        else:values=x[c].to_numpy(dtype='float32',copy=True);values[~np.isfinite(values)]=np.nan
        arr[:,j]=values
    return arr,cats,mapping,names

def train_model(family,a,y,b,vy,names,cats,cfg,dest,meter,smoke=False):
    start=time.perf_counter()
    rounds=4 if smoke else (cfg['catboost']['iterations'] if family=='catboost' else cfg['xgboost_num_boost_round'])
    if family=='catboost':
        params=dict(cfg['catboost']);params['iterations']=rounds
        if smoke:params['depth']=2
        model=cb.CatBoostRegressor(**params,eval_metric=ClippedLogRMSE())
        train=cb.Pool(a,label=y,cat_features=cats,thread_count=2)
        valid=cb.Pool(b,label=vy,cat_features=cats,thread_count=2)
        model.fit(train,eval_set=valid,use_best_model=True,early_stopping_rounds=100,verbose=100)
        fit_seconds=time.perf_counter()-start
        model_path=dest/f'meter{meter}.cbm'
        # ASCII relative name avoids native Windows Unicode filename problems.
        model.save_model(model_path.name)
        restored=cb.CatBoostRegressor();restored.load_model(model_path.name)
        check=b.iloc[:min(128,len(b))]
        original=model.predict(check,thread_count=2);roundtrip=restored.predict(check,thread_count=2)
        assert np.allclose(original,roundtrip,rtol=0,atol=1e-12)
        write(dest/f'meter{meter}_resolved_parameters.json',model.get_all_params())
        write(dest/f'meter{meter}_training_curve.json',model.get_evals_result())
        return model,model_path,fit_seconds,int(model.get_best_iteration()),True
    ftypes=['c' if c in cats else 'q' for c in names]
    train=xgb.DMatrix(a,label=y,feature_names=names,feature_types=ftypes,enable_categorical=True,nthread=2,missing=np.nan)
    valid=xgb.DMatrix(b,label=vy,feature_names=names,feature_types=ftypes,enable_categorical=True,nthread=2,missing=np.nan)
    params=dict(cfg['xgboost'])
    if smoke:params['max_depth']=2
    curve={}
    model=xgb.train(params,train,num_boost_round=rounds,evals=[(valid,'development_early')],
        custom_metric=xgb_metric,evals_result=curve,verbose_eval=100,
        callbacks=[xgb.callback.EarlyStopping(rounds=100,metric_name='rmsle_clipped',data_name='development_early',maximize=False,save_best=True)])
    fit_seconds=time.perf_counter()-start
    model_path=dest/f'meter{meter}.json';model_path.write_bytes(model.save_raw(raw_format='json'))
    restored=xgb.Booster(params={'nthread':2});restored.load_model(bytearray(model_path.read_bytes()))
    check=xgb.DMatrix(b[:min(128,len(b))],feature_names=names,feature_types=ftypes,enable_categorical=True,nthread=2)
    assert np.allclose(model.predict(check),restored.predict(check),rtol=0,atol=1e-12)
    write(dest/f'meter{meter}_resolved_parameters.json',json.loads(model.save_config()))
    write(dest/f'meter{meter}_training_curve.json',curve)
    return model,model_path,fit_seconds,int(model.best_iteration),True

def predict(model,family,x,names,cats):
    if family=='catboost':return model.predict(x,thread_count=2)
    dm=xgb.DMatrix(x,feature_names=names,feature_types=['c' if c in cats else 'q' for c in names],enable_categorical=True,nthread=2,missing=np.nan)
    return model.predict(dm)

def run(dest,family,cfg):
    started=time.perf_counter()
    fit_path=RESEARCH/'data_cache'/'train_month01_06.parquet'
    dev_path=RESEARCH/'data_cache'/'dev_month07_08.parquet'
    ids_path=EXP/'meter_models_v1'/'train_row_ids.npy'
    early_path=EXP/'meter_models_v1'/'early_stop_row_ids.npy'
    ids=np.load(ids_path);early_ids=np.load(early_path)
    assert len(ids)==cfg['expected_fit_rows'] and len(np.unique(ids))==len(ids)
    assert idsha(ids)==cfg['expected_fit_ids_raw_sha256']
    assert len(early_ids)==300000 and idsha(early_ids)==cfg['expected_early_ids_raw_sha256']
    log('Load Jan-Jun cache and select the exact saved clean row IDs')
    full=pd.read_parquet(fit_path)
    assert full.original_row_id.is_unique
    positions=pd.Index(full.original_row_id).get_indexer(ids)
    assert (positions>=0).all()
    train=full.iloc[positions].copy().reset_index(drop=True);del full,positions;gc.collect()
    assert np.array_equal(train.original_row_id.to_numpy(),ids)
    assert train.timestamp.min()>=pd.Timestamp('2016-01-01') and train.timestamp.max()<pd.Timestamp('2016-07-01')
    log('Load all raw Jul-Aug rows; no further sample or cleaning')
    dev=pd.read_parquet(dev_path)
    assert len(dev)==3460272 and dev.original_row_id.is_unique
    assert dev.timestamp.min()>=pd.Timestamp('2016-07-01') and dev.timestamp.max()<pd.Timestamp('2016-09-01')
    dev_ids=dev.original_row_id.to_numpy(dtype='int64');early=pd.Index(dev_ids).get_indexer(early_ids)
    assert (early>=0).all() and np.array_equal(dev_ids[early],early_ids)
    assert not np.isin(ids,dev_ids).any()
    y=np.log1p(train.meter_reading.to_numpy(dtype='float32'))
    vy=np.log1p(dev.meter_reading.to_numpy(dtype='float32'))
    assert np.isfinite(y).all() and np.isfinite(vy).all()
    manifest={'status':'prepared','family':family,'model':'meter_'+family+'_clean','versions':versions(),
      'train_rows':len(train),'development_rows':len(dev),'early_rows':len(early),
      'train_ids_raw_sha256':idsha(ids),'development_ids_raw_sha256':idsha(dev_ids),'early_ids_raw_sha256':idsha(early_ids),
      'input_files':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in [fit_path,dev_path,ids_path,early_path]],
      'run_screen_sha256':sha(EXP/'run_screen.py'),'script_sha256':sha(Path(__file__)),'protocol_sha256':sha(BASE/'protocol.json'),
      'stage2_protocol_sha256':sha(RESEARCH/'stage2'/'protocol.json'),
      'completed_meters':[],'september_through_december_labels_accessed':False,'2017_labels_accessed':False,
      'thread_ceiling':2,'gpu_use':False,'timing_scope':cfg['runtime_scope']}
    write(dest/'manifest.json',manifest);write(dest/'config_before_fit.json',cfg)
    np.save(dest/'train_row_ids.npy',ids);np.save(dest/'early_stop_row_ids.npy',early_ids);np.save(dest/'development_row_ids.npy',dev_ids)
    result=np.full(len(dev),np.nan,dtype='float32');records=[]
    for meter in range(4):
        ti=np.flatnonzero(train.meter.to_numpy()==meter);vi=np.flatnonzero(dev.meter.to_numpy()==meter)
        eg=early[dev.meter.to_numpy()[early]==meter];el=np.searchsorted(vi,eg)
        assert np.array_equal(vi[el],eg)
        tm=train.iloc[ti];vm=dev.iloc[vi]
        fs=time.perf_counter()
        a,cats,mapping,names=prepare_features(tm,family)
        b,vcats,vmapping,vnames=prepare_features(vm,family)
        assert names==vnames and cats==vcats and mapping==vmapping
        feature_seconds=time.perf_counter()-fs
        write(dest/f'meter{meter}_features.json',{'names':names,'categorical':cats,'category_mapping':mapping})
        np.save(dest/f'train_meter{meter}_row_ids.npy',ids[ti]);np.save(dest/f'early_meter{meter}_row_ids.npy',dev_ids[eg])
        early_x=b.iloc[el] if family=='catboost' else b[el]
        log(f'FIT {family} meter={meter} fit={len(ti):,} dev={len(vi):,} early={len(el):,} features={len(names)}')
        model,mp,seconds,best,roundtrip=train_model(family,a,y[ti],early_x,vy[eg],names,cats,cfg,dest,meter)
        ps=time.perf_counter();pred=np.maximum(predict(model,family,b,names,cats).astype('float32'),0);pred_seconds=time.perf_counter()-ps
        assert np.isfinite(pred).all() and (pred>=0).all();result[vi]=pred
        rec={'model':'meter_'+family+'_clean','meter':meter,'train_rows':len(ti),'early_rows':len(el),**metrics(vm,vy[vi],pred),
          'train_seconds':seconds,'prediction_seconds':pred_seconds,'feature_seconds':feature_seconds,'best_iteration_zero_based':best,
          'model_sha256':sha(mp),'serialized_prediction_roundtrip_passed':roundtrip,'feature_names':names,'versions':versions()}
        pp=vm[['original_row_id','building_id','meter','site_id','timestamp']].copy();pp['target_log']=vy[vi];pp[manifest['model']]=pred
        pp.to_parquet(dest/f'dev_meter{meter}_predictions.parquet',index=False)
        rec['prediction_sha256']=sha(dest/f'dev_meter{meter}_predictions.parquet')
        records.append(rec);write(dest/'meter_results.json',records)
        manifest['completed_meters'].append(meter);manifest['status']='running';write(dest/'manifest.json',manifest)
        log(json.dumps({k:rec[k] for k in ['meter','rmsle','zero_rmsle','positive_rmsle','best_iteration_zero_based','train_seconds','prediction_seconds']}))
        del tm,vm,a,b,early_x,model,pp;gc.collect()
    assert np.isfinite(result).all()
    predframe=dev[['original_row_id','building_id','meter','site_id','timestamp']].copy();predframe['target_log']=vy;predframe[manifest['model']]=result
    predframe.to_parquet(dest/'dev_predictions.parquet',index=False)
    final={'model':manifest['model'],**metrics(dev,vy,result),'train_seconds':sum(r['train_seconds'] for r in records),
      'prediction_seconds':sum(r['prediction_seconds'] for r in records),'feature_seconds':sum(r['feature_seconds'] for r in records),
      'best_iterations_by_meter':{str(r['meter']):r['best_iteration_zero_based'] for r in records},
      'all_model_roundtrips_passed':all(r['serialized_prediction_roundtrip_passed'] for r in records),
      'evaluation_scope':'All raw Jul-Aug development rows; no independent or sealed evaluation',
      'predictions_sha256':sha(dest/'dev_predictions.parquet'),'versions':versions()}
    write(dest/'results.json',[final]);write(dest/'metrics.json',final)
    manifest.update(status='completed',end_to_end_seconds=time.perf_counter()-started,predictions_sha256=final['predictions_sha256'])
    write(dest/'manifest.json',manifest);log('COMPLETE '+json.dumps(final))

def smoke(dest,cfg):
    # Only synthetic data. Confirms API/categorical/custom-metric/serialization.
    rng=np.random.default_rng(cfg['seed']);n=256
    f=pd.DataFrame({'building_id':rng.integers(0,12,n),'meter':np.tile(np.arange(4),64),'site_id':rng.integers(0,3,n),
      'primary_use':['Office']*n,'square_feet':rng.uniform(100,50000,n),'year_built':2000.,'floor_count':3.,
      'timestamp':pd.date_range('2016-01-01',periods=n,freq='h')})
    for c in ['air_temperature','cloud_coverage','dew_temperature','precip_depth_1_hr','sea_level_pressure','wind_direction','wind_speed']:
        f[c]=rng.normal(10,1,n)
    f.loc[::13,'air_temperature']=np.nan
    y=np.maximum(rng.normal(3,1,n),0).astype('float32')
    findings={}
    for family in ['catboost','xgboost']:
        fd=dest/family;fd.mkdir();os.chdir(fd)
        a,cats,mapping,names=prepare_features(f,family)
        tr=a.iloc[:200] if family=='catboost' else a[:200]
        va=a.iloc[200:] if family=='catboost' else a[200:]
        model,mp,seconds,best,rt=train_model(family,tr,y[:200],va,y[200:],names,cats,cfg,fd,0,smoke=True)
        pred=np.maximum(predict(model,family,va,names,cats),0)
        findings[family]={'passed':bool(np.isfinite(pred).all() and rt),'rows':len(pred),'roundtrip':rt,'versions':versions()}
    write(dest/'smoke_result.json',findings);log(json.dumps(findings))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--family',choices=['catboost','xgboost']);ap.add_argument('--tag');ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args();cfg=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))
    if not args.smoke and not args.family:ap.error('--family required for full fitting')
    tag=args.tag or ('synthetic_smoke_v1' if args.smoke else args.family+'_v1')
    if Path(tag).name!=tag:raise ValueError('Tag must be a local directory name')
    dest=BASE/tag
    if dest.exists():raise FileExistsError(f'Refusing existing run directory {dest}')
    dest.mkdir(parents=True);os.chdir(dest)
    write(dest/'runtime_preflight.json',versions());write(dest/'protocol_before_any_fit.json',cfg)
    with (dest/'run.log').open('w',encoding='utf-8') as logfile:
        with contextlib.redirect_stdout(Tee(sys.stdout,logfile)),contextlib.redirect_stderr(Tee(sys.stderr,logfile)):
            try:
                if args.smoke:smoke(dest,cfg)
                else:run(dest,args.family,cfg)
            except Exception as err:
                traceback.print_exc();write(dest/'failure.json',{'error':repr(err),'versions':versions(),'utc':pd.Timestamp.now(tz='UTC').isoformat()});raise

if __name__=='__main__':main()
