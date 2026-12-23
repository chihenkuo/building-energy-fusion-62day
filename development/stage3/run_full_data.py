"""Paired full-JanJun development fits; fixed original IDs/cleaning and no sealed scores."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
import sys
import argparse
import gc
import hashlib
import json
import time
import contextlib
import traceback
import numpy as np
import pandas as pd
import lightgbm as lgb
import pyarrow as pa
pa.set_cpu_count(2);pa.set_io_thread_count(2)

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
EXP=RESEARCH/'experiments'
WEATHER_MODULE=RESEARCH/'stage2/weather_context/run_weather_context.py'
sys.path.insert(0,str(WEATHER_MODULE.parent))
from run_weather_context import attach,make_weather_context,STANDARD_OFFSETS
from run_screen import features,enrich,metrics,rmsle
CACHE=RESEARCH/'data_cache'
BASE=EXP/'meter_models_v1'
FAMILIES=['full_meter_lgb_native','full_meter_lgb_standard_clock_context']


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def log(msg):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),msg,flush=True)


class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,text):
        for s in self.streams:s.write(text);s.flush()
        return len(text)
    def flush(self):
        for s in self.streams:s.flush()


def run(dest,check_only=False):
    started=time.perf_counter()
    environment=json.loads((RESEARCH/'stage2/environment.json').read_text(encoding='utf-8'))
    for name,module in [('numpy',np),('pandas',pd),('lightgbm',lgb),('pyarrow',pa)]:
        assert module.__version__==environment['modules'][name]['version'],name
    idfile=HERE/'preparation/full_clean_train_row_ids.npy'
    full_ids=np.load(idfile,allow_pickle=False)
    sample_ids=np.load(BASE/'train_row_ids.npy',allow_pickle=False)
    early_ids=np.load(BASE/'early_stop_row_ids.npy',allow_pickle=False)
    assert np.all(np.diff(full_ids)>0) and np.isin(sample_ids,full_ids).all()
    # Check exact cleaning on metadata before any target load.
    meta=pd.read_parquet(CACHE/'train_month01_06.parquet',columns=['original_row_id','timestamp','building_id','meter'])
    assert len(meta)==9898185
    bad=meta.building_id.eq(1099)|(meta.building_id.le(104)&meta.meter.eq(0)&meta.timestamp.lt(pd.Timestamp('2016-05-20')))
    expected=meta.loc[~bad].sort_values('original_row_id').original_row_id.to_numpy(dtype='int64')
    np.testing.assert_array_equal(expected,full_ids)
    assert meta.timestamp.max()<pd.Timestamp('2016-07-01')
    checks={'metadata_only_exact_cleaning_check':True,'sample_subset_of_full':True,'full_rows':len(full_ids),
            'sample_rows':len(sample_ids),'excluded_rows':int(bad.sum()),'target_columns_read':[]}
    dump(dest/'metadata_preflight.json',checks)
    if check_only:
        log(json.dumps(checks));return
    del meta,expected,bad;gc.collect()
    params=json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))['parameters_both_families']
    assert params['n_jobs']==2 and params['n_estimators']==800 and params['random_state']==20261009
    paths=[Path(__file__),HERE/'full_data_protocol.json',idfile,BASE/'train_row_ids.npy',
           BASE/'early_stop_row_ids.npy',BASE/'manifest.json',EXP/'run_screen.py',WEATHER_MODULE,
           RESEARCH/'stage2/environment.json',RESEARCH/'stage2/requirements.lock.txt',
           RESEARCH.parent/'building_metadata.csv',RESEARCH.parent/'weather_train.csv',
           CACHE/'train_month01_06.parquet',CACHE/'dev_month07_08.parquet',
           HERE/'preparation/manifest.json',HERE/'preparation/prepare_full_train_ids.py']
    frozen={str(p):sha(p) for p in paths}
    cache_stats={str(p):{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
                 for p in (CACHE/'train_month01_06.parquet',CACHE/'dev_month07_08.parquet')}
    def verify_sources():
        for p,digest in frozen.items():assert sha(Path(p))==digest,p
        for p,stat in cache_stats.items():
            current=Path(p).stat()
            assert current.st_size==stat['bytes'] and current.st_mtime_ns==stat['mtime_ns'],p
    manifest={'status':'prepared','families':FAMILIES,'parameters':params,'early_stopping_rounds':60,
              'source_sha256':frozen,'input_cache_stats':cache_stats,'python':sys.executable,
              'versions':{'numpy':np.__version__,'pandas':pd.__version__,'lightgbm':lgb.__version__,'pyarrow':pa.__version__},
              'created_at':time.strftime('%Y-%m-%d %H:%M:%S'),'completed_models':[],
              'full_training_rows':len(full_ids),'sample_training_rows':len(sample_ids),
              'scope':'Expanded fit-data learning curve on reused development labels. Not a module gain or untouched test.',
              'september_and_later_target_files_accessed':False,'gpu_used':False}
    dump(dest/'manifest.json',manifest)
    np.save(dest/'train_row_ids.npy',full_ids);np.save(dest/'early_stop_row_ids.npy',early_ids)
    log('load full authorized Jan-Jun training targets and reused Jul-Aug development')
    train=pd.read_parquet(CACHE/'train_month01_06.parquet')
    train=train.loc[train.original_row_id.isin(full_ids)].sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(train.original_row_id,full_ids)
    dev=pd.read_parquet(CACHE/'dev_month07_08.parquet')
    assert len(dev)==3460272 and dev.original_row_id.is_unique
    assert dev.timestamp.min()>=pd.Timestamp('2016-07-01') and dev.timestamp.max()<pd.Timestamp('2016-09-01')
    assert train.timestamp.max()<dev.timestamp.min()
    early=dev.original_row_id.isin(early_ids).to_numpy()
    np.testing.assert_array_equal(dev.original_row_id[early],early_ids)
    y=np.log1p(train.meter_reading.to_numpy(dtype='float32'))
    vy=np.log1p(dev.meter_reading.to_numpy(dtype='float32'))
    assert np.isfinite(y).all() and np.isfinite(vy).all()
    weather=pd.read_csv(RESEARCH.parent/'weather_train.csv',parse_dates=['timestamp'])
    aligned=weather.copy()
    aligned.timestamp=aligned.timestamp+pd.to_timedelta(aligned.site_id.map(dict(enumerate(STANDARD_OFFSETS))),unit='h')
    context=make_weather_context(aligned)
    context.to_parquet(dest/'standard_clock_context.parquet',index=False)
    predframe=dev[['original_row_id','building_id','meter','site_id','timestamp']].copy()
    predframe['target_log']=vy
    fit_keys=np.unique(train.building_id.to_numpy(dtype='int64')*4+train.meter.to_numpy())
    score_keys=dev.building_id.to_numpy(dtype='int64')*4+dev.meter.to_numpy()
    cold=~np.isin(score_keys,fit_keys)
    np.save(dest/'dev_row_ids.npy',dev.original_row_id.to_numpy(dtype='int64'))
    records=[];details=[]
    for family in FAMILIES:
        pred=np.full(len(dev),np.nan,dtype='float32')
        for meter in range(4):
            tr=train.meter.eq(meter).to_numpy();va=dev.meter.eq(meter).to_numpy();es=va&early
            local_early=early[va]
            tt=train.loc[tr];vv=dev.loc[va]
            feature_start=time.perf_counter()
            if family=='full_meter_lgb_native':
                tx=enrich(features(tt),tt);vx=enrich(features(vv),vv)
            else:
                tx=attach(tt,context,aligned);vx=attach(vv,context,aligned)
            assert list(tx.columns)==list(vx.columns)
            feature_seconds=time.perf_counter()-feature_start
            model=lgb.LGBMRegressor(**params)
            verify_sources()
            log(f'fit {family} meter{meter};train={int(tr.sum()):,},early={int(es.sum()):,},features={len(tx.columns)}')
            start=time.perf_counter()
            model.fit(tx,y[tr],eval_set=[(vx.loc[local_early],vy[es])],
                      eval_metric=lambda yt,yp:('rmsle_clipped',rmsle(yt,yp),False),
                      callbacks=[lgb.early_stopping(60,first_metric_only=True,verbose=False),lgb.log_evaluation(100)])
            fit_seconds=time.perf_counter()-start
            path=dest/f'{family}_meter{meter}.txt'
            path.write_text(model.booster_.model_to_string(),encoding='utf-8')
            restored=lgb.Booster(model_str=path.read_text(encoding='utf-8'))
            np.testing.assert_allclose(model.predict(vx.iloc[:128],num_threads=2),restored.predict(vx.iloc[:128],num_threads=2),rtol=0,atol=1e-12)
            start=time.perf_counter()
            guess=np.maximum(restored.predict(vx,num_threads=2),0).astype('float32')
            assert np.isfinite(guess).all()
            pred[va]=guess
            row={'family':family,'meter':meter,'best_iteration':model.best_iteration_,
                 'train_rows':int(tr.sum()),'feature_seconds':feature_seconds,'train_seconds':fit_seconds,
                 'prediction_seconds':time.perf_counter()-start,'features':list(tx.columns),
                 'model_sha256':sha(path),'serialization_roundtrip_passed':True,**metrics(vv,vy[va],guess)}
            details.append(row);dump(dest/'meter_results.json',details)
            part=vv[['original_row_id','building_id','meter','site_id','timestamp']].copy()
            part['target_log']=vy[va];part[family]=guess
            part.to_parquet(dest/f'{family}_meter{meter}_predictions.parquet',index=False)
            manifest['status']='running';manifest['completed_models'].append(f'{family}_meter{meter}')
            dump(dest/'manifest.json',manifest)
            log(json.dumps({k:row[k] for k in ('family','meter','rmsle','zero_rmsle','positive_rmsle','best_iteration')}))
            del model,restored,tx,vx,tt,vv,part;gc.collect()
        assert np.isfinite(pred).all()
        predframe[family]=pred
        row={'model':family,**metrics(dev,vy,pred)}
        row['support_strata']={name:{'n':int(mask.sum()),'rmsle':rmsle(vy[mask],pred[mask]) if mask.any() else None}
                              for name,mask in [('cold_start',cold),('known_pair',~cold)]}
        group_mse=pd.DataFrame({'key':score_keys,'sq':(vy.astype('float64')-pred.astype('float64'))**2}).groupby('key').sq.mean()
        row['macro_building_meter_rmsle']=float(np.sqrt(group_mse).mean())
        records.append(row);dump(dest/'results.json',records)
        predframe.to_parquet(dest/'dev_predictions.parquet',index=False)
        log('FAMILY COMPLETE '+json.dumps(row))
        verify_sources()
    saved=pd.read_parquet(dest/'dev_predictions.parquet')
    np.testing.assert_array_equal(saved.original_row_id,dev.original_row_id)
    np.testing.assert_array_equal(saved.target_log,vy)
    for r in records:
        independent=float(np.sqrt(np.mean((saved[r['model']].to_numpy(dtype='float64')-vy.astype('float64'))**2)))
        assert abs(independent-r['rmsle'])<1e-12
    verify_sources()
    manifest.update(status='completed',end_to_end_seconds=time.perf_counter()-started,
                    finished_at=time.strftime('%Y-%m-%d %H:%M:%S'),
                    saved_prediction_formula_check=True,source_hashes_unchanged=True,
                    predictions_sha256=sha(dest/'dev_predictions.parquet'))
    dump(dest/'manifest.json',manifest)
    log('FULL DATA DEVELOPMENT COMPLETE')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tag',default='full_data_v1');parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();dest=HERE/args.tag
    if dest.exists():raise RuntimeError('Refusing to overwrite '+str(dest))
    dest.mkdir(parents=True)
    with (dest/'run.log').open('w',encoding='utf-8') as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout,stream)),contextlib.redirect_stderr(Tee(sys.stderr,stream)):
            try:run(dest,args.check_only)
            except Exception as error:
                traceback.print_exc();dump(dest/'failure.json',{'error':repr(error),'when':time.strftime('%Y-%m-%d %H:%M:%S')});raise
