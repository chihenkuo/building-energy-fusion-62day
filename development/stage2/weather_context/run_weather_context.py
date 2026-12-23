"""Fixed second-round development weather-history baselines; no held-out periods."""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='2'
import sys
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
EXP=RESEARCH/'experiments'
sys.path.insert(0,str(EXP))
from run_screen import features,enrich,metrics,rmsle,WEATHER
ROOT=RESEARCH.parent
CACHE=RESEARCH/'data_cache'
SEED=20261009
FAMILIES=['meter_weather_context','meter_weather_context_periodic','meter_weather_context_standard_clock']
# Fixed standard-time map from the official winning solution, not selected by target scores.
STANDARD_OFFSETS=[-5,0,-7,-5,-8,0,-5,-5,-5,-6,-7,-5,0,-6,-5,-5]

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def log(msg):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),msg,flush=True)

def make_weather_context(weather):
    """Compute row t from observed weather at times <= t on an hourly site grid."""
    weather=weather.loc[weather.timestamp.lt(pd.Timestamp('2016-09-01'))].copy()
    assert not weather.duplicated(['site_id','timestamp']).any()
    blocks=[]
    for site,g in weather.groupby('site_id',observed=True):
        g=g.set_index('timestamp').sort_index()
        grid=pd.date_range('2016-01-01','2016-08-31 23:00',freq='h')
        g=g.reindex(grid)
        out=pd.DataFrame({'timestamp':grid,'site_id':site})
        for col in ['air_temperature','dew_temperature']:
            v=g[col].astype('float64')
            for lag in (3,24,72):
                out[f'{col}_lag{lag}']=v.shift(lag).to_numpy()
                roll=v.rolling(lag,min_periods=max(1,lag//4))
                out[f'{col}_mean{lag}']=roll.mean().to_numpy()
                out[f'{col}_range{lag}']=(roll.max()-roll.min()).to_numpy()
                out[f'{col}_support{lag}']=v.notna().rolling(lag,min_periods=1).mean().to_numpy()
            out[f'{col}_delta24']=(v-v.shift(24)).to_numpy()
        air=g.air_temperature.astype('float64')
        for hours in (24,72):
            out[f'heating_degree_mean{hours}']=(18-air).clip(lower=0).rolling(hours,min_periods=hours//4).mean().to_numpy()
            out[f'cooling_degree_mean{hours}']=(air-18).clip(lower=0).rolling(hours,min_periods=hours//4).mean().to_numpy()
        for c in out.columns.difference(['timestamp','site_id']):
            out[c]=out[c].astype('float32')
        blocks.append(out)
    return pd.concat(blocks,ignore_index=True)

def attach(df,context,raw_weather=None):
    if raw_weather is not None:
        ids=df.original_row_id.to_numpy().copy()
        df=df.drop(columns=WEATHER).merge(raw_weather[['site_id','timestamp']+WEATHER],
               on=['site_id','timestamp'],how='left',sort=False,validate='many_to_one')
        np.testing.assert_array_equal(ids,df.original_row_id)
    ids=df.original_row_id.to_numpy().copy()
    joined=df.merge(context,on=['site_id','timestamp'],how='left',sort=False,validate='many_to_one')
    np.testing.assert_array_equal(ids,joined.original_row_id)
    x=enrich(features(df),df)
    for c in context.columns.difference(['timestamp','site_id']):
        x[c]=joined[c].to_numpy()
    return x

def check_invariants():
    # Weather after t must not change any feature at or before t.
    ts=pd.date_range('2016-01-01',periods=100,freq='h')
    w=pd.DataFrame({'timestamp':ts,'site_id':0,'air_temperature':np.arange(100,dtype=float),'dew_temperature':np.arange(100,dtype=float)/2})
    a=make_weather_context(w)
    w.loc[w.timestamp>ts[60],['air_temperature','dew_temperature']]+=1000
    b=make_weather_context(w)
    pd.testing.assert_frame_equal(a[a.timestamp<=ts[60]],b[b.timestamp<=ts[60]])
    assert a.loc[24,'air_temperature_lag24']==0
    assert abs(a.loc[23,'air_temperature_mean24']-11.5)<1e-6
    # Rows removed from the weather file must represent missing hours, not a compressed timeline.
    c=make_weather_context(w.drop(index=10))
    assert np.isnan(c.loc[34,'air_temperature_lag24'])
    return {'passed':True,'future_weather_perturbation_invariant':True,'hourly_gap_semantics':True,'known_lag_and_mean':True}

def run(tag):
    dest=HERE/tag
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError('Refusing to overwrite '+str(dest))
    dest.mkdir(parents=True,exist_ok=True)
    dump(dest/'invariants.json',check_invariants())
    params=dict(objective='regression',metric='None',n_estimators=800,num_leaves=127,
                learning_rate=.05,min_child_samples=80,colsample_bytree=.9,subsample=.8,
                subsample_freq=1,reg_lambda=2,reg_alpha=.1,n_jobs=2,verbosity=-1,
                random_state=SEED,deterministic=True,force_col_wise=True)
    required_ids=np.load(EXP/'meter_models_v1/train_row_ids.npy')
    early_ids=np.load(EXP/'meter_models_v1/early_stop_row_ids.npy')
    train=pd.read_parquet(CACHE/'train_month01_06.parquet')
    train=train.loc[train.original_row_id.isin(required_ids)].sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(train.original_row_id,required_ids)
    dev=pd.read_parquet(CACHE/'dev_month07_08.parquet')
    assert train.timestamp.max()<pd.Timestamp('2016-07-01')
    assert dev.timestamp.min()>=pd.Timestamp('2016-07-01') and dev.timestamp.max()<pd.Timestamp('2016-09-01')
    np.testing.assert_array_equal(dev.original_row_id[dev.original_row_id.isin(early_ids)],early_ids)
    weather=pd.read_csv(ROOT/'weather_train.csv',parse_dates=['timestamp'])
    context=make_weather_context(weather)
    context.to_parquet(dest/'weather_context.parquet',index=False)
    tx=attach(train,context);vx=attach(dev,context)
    y=np.log1p(train.meter_reading.to_numpy(dtype='float32'))
    vy=np.log1p(dev.meter_reading.to_numpy(dtype='float32'))
    early=dev.original_row_id.isin(early_ids).to_numpy()
    manifest={'status':'prepared','families':FAMILIES,'parameters':params,'early_stop':60,
              'train_rows':len(train),'dev_rows':len(dev),'train_id_sha256':sha(EXP/'meter_models_v1/train_row_ids.npy'),
              'early_stop_id_sha256':sha(EXP/'meter_models_v1/early_stop_row_ids.npy'),
              'script_sha256':sha(Path(__file__)),'shared_feature_source_sha256':sha(EXP/'run_screen.py'),
              'stage2_protocol_sha256':sha(HERE.parent/'protocol.json'),
              'versions':{'numpy':np.__version__,'pandas':pd.__version__,'lightgbm':lgb.__version__},
              'python':sys.executable,'features':list(tx.columns),
              'weather_context':'Native clock; only causal meteorological history, no target lags. Full hourly grids; raw missing weather preserved and support supplied; no target-based fill.',
              'standard_clock_variant':{'offsets_hours_by_site':STANDARD_OFFSETS,
                  'scope':'Replaces current raw weather and recomputes contextual features after the fixed shift. Observed-weather conditional task; not a claim of real-time weather availability.',
                  'source':'Official GEPIII rank1 standard-time offsets; exact pinned code in stage2/review/source_snapshots. No daylight-saving optimization or target-score-based shift choice.'},
              'extra_fit_targets':False,'september_december_or_2017_targets_accessed':False,
              'time':'Prepared before fitting any family','created_at':time.strftime('%Y-%m-%d %H:%M:%S')}
    dump(dest/'manifest.json',manifest)
    np.save(dest/'train_row_ids.npy',required_ids)
    np.save(dest/'early_stop_row_ids.npy',early_ids)
    predframe=dev[['original_row_id','building_id','meter','site_id','timestamp']].copy()
    predframe['target_log']=vy
    result=[]
    details=[]
    for family in FAMILIES:
        if family.endswith('standard_clock'):
            aligned=weather.copy()
            aligned['timestamp']=aligned.timestamp+pd.to_timedelta(aligned.site_id.map(dict(enumerate(STANDARD_OFFSETS))),unit='h')
            aligned_context=make_weather_context(aligned)
            aligned_context.to_parquet(dest/'standard_clock_weather_context.parquet',index=False)
            tx=attach(train,aligned_context,aligned);vx=attach(dev,aligned_context,aligned)
        pred=np.zeros(len(dev),dtype='float32')
        columns=[c for c in tx if not (family.endswith('periodic') and c in ['month','dayofyear'])]
        for meter in range(4):
            tr=train.meter.eq(meter).to_numpy();va=dev.meter.eq(meter).to_numpy();es=va&early
            x=tx.loc[tr,columns];v=vx.loc[va,columns]
            model=lgb.LGBMRegressor(**params)
            log(f'fit {family} meter {meter}, n={tr.sum()}')
            start=time.perf_counter()
            model.fit(x,y[tr],eval_set=[(vx.loc[es,columns],vy[es])],
                      eval_metric=lambda yt,yp:('rmsle_clipped',rmsle(yt,yp),False),
                      callbacks=[lgb.early_stopping(60,first_metric_only=True,verbose=False),lgb.log_evaluation(100)])
            train_seconds=time.perf_counter()-start
            model_path=dest/f'{family}_meter{meter}.txt'
            model_path.write_text(model.booster_.model_to_string(),encoding='utf-8')
            restored=lgb.Booster(model_str=model_path.read_text(encoding='utf-8'))
            np.testing.assert_allclose(model.predict(v.iloc[:100]),restored.predict(v.iloc[:100],num_threads=2),rtol=0,atol=1e-10)
            start=time.perf_counter()
            pred[va]=np.maximum(restored.predict(v,num_threads=2),0).astype('float32')
            details.append({'family':family,'meter':meter,'best_iteration':model.best_iteration_,
                            'train_seconds':train_seconds,'predict_seconds':time.perf_counter()-start,
                            'model_sha256':sha(model_path),'feature_names':columns})
            dump(dest/'meter_results.json',details)
            np.save(dest/f'{family}_partial.npy',pred)
        predframe[family]=pred
        row={'model':family,**metrics(dev,vy,pred)}
        result.append(row)
        predframe.to_parquet(dest/'dev_predictions.parquet',index=False)
        dump(dest/'results.json',result)
        log(json.dumps(row))
    manifest['status']='completed';manifest['model_count']=len(details)
    manifest['finished_at']=time.strftime('%Y-%m-%d %H:%M:%S')
    assert manifest['script_sha256']==sha(Path(__file__))
    assert manifest['shared_feature_source_sha256']==sha(EXP/'run_screen.py')
    dump(dest/'manifest.json',manifest)
    log('Second-round weather-context DEVELOPMENT complete; sealed periods not evaluated')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',default='run_v1');ap.add_argument('--check-only',action='store_true');a=ap.parse_args()
    if a.check_only:print(json.dumps(check_invariants(),indent=2))
    else:run(a.tag)
