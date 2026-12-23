"""Recompute every weather-derived feature from an explicit weather scenario."""
import sys,importlib.util
from prepare import ROOT,HERE,RESEARCH,MAIN_COLS,EXT_COLS,need,read,sha,verify,load_weather
import numpy as np
import pandas as pd

def load_module(name,path):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def load_tree_weather(paths):
    # Rebuild legacy tree features from their original precision, not rounded feature exports.
    out=load_weather(paths);source=RESEARCH/'external_candidates/cu_bems'
    manifest=source/'weather_2018_2019_v1/manifest.json';m=read(manifest)
    old=source/'hourly_2018_v1/weather_hourly_2018.csv.gz';new=source/'weather_2018_2019_v1/era5_2019.json'
    pins={str(manifest):sha(manifest),str(old):m['original_2018_weather_sha256'],str(new):m['raw_2019_sha256']}
    verify(pins);need(sha(paths['external'])==m['feature_sha256'],'Weather manifest/export mismatch')
    a=pd.read_csv(old,parse_dates=['timestamp_local_assumed']).rename(columns={'timestamp_local_assumed':'timestamp'})
    b=pd.DataFrame(read(new)['hourly']).rename(columns={'time':'timestamp'});b.timestamp=pd.to_datetime(b.timestamp)
    joined=pd.concat([a,b],ignore_index=True);joined['site_id']=0
    out['external']=joined[['site_id','timestamp']+EXT_COLS]
    return out,pins

def main_weather_features(weather,origin,sites):
    helper=load_module('weather_scenario_context',RESEARCH/'stage3/forward_validation_plan/weather_context_v2.py')
    origin=pd.Timestamp(origin);end=origin+pd.Timedelta(hours=1488)
    context=helper.make_weather_context(weather,grid_start='2016-01-01',grid_end_exclusive=end)
    idx=pd.MultiIndex.from_product([sites,pd.date_range(origin,end,freq='h',inclusive='left')],names=['site_id','timestamp'])
    x=weather.set_index(['site_id','timestamp'])[MAIN_COLS].reindex(idx).reset_index()
    for c in MAIN_COLS:x[c+'_missing']=x[c].isna().astype('int8')
    x['heating_degree_18']=(18-x.air_temperature).clip(lower=0).astype('float32')
    x['cooling_degree_18']=(x.air_temperature-18).clip(lower=0).astype('float32')
    x['dew_gap']=(x.air_temperature-x.dew_temperature).astype('float32')
    x['wind_sin']=np.sin(x.wind_direction*np.pi/180).astype('float32')
    x['wind_cos']=np.cos(x.wind_direction*np.pi/180).astype('float32')
    return x.merge(context,on=['site_id','timestamp'],how='left',sort=False,validate='one_to_one')

def main_patch(x,meta,weather_features):
    cols=list(weather_features.columns.difference(['site_id','timestamp']))
    need(set(cols)<=set(x),'Weather feature contract mismatch')
    joined=meta[['site_id','timestamp']].merge(weather_features,on=['site_id','timestamp'],how='left',sort=False,validate='many_to_one')
    pd.testing.assert_frame_equal(meta[['site_id','timestamp']].reset_index(drop=True),joined[['site_id','timestamp']])
    result=x.copy()
    for col in cols:result[col]=joined[col].to_numpy().astype(x[col].dtype)
    return result,cols

def external_features(meta,weather,contract,origin):
    source=RESEARCH/'external_candidates/cu_bems'
    helper=load_module('weather_scenario_external',source/'weather_features.py')
    feature=load_module('weather_scenario_external_features',source/'feature_adapter.py')
    w=helper.make_external_weather_features(weather[['timestamp']+EXT_COLS],contract,start=origin,
        end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=1488))
    return feature.build_features(meta,w,contract,include_context=True)

def scenario_weather(raw,future,origin):
    origin=pd.Timestamp(origin)
    need(future.timestamp.ge(origin).all() and future.timestamp.lt(origin+pd.Timedelta(hours=1488)).all(),'Future scenario boundary')
    prior=raw.loc[raw.timestamp.lt(origin)].copy()
    out=pd.concat([prior,future[list(raw)]],ignore_index=True)
    need(not out.duplicated(['site_id','timestamp']).any(),'Repeated weather keys')
    return out
