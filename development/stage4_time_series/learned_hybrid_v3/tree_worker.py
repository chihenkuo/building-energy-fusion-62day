"""Re-fit LGB127 entirely before each historical calibration origin."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import sys,argparse,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
SOURCE=RESEARCH/'external_candidates/cu_bems'
sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(RESEARCH/'stage3/forward_validation_runner'))
import preparation_adapter as main_features
from feature_adapter import build_features as external_features
from external_estimator import source_parameters
import pyarrow as pa

def prior_data(panel,meter):
    manifest=read(panel/'manifest.json');cat=pd.read_parquet(panel/'catalog.parquet')
    y=np.load(panel/'past_log.npy',mmap_mode='r');mask=np.load(panel/'past_mask.npy',mmap_mode='r');ids=np.load(panel/'past_row_ids.npy',mmap_mode='r')
    chosen=cat.loc[cat.meter.eq(meter)].reset_index(drop=True);sel=chosen.series_index.to_numpy();s,t=np.where(mask[sel]);ix=sel[s]
    meta=pd.DataFrame({'original_row_id':ids[ix,t],'building_id':chosen.building_id.to_numpy()[s],'meter':chosen.meter.to_numpy()[s],
      'site_id':chosen.site_id.to_numpy()[s],'timestamp':pd.Timestamp(manifest['history_start'])+pd.to_timedelta(t,unit='h')})[META]
    order=np.argsort(meta.original_row_id.to_numpy());meta=meta.iloc[order].reset_index(drop=True);target=np.asarray(y[ix,t])[order]
    need(meta.timestamp.lt(pd.Timestamp(manifest['origin'])).all() and meta.original_row_id.is_unique,'Unsafe tree training population')
    # Source ASHRAE selector samples at most300k historical rows across meters.
    cutoff=y.shape[1]-672;es_ids=np.asarray(ids[:,cutoff:][mask[:,cutoff:]],dtype='int64');es_ids.sort()
    if len(es_ids)>300000:es_ids=np.sort(np.random.default_rng(20261009).choice(es_ids,300000,replace=False))
    return meta,target,es_ids

def make_features(dataset,meta,end):
    need(list(meta)==META,'Bad metadata projection')
    if dataset=='main':
        static=pd.read_csv(RESEARCH.parent/'building_metadata.csv')
        check=static.set_index('building_id').site_id.loc[meta.building_id].to_numpy();np.testing.assert_array_equal(check,meta.site_id)
        fields=['building_id','primary_use','square_feet','year_built','floor_count']
        raw=meta.merge(static[fields],on='building_id',how='left',sort=False,validate='many_to_one')
        np.testing.assert_array_equal(raw.original_row_id,meta.original_row_id)
        for c in main_features.WEATHER:raw[c]=np.nan
        weather=pd.read_csv(RESEARCH.parent/'weather_train.csv',usecols=['site_id','timestamp']+main_features.WEATHER,parse_dates=['timestamp'])
        weather.timestamp+=pd.to_timedelta(weather.site_id.map(dict(enumerate(main_features.OFFSETS))),unit='h')
        weather=weather.loc[weather.timestamp.lt(pd.Timestamp(end))]
        context=main_features.load_weather_helper(RESEARCH)(weather,grid_start='2016-01-01',grid_end_exclusive=pd.Timestamp(end))
        return main_features.attach(raw[main_features.INPUT],context,weather,tuple(sorted(static.primary_use.dropna().unique())))
    binding=read(SOURCE/'local_calendar_temperature_v1/release_v1.json');contract=read(binding['contract'])
    streams=pd.DataFrame(contract['stream_map']).iloc[meta.building_id.to_numpy()].reset_index(drop=True)
    projected=pd.DataFrame({'row_id':meta.original_row_id.to_numpy(),'timestamp_source':meta.timestamp.to_numpy(),
      'stream_id':streams.stream_id.to_numpy(),'floor':streams.floor.to_numpy(),'load_type':streams.load_type.to_numpy()})
    weather=pd.read_csv(binding['weather'],parse_dates=['timestamp'])
    weather=weather.loc[weather.timestamp.lt(pd.Timestamp(end))]
    return external_features(projected,weather,contract,include_context=True)

def fit_predict(tx,y,vx,vy,px,out,*,cap=9999,patience=60):
    import lightgbm as lgb
    need(lgb.__version__=='4.7.0','Wrong LightGBM version')
    params=source_parameters('lgb',127,seed=20261009,rounds=cap)
    metric=lambda yt,yp:('rmsle_clipped',float(np.sqrt(np.mean((np.asarray(yt,dtype='float64')-np.maximum(yp,0))**2))),False)
    def progress(env):
        if (env.iteration+1)%100==0:print('ROUND',env.iteration+1,flush=True)
    progress.order=20
    selector=lgb.LGBMRegressor(**params)
    selector.fit(tx,y,eval_set=[(vx,vy)],eval_metric=metric,callbacks=[lgb.early_stopping(patience,first_metric_only=True,verbose=False),progress])
    rounds=int(selector.best_iteration_);need(1<=rounds<=cap,'Bad selected rounds')
    (out/'selector.txt').write_text(selector.booster_.model_to_string(num_iteration=rounds),encoding='utf-8')
    write(out/'selection_curve.json',selector.evals_result_)
    return rounds,params,selector

def refit_predict(dataset,x,y,px,rounds,out):
    import lightgbm as lgb
    seeds=[20261009] if dataset=='main' else [20261009,20261010,20261011]
    predictions=[]
    for seed in seeds:
        params=source_parameters('lgb',127,seed=seed,rounds=rounds)
        model=lgb.LGBMRegressor(**params);print('REFIT',seed,'ROUNDS',rounds,flush=True);model.fit(x,y)
        path=out/f'model_seed{seed}.txt';path.write_text(model.booster_.model_to_string(),encoding='utf-8')
        restored=lgb.Booster(model_str=path.read_text(encoding='utf-8'))
        p=np.maximum(restored.predict(px,num_threads=2),0)
        np.testing.assert_allclose(p[:256],np.maximum(model.predict(px.iloc[:256],num_threads=2),0),rtol=0,atol=1e-12)
        predictions.append(p)
    return np.mean(predictions,axis=0),seeds

def run(case,meter,out):
    started=time.perf_counter();out.mkdir(parents=True,exist_ok=False);panel=Path(case['panel']);manifest=read(panel/'manifest.json');verify(manifest['artifact_pins'])
    meta,y,es_ids=prior_data(panel,meter);origin=pd.Timestamp(manifest['origin']);cut=origin-pd.Timedelta(days=28)
    future=pd.read_parquet(panel/'future_mapping.parquet');future=future.loc[future.meter.eq(meter)].reset_index(drop=True)
    x=make_features(case['dataset'],meta,origin);px=make_features(case['dataset'],future[META],origin+pd.Timedelta(hours=1488))
    need(list(x)==list(px),'Feature mismatch');inner=meta.timestamp.lt(cut).to_numpy();early=meta.timestamp.ge(cut).to_numpy()
    if case['dataset']=='main':early = early & meta.original_row_id.isin(es_ids).to_numpy()
    need(inner.any() and early.any() and not (inner&early).any(),'Invalid selector partitions')
    write(out/'fit_spec.json',{'dataset':case['dataset'],'outer_origin':case['outer_origin'],'inner_origin':str(origin),
      'selector_train_end_exclusive':str(cut),'refit_train_end_exclusive':str(origin),'calibration_end_exclusive':manifest['calibration_end_exclusive'],
      'meter':meter,'inner_rows':int(inner.sum()),'early_rows':int(early.sum()),'refit_rows':len(y),'prediction_rows':len(future),
      'feature_columns':list(x),'cpu_threads':2,'calibration_targets_available':False,'outer_targets_available':False,
      'difference_from_parent':'Main early-stopping rows inherit fixed cleaned-history mask; parent raw inner-ES included excluded early site0 readings. Main cap300k across all meters, external uses all preceding28day observed rows.'})
    rounds,params,_=fit_predict(x.loc[inner],y[inner],x.loc[early],y[early],px,out)
    p,seeds=refit_predict(case['dataset'],x,y,px,rounds,out)
    need(np.isfinite(p).all(),'Invalid forecast')
    frame=future.copy();frame['prediction_log']=p;frame.to_parquet(out/'predictions.parquet',index=False)
    write(out/'result.json',{'status':'COMPLETE_NESTED_LGB127_FORECAST','case':case,'meter':meter,'selected_rounds':rounds,
      'selector_plus_refit_fits':1+len(seeds),'refit_seeds':seeds,'ensemble':'Clip each seed then arithmetic mean, matching original outer expert.','wall_seconds':time.perf_counter()-started,'serialization_verified':True,
      'prediction_sha256':sha(out/'predictions.parquet'),'calibration_targets_read':False,'outer_targets_read':False})
    print('COMPLETE',case['dataset'],case['inner_origin'],meter,flush=True)

if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--meter',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    run(read(a.case),a.meter,a.output)
