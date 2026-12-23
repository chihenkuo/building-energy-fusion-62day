"""Three sequential development rolling origins; one fixed per-meter baseline only."""
from pathlib import Path
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='2'
import argparse,contextlib,gc,hashlib,json,platform,sys,time,traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import lightgbm as lgb
import scipy,sklearn
pa.set_cpu_count(2);pa.set_io_thread_count(2)
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parents[1];EXP=RESEARCH/'experiments'
sys.path.insert(0,str(EXP))
from run_screen import features,enrich,metrics,rmsle,dump,log
ORIGINS=HERE/'origins_v1';BASE=EXP/'meter_models_v1'
CACHE=RESEARCH/'data_cache/train_month01_06.parquet'
CONFIG=HERE/'baseline_registry_v1.json'
FAMILY='meter_lgb_forward_baseline'
META=['original_row_id','timestamp','building_id','meter','site_id']

class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,text):
        for stream in self.streams:stream.write(text);stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams:stream.flush()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def idsha(ids):return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()

def read_rows(ids,targets=False,columns=None):
    dataset=ds.dataset(CACHE,format='parquet')
    cols=columns if columns is not None else [c for c in dataset.schema.names if targets or c!='meter_reading']
    if not targets:assert 'meter_reading' not in cols
    frame=dataset.to_table(columns=cols,filter=ds.field('original_row_id').isin(ids)).to_pandas()
    frame=frame.sort_values('original_row_id').reset_index(drop=True)
    assert np.array_equal(frame.original_row_id.to_numpy(),ids)
    return frame

def check_sources(registry):
    assert sha(CONFIG)==registry['_registry_start_sha256'],'registry changed after run started'
    assert sha(Path(__file__))==registry['runner_sha256']
    for relative,digest in registry['frozen_source_sha256'].items():
        assert sha(RESEARCH/relative)==digest,relative

def smoke(registry):
    """Metadata-only origin verification, synthetic label perturbation; no fits."""
    check_sources(registry)
    protocol=json.loads((ORIGINS/'protocol.json').read_text(encoding='utf-8'))
    frozen=json.loads((ORIGINS/'manifest.json').read_text(encoding='utf-8'))
    metadata=pd.read_parquet(CACHE,columns=META).sort_values('original_row_id').reset_index(drop=True)
    all_ids=metadata.original_row_id.to_numpy(dtype='int64')
    assert metadata.original_row_id.is_unique and np.all(np.diff(all_ids)>0)
    months=metadata.timestamp.dt.month.to_numpy()
    clean=np.load(BASE/'train_row_ids.npy',allow_pickle=False)
    clean_membership=np.isin(all_ids,clean)
    byname={o['name']:o for o in frozen['folds']};records=[]
    for definition in protocol['origin_definitions']:
        name=definition['name'];arrays={};frames={}
        for role in ('train','early_stop','score'):
            path=ORIGINS/name/(role+'_row_ids.npy')
            assert sha(path)==byname[name][role]['id_file_sha256']
            ids=np.load(path,allow_pickle=False)
            ix=np.searchsorted(all_ids,ids)
            assert np.array_equal(all_ids[ix],ids)
            assert len(ids)==byname[name][role]['rows'] and np.all(np.diff(ids)>0)
            arrays[role]=ids;frames[role]=metadata.iloc[ix]
        expected_train=all_ids[np.isin(months,definition['fit_months'])&clean_membership]
        expected_score=all_ids[months==definition['score_month']]
        pool=all_ids[months==definition['early_stop_month']]
        expected_early=np.sort(np.random.default_rng(protocol['random_seed']+definition['score_month']).choice(pool,min(300000,len(pool)),replace=False))
        assert np.array_equal(arrays['train'],expected_train)
        assert np.array_equal(arrays['early_stop'],expected_early)
        assert np.array_equal(arrays['score'],expected_score)
        assert frames['train'].timestamp.max()<frames['early_stop'].timestamp.min()
        assert frames['early_stop'].timestamp.max()<frames['score'].timestamp.min()
        for a,b in [('train','early_stop'),('train','score'),('early_stop','score')]:assert not np.intersect1d(arrays[a],arrays[b]).size
        records.append({'origin':name,'rows':{k:len(v) for k,v in arrays.items()},
            'exact_clean_fit_subset':True,'reproduced_fixed_early_sample':True,'all_raw_score_rows':True,
            'strict_fit_early_score_order':True,'role_id_sha256':{k:idsha(v) for k,v in arrays.items()}})
    sample=read_rows(np.load(ORIGINS/protocol['origin_definitions'][0]['name']/'train_row_ids.npy')[:64],targets=False)
    assert 'meter_reading' not in sample
    first=enrich(features(sample),sample)
    changed=sample.copy();changed['meter_reading']=123456789.
    second=enrich(features(changed),changed)
    pd.testing.assert_frame_equal(first,second)
    assert list(first.columns)==registry['feature_names'] and len(first.columns)==37
    yy=np.array([0.,2.]);pp=np.array([-10.,1.])
    assert abs(rmsle(yy,pp)-np.sqrt(.5))<1e-12
    del metadata,sample,first,second;gc.collect()
    return {'status':'passed','models_fitted':0,'actual_target_columns_read':[],
        'origin_checks':records,'feature_names_exactly_stage1_37':True,
        'synthetic_target_column_does_not_change_features':True,'clipped_log_rmse_formula':True,
        'all_statistics_and_models_refit_per_origin':'No fitted preprocessing exists in this baseline. The runner instantiates a new LGBMRegressor in each origin/meter and passes no init_model.',
        'source_hashes_verified':True}

def run_origin(definition,registry,dest):
    name=definition['name'];folder=dest/name;folder.mkdir()
    source=ORIGINS/name;arrays={role:np.load(source/(role+'_row_ids.npy'),allow_pickle=False) for role in ('train','early_stop','score')}
    for role,ids in arrays.items():np.save(folder/(role+'_row_ids.npy'),ids)
    log(f'{name}: load train/early targets and score features without score target column')
    train=read_rows(arrays['train'],targets=True)
    early=read_rows(arrays['early_stop'],targets=True)
    score=read_rows(arrays['score'],targets=False)
    assert set(train.timestamp.dt.month.unique())==set(definition['fit_months'])
    assert set(early.timestamp.dt.month.unique())=={definition['early_stop_month']}
    assert set(score.timestamp.dt.month.unique())=={definition['score_month']}
    assert train.timestamp.max()<early.timestamp.min() and early.timestamp.max()<score.timestamp.min()
    assert 'meter_reading' not in score
    y=np.log1p(train.meter_reading.to_numpy(dtype='float32'))
    ey=np.log1p(early.meter_reading.to_numpy(dtype='float32'))
    assert np.isfinite(y).all() and np.isfinite(ey).all()
    assert (y>=0).all() and (ey>=0).all()
    role_hashes={r:idsha(a) for r,a in arrays.items()}
    origin_manifest={'status':'running','origin':definition,'model':FAMILY,'role_id_sha256':role_hashes,
        'row_counts':{r:len(a) for r,a in arrays.items()},'parameters':registry['parameters'],
        'registry_sha256':sha(CONFIG),'completed_meters':[],
        'score_labels_loaded_after_all_models_fitted_and_predictions_saved':False}
    dump(folder/'manifest.json',origin_manifest)
    pred=np.full(len(score),np.nan,dtype='float32');meter_records=[]
    tm=train.meter.to_numpy();em=early.meter.to_numpy();sm=score.meter.to_numpy()
    for meter in range(4):
        check_sources(registry)
        ti=np.flatnonzero(tm==meter);ei=np.flatnonzero(em==meter);si=np.flatnonzero(sm==meter)
        assert len(ti) and len(ei) and len(si)
        t=time.perf_counter()
        tx=enrich(features(train.iloc[ti]),train.iloc[ti])
        ex=enrich(features(early.iloc[ei]),early.iloc[ei])
        sx=enrich(features(score.iloc[si]),score.iloc[si])
        assert list(tx.columns)==list(ex.columns)==list(sx.columns)==registry['feature_names']
        feature_seconds=time.perf_counter()-t
        # A genuinely new fit at each origin and meter: no init_model or carried model.
        model=lgb.LGBMRegressor(**registry['parameters'])
        def clipped_metric(truth,guess):return 'clipped_log_rmsle',rmsle(truth,guess),False
        log(f'{name}: fit meter={meter}, train={len(ti):,}, early={len(ei):,}, score={len(si):,}')
        t=time.perf_counter()
        model.fit(tx,y[ti],eval_set=[(ex,ey[ei])],eval_metric=clipped_metric,
            callbacks=[lgb.early_stopping(60,first_metric_only=True,verbose=False),lgb.log_evaluation(200)])
        train_seconds=time.perf_counter()-t
        modelpath=folder/f'{FAMILY}_meter{meter}.txt'
        modelpath.write_text(model.booster_.model_to_string(),encoding='utf-8')
        restored=lgb.Booster(model_str=modelpath.read_text(encoding='utf-8'))
        assert np.allclose(model.predict(sx.iloc[:128],num_threads=2),restored.predict(sx.iloc[:128],num_threads=2),rtol=0,atol=1e-12)
        t=time.perf_counter()
        score_pred=np.maximum(model.predict(sx,num_threads=2).astype('float32'),0)
        assert np.isfinite(score_pred).all()
        prediction_seconds=time.perf_counter()-t;pred[si]=score_pred
        # This checkpoint intentionally has no target; score labels are opened later.
        pd.DataFrame({'original_row_id':arrays['score'][si],FAMILY:score_pred}).to_parquet(folder/f'score_meter{meter}_predictions_without_targets.parquet',index=False)
        early_pred=np.maximum(model.predict(ex,num_threads=2).astype('float32'),0)
        row={'meter':meter,'train_rows':len(ti),'early_stop_rows':len(ei),'score_rows':len(si),
             'early_stop_rmsle':rmsle(ey[ei],early_pred),'best_iteration':model.best_iteration_,
             'feature_seconds':feature_seconds,'train_seconds':train_seconds,'prediction_seconds':prediction_seconds,
             'model_sha256':sha(modelpath),'model_unicode_roundtrip':True,'new_estimator_without_init_model':True}
        meter_records.append(row);dump(folder/'meter_training_results.json',meter_records)
        pd.DataFrame({'feature':model.feature_name_,'gain':model.booster_.feature_importance('gain')}).sort_values('gain',ascending=False).to_csv(folder/f'meter{meter}_importance.csv',index=False)
        origin_manifest['completed_meters'].append(meter);dump(folder/'manifest.json',origin_manifest)
        log(json.dumps(row))
        del tx,ex,sx,model,restored;gc.collect()
    assert np.isfinite(pred).all()
    unscored=score[META].copy();unscored[FAMILY]=pred
    unscored.to_parquet(folder/'score_predictions_without_targets.parquet',index=False)
    log(f'{name}: all 4 models frozen and predictions saved; now load score labels for evaluation')
    target=read_rows(arrays['score'],targets=True,columns=['original_row_id','meter_reading'])
    sy=np.log1p(target.meter_reading.to_numpy(dtype='float32'))
    assert np.isfinite(sy).all() and (sy>=0).all()
    predictions=unscored.copy();predictions['target_log']=sy
    predictions.to_parquet(folder/'score_predictions.parquet',index=False)
    result={'model':FAMILY,'origin':name,**metrics(score,sy,pred),
        'evaluation_scope':'All raw score-month rows; retrospective training-period development only',
        'train_seconds':sum(r['train_seconds'] for r in meter_records),
        'prediction_seconds':sum(r['prediction_seconds'] for r in meter_records),
        'best_iterations_by_meter':{str(r['meter']):r['best_iteration'] for r in meter_records}}
    fit_keys=train.building_id.to_numpy(dtype='int64')*4+tm
    score_keys=score.building_id.to_numpy(dtype='int64')*4+sm
    cold=~np.isin(score_keys,fit_keys)
    result['support_strata']={name:{'n':int(mask.sum()),'rmsle':rmsle(sy[mask],pred[mask])} for name,mask in [('cold_start',cold),('known_pair',~cold)]}
    error=np.square(sy.astype('float64')-pred.astype('float64'))
    result['macro_building_meter_rmsle']=float(np.sqrt(pd.DataFrame({'key':score_keys,'sq':error}).groupby('key').sq.mean()).mean())
    result['squared_log_error_sum']=float(error.sum())
    assert abs(np.sqrt(error.mean())-result['rmsle'])<1e-12
    assert np.isclose(sum(error[sm==m].sum() for m in range(4)),error.sum(),rtol=1e-12)
    saved=pd.read_parquet(folder/'score_predictions.parquet')
    assert np.array_equal(saved.original_row_id.to_numpy(),arrays['score'])
    assert np.array_equal(saved.target_log.to_numpy(),sy)
    assert np.array_equal(saved[FAMILY].to_numpy(),pred)
    for row in meter_records:
        meter=row['meter'];ix=sm==meter
        row.update(score_rmsle=rmsle(sy[ix],pred[ix]),score_zero_rmsle=rmsle(sy[ix&(sy==0)],pred[ix&(sy==0)]),score_positive_rmsle=rmsle(sy[ix&(sy>0)],pred[ix&(sy>0)]))
    dump(folder/'meter_results.json',meter_records);dump(folder/'results.json',[result])
    check_sources(registry)
    origin_manifest.update(status='completed',score_labels_loaded_after_all_models_fitted_and_predictions_saved=True,
        artifacts_sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'},
        validation={'exact_role_ids':True,'strict_train_early_score_time_order':True,'new_estimator_each_meter':True,
            'all_raw_score_rows_retained':True,'all_models_unicode_roundtrip':True,'saved_prediction_metric_recomputed':True,
            'score_labels_not_used_for_training_earlystopping_or_feature_preparation':True})
    dump(folder/'manifest.json',origin_manifest)
    log('ORIGIN COMPLETE '+json.dumps(result))
    return result

def run(dest,smoke_only=False):
    started=time.perf_counter();registry_bytes=CONFIG.read_bytes()
    registry=json.loads(registry_bytes.decode('utf-8'))
    registry['_registry_start_sha256']=hashlib.sha256(registry_bytes).hexdigest()
    assert registry['model']==FAMILY and registry['parameters']['n_jobs']==2
    assert registry['parameters']==json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))['parameters_both_families']
    versions={name:module.__version__ for name,module in [('numpy',np),('pandas',pd),('pyarrow',pa),('lightgbm',lgb),('scipy',scipy),('sklearn',sklearn)]}
    for name,version in versions.items():assert version==registry['module_versions'][name],(name,version)
    log('run metadata-only ID/month/refit-boundary smoke before any model fitting')
    checks=smoke(registry);dump(dest/'smoke.json',checks)
    log('SMOKE PASS: all 3 origins, exact IDs, disjoint months, 37 features and no target-derived preprocessing')
    if smoke_only:return
    protocol=json.loads((ORIGINS/'protocol.json').read_text(encoding='utf-8'))
    source_cache_info={'sha256':sha(CACHE),'bytes':CACHE.stat().st_size,'mtime_ns':CACHE.stat().st_mtime_ns}
    manifest={'status':'running','purpose':registry['purpose'],'model':FAMILY,'registry_sha256':sha(CONFIG),
        'runner_sha256':sha(Path(__file__)),'source_sha256':registry['frozen_source_sha256'],
        'module_versions':versions,'python_executable':sys.executable,'python':sys.version,'platform':platform.platform(),
        'cache':source_cache_info,'completed_origins':[],'models_per_origin':4,'cpu_threads':2,'gpu':False,
        'september_and_later_accessed':False,'no_profiles_gates_target_lags_or_extra_models':True}
    dump(dest/'manifest.json',manifest)
    records=[]
    for definition in protocol['origin_definitions']:
        records.append(run_origin(definition,registry,dest));gc.collect()
        manifest['completed_origins'].append(definition['name']);dump(dest/'manifest.json',manifest)
        dump(dest/'results.json',records)
    total_n=sum(r['n'] for r in records);total_sse=sum(r['squared_log_error_sum'] for r in records)
    aggregate={'score_rows':total_n,'row_pooled_rmsle':float(np.sqrt(total_sse/total_n)),
               'equal_origin_mean_rmsle':float(np.mean([r['rmsle'] for r in records])),
               'interpretation':'Baseline descriptive summary only. Relative-improvement admission requires a separately frozen candidate evaluated on these exact origins.'}
    dump(dest/'aggregate.json',aggregate)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in records]).to_csv(dest/'summary.csv',index=False)
    check_sources(registry)
    assert sha(CACHE)==source_cache_info['sha256'] and CACHE.stat().st_mtime_ns==source_cache_info['mtime_ns']
    manifest.update(status='completed',end_to_end_seconds=time.perf_counter()-started,aggregate=aggregate,
        final_source_hash_validation=True,origin_manifest_sha256={o['name']:sha(dest/o['name']/'manifest.json') for o in protocol['origin_definitions']})
    dump(dest/'manifest.json',manifest)
    log('ROLLING BASELINE COMPLETE '+json.dumps(aggregate))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke-only',action='store_true');parser.add_argument('--output',default='baseline_v1');args=parser.parse_args()
    dest=HERE/args.output
    if dest.exists():raise RuntimeError(f'Refusing to overwrite {dest}')
    dest.mkdir(parents=True)
    with (dest/'run.log').open('w',encoding='utf-8') as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout,stream)),contextlib.redirect_stderr(Tee(sys.stderr,stream)):
            try:run(dest,args.smoke_only)
            except Exception as error:
                traceback.print_exc();dump(dest/'failure.json',{'error':repr(error),'utc':pd.Timestamp.now(tz='UTC').isoformat()});raise

if __name__=='__main__':main()
