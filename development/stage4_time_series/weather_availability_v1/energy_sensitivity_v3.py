"""Fixed-checkpoint weather-availability stress test; zero new energy-model fits."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import argparse,gc,datetime,importlib.metadata
from prepare import *
from tree_features import main_weather_features,main_patch,scenario_weather,external_features,load_module,load_tree_weather
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
SOURCE=RESEARCH/'external_candidates/cu_bems'
ARMS=['reference_observed','blend_observed','reference_climatology','blend_climatology']

def freeze():
    done=read(ROOT/'preparation_completion_v1.json');checks=read(ROOT/'tree_feature_checks_v1.json')
    need(checks['status']=='PASS_SEVEN_ORIGIN_WEATHER_FEATURE_REPLAY','Unverified feature replacement')
    verify(checks['pins']);verify(done['artifact_pins'])
    bindings={'main':RESEARCH/'stage3/local_calendar_temperature/release_v1.json',
        'external':SOURCE/'local_calendar_temperature_v1/release_v1.json'}
    packets={k:read(p) for k,p in bindings.items()};pins={**read(ROOT/'input_release_v1.json')['pins'],**done['artifact_pins'],**checks['pins']}
    for p in [*bindings.values(),ROOT/'preparation_completion_v1.json',ROOT/'tree_feature_checks_v1.json',ROOT/'energy_sensitivity_v3.py',ROOT/'score_energy_v3.py',HERE/'score_sequence_family.py',HERE/'analyse_fixed_history_blends_v1.py',HERE/'fixed_history_blends_v1/main_scoring_v1/summary.json',HERE/'fixed_history_blends_v1/external_scoring_v1/summary.json',HERE/'fixed_history_blends_v1/external_scoring_v1/per_origin_metrics.json']:
        pins[str(p)]=sha(p)
    for p in [RESEARCH/'stage3/forward_validation_plan/weather_context_v2.py']+[SOURCE/name for name in ['monthly_target_store.py','feature_adapter.py','weather_features.py','external_metrics.py','score_external.py','paired_block_bootstrap.py','energy_application_diagnostics.py']]:pins[str(p)]=sha(p)
    jobs=[]
    for item in done['outputs']:
        dataset,origin=item['dataset'],item['origin'];b=packets[dataset];job={**item,'models':[]}
        refs=[r for r in b['references'] if r['origin']==origin and (dataset=='main' or r['method']=='reference')]
        for ref in refs:need(sha(ref['path'])==ref['sha256'],'Changed original predictions');pins[ref['path']]=ref['sha256']
        job['references']=refs
        hist_root=HERE/('history_baselines_v1' if dataset=='main' else 'external_history_baselines_v1')
        hc=read(hist_root/'prediction_completion.json');hist=next(x for x in hc['predictions'] if x['origin']==origin and x['arm']=='weekly_mean28d')
        need(sha(hist['path'])==hc['prediction_pins'][hist['path']],'Changed history forecast')
        job['history']=hist['path'];pins[hist['path']]=sha(hist['path']);pins[str(hist_root/'prediction_completion.json')]=sha(hist_root/'prediction_completion.json')
        if dataset=='main':
            manifests=[Path(p) for p in b['input_sha256'] if Path(p).name=='manifest.json' and Path(p).parent.name=='prepared' and Path(p).parent.parent.name==origin]
            need(len(manifests)==1,'Ambiguous prepared origin');manifest=manifests[0];m=read(manifest)
            need(sha(manifest)==b['input_sha256'][str(manifest)],'Changed prepared manifest');pins[str(manifest)]=sha(manifest)
            job['prepared_manifest']=str(manifest)
            for ref in refs:
                folder=Path(ref['path']).parent;receipt=read(folder/'receipt.json')
                need(receipt['status']=='COMPLETED_FIXED_ROUND_REFIT' and not receipt['outer_targets_available'],'Invalid main fixed checkpoint')
                job['models'].append({'meter':ref['meter'],'path':str(folder/'model.txt'),'rounds':receipt['rounds']})
                for p in [folder/'model.txt',folder/'receipt.json']:pins[str(p)]=sha(p)
        else:
            job['contract']=b['contract'];pins[b['contract']]=b['input_sha256'][b['contract']]
            for load in ['AC','Light','Plug']:
                for seed in [20261009,20261010,20261011]:
                    folder=Path(refs[0]['path']).parent/'lgb_127_context'/f'{load}_seed{seed}'
                    receipt=read(folder/'receipt.json');model=folder/'model.txt'
                    need(receipt['status']=='COMPLETED_REFIT' and not receipt['outer_labels_available'],'Invalid external fixed checkpoint')
                    need(sha(model)==receipt['model_sha256'],'Changed external model')
                    job['models'].append({'load':load,'seed':seed,'path':str(model),'rounds':receipt['rounds']})
                    for p in [model,folder/'receipt.json']:pins[str(p)]=sha(p)
        jobs.append(job)
    verify(pins)
    write(ROOT/'energy_release_v3.json',{'status':'FROZEN_SEVEN_ORIGIN_WEATHER_AVAILABILITY_SENSITIVITY','pins':pins,'jobs':jobs,
        'created_at':datetime.datetime.now().astimezone().isoformat(),'arms':ARMS,
        'packages':{p:importlib.metadata.version(p) for p in ['lightgbm','numpy','pandas','pyarrow']},
        'checkpoint_count':sum(len(j['models']) for j in jobs),'new_model_fits':0,'cpu_threads':1,
        'intervention':'Replace all future weather variables and recompute all weather-derived features; preserve past weather, calendar/static features, checkpoints and equal half log ensemble. Ineligible history uses scenario-matched tree prediction.',
        'evaluation':'All seven paired forecast files before energy scores. Replay original observed-weather predictions on every row. Same-source method sensitivity, not climatology-trained model evaluation or prospective deployment evidence.',
        'selection':'Fixed recipe without energy outcome selection; reused development origins; no final test.',
        'final_test_read':False,'novelty_claim':False})
    print('FROZEN',sha(ROOT/'energy_release_v3.json'),flush=True)

def check_release(digest):
    need(sha(ROOT/'energy_release_v3.json')==digest,'Changed energy sensitivity release')
    r=read(ROOT/'energy_release_v3.json');verify(r['pins'])
    for p,v in r['packages'].items():need(importlib.metadata.version(p)==v,'Changed package:'+p)
    return r

def predict(digest):
    import lightgbm as lgb
    r=check_release(digest);paths,_=sources();raws,_=load_tree_weather(paths)
    dest=ROOT/'energy_predictions_v3';dest.mkdir(exist_ok=False);reports=[];pins={}
    for job in r['jobs']:
        dataset,origin=job['dataset'],job['origin'];raw=raws[dataset]
        print('PREDICTING_FIXED_WEATHER_SCENARIOS',dataset,origin,flush=True)
        future=pd.read_parquet(Path(job['output'])/'future_weather.parquet');scenario=scenario_weather(raw,future,origin)
        refs=[pd.read_parquet(i['path']) if dataset=='main' else pd.read_csv(i['path'],float_precision='round_trip') for i in job['references']]
        key='original_row_id' if dataset=='main' else 'row_id'
        base=pd.concat(refs,ignore_index=True).sort_values(key).reset_index(drop=True)
        blocks=[]
        if dataset=='main':
            manifest=Path(job['prepared_manifest']);m=read(manifest);role=m['roles']['score_raw']
            meta=pd.read_parquet(manifest.parent/role['metadata']['path']);x=pd.read_parquet(manifest.parent/role['features']['path'])
            for col,cat in m['feature_contract']['categoricals'].items():
                codes=x[col].to_numpy()
                need(codes.dtype==np.dtype('int32') and (codes>=-1).all() and (codes<len(cat['values'])).all(),'Invalid stored category code')
                x[col]=pd.Categorical.from_codes(codes,categories=cat['values'],ordered=cat['ordered'])
            weather_features=main_weather_features(scenario,origin,job['sites'])
            for spec in job['models']:
                selected=np.flatnonzero(meta.meter.to_numpy()==spec['meter']);model=lgb.Booster(model_str=Path(spec['path']).read_text(encoding='utf-8'))
                need(model.num_trees()==spec['rounds'] and model.feature_name()==list(x),'Main model contract changed')
                for begin in range(0,len(selected),65536):
                    ix=selected[begin:begin+65536];xb=x.iloc[ix].reset_index(drop=True);mb=meta.iloc[ix].reset_index(drop=True)
                    new,_=main_patch(xb,mb,weather_features)
                    old_p=np.maximum(model.predict(xb,num_threads=1,num_iteration=spec['rounds']),0).astype('float32')
                    new_p=np.maximum(model.predict(new,num_threads=1,num_iteration=spec['rounds']),0).astype('float32')
                    blocks.append(pd.DataFrame({key:mb[key],'reference_observed':old_p,'reference_climatology':new_p}))
                print('MODEL_REPLAY_AND_SCENARIO',dataset,origin,spec['meter'],flush=True)
            del x,meta,weather_features;gc.collect()
            p=pd.concat(blocks,ignore_index=True).sort_values(key).reset_index(drop=True)
        else:
            contract=read(job['contract']);helper=load_module('scenario_metadata',SOURCE/'monthly_target_store.py')
            meta=helper.metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
            observed=external_features(meta,raw,contract,origin);changed=external_features(meta,scenario,contract,origin)
            oldp=np.zeros((3,len(meta)));newp=np.zeros((3,len(meta)))
            for spec in job['models']:
                ix=np.flatnonzero(meta.load_type.to_numpy()==spec['load']);model=lgb.Booster(model_str=Path(spec['path']).read_text(encoding='utf-8'))
                need(model.num_trees()==spec['rounds'] and model.feature_name()==list(observed),'External model contract changed')
                seed=spec['seed']-20261009
                oldp[seed,ix]=np.maximum(model.predict(observed.iloc[ix],num_threads=1,num_iteration=spec['rounds']),0)
                newp[seed,ix]=np.maximum(model.predict(changed.iloc[ix],num_threads=1,num_iteration=spec['rounds']),0)
            p=pd.DataFrame({key:meta[key],'reference_observed':oldp.mean(0),'reference_climatology':newp.mean(0)}).sort_values(key).reset_index(drop=True)
        np.testing.assert_array_equal(base[key],p[key])
        np.testing.assert_allclose(p.reference_observed,base.prediction_log,rtol=0,atol=0 if dataset=='main' else 1e-12)
        history=pd.read_parquet(job['history']).sort_values(key).reset_index(drop=True)
        np.testing.assert_array_equal(history[key],p[key]);eligible=history.sequence_eligible.to_numpy()
        need(history.loc[eligible,'prediction_log'].notna().all() and history.loc[~eligible,'prediction_log'].isna().all(),'Changed history eligibility')
        for condition in ['observed','climatology']:
            reference=p['reference_'+condition].to_numpy(dtype='float64')
            h=np.where(eligible,history.prediction_log,reference)
            p['blend_'+condition]=(reference+h)/2
            np.testing.assert_array_equal(p.loc[~eligible,'blend_'+condition],reference[~eligible])
        need(np.isfinite(p[ARMS].to_numpy()).all(),'Nonfinite predictions')
        path=dest/f'{dataset}_{origin}.parquet';p.to_parquet(path,index=False);pins[str(path)]=sha(path)
        reports.append({'dataset':dataset,'origin':origin,'path':str(path),'rows':len(p),'original_prediction_max_difference':float(np.max(np.abs(p.reference_observed-base.prediction_log))),
            'mean_abs_log_prediction_change':float(np.mean(np.abs(p.reference_climatology-p.reference_observed)))})
        print('COMPLETE_WEATHER_SCENARIO_FORECASTS',reports[-1],flush=True)
    write(ROOT/'energy_prediction_completion_v3.json',{'status':'COMPLETE_SEVEN_PAIRED_WEATHER_SCENARIO_FORECASTS',
        'release_sha256':digest,'predictions':reports,'prediction_pins':pins,'energy_targets_read':False,'new_model_fits':0})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','predict']);p.add_argument('--sha256');a=p.parse_args()
    if a.action=='freeze':freeze()
    else:predict(a.sha256)
