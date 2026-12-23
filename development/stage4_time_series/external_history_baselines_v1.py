"""Unchanged28-day rules on CU-BEMS; native daily energy and peak diagnostics."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import argparse,sys,datetime
import pyarrow as pa
from history_baselines_v1 import predict_history, ARMS, checks
from panel import *
SOURCE=RESEARCH/'external_candidates/cu_bems'
sys.path.insert(0,str(SOURCE))
from monthly_target_store import metadata_grid
from external_metrics import score_observations, equal_origin_primary
from score_external import load_score_targets
from paired_block_bootstrap import paired_block_bootstrap
from energy_application_diagnostics import daily_rows,summarize_daily,daily_intervals
ORIGINS=['2019-01-01','2019-04-01','2019-07-01','2019-10-01']
DEST=HERE/'external_history_baselines_v1'


def freeze():
    DEST.mkdir(exist_ok=False)
    binding=SOURCE/'local_calendar_temperature_v1/release_v1.json'
    need(sha(binding)=='d11bc179eccacbd50e74fb4baa3d1a39703b9aa4c7ff232ad23de97ab4ef3d3c','External binding changed')
    r=read(binding)
    pins={str(binding):sha(binding),str(Path(__file__).resolve()):sha(__file__)}
    for f in [HERE/'history_baselines_v1.py',HERE/'panel.py',HERE/'score_sequence_family.py']:
        pins[str(f)]=sha(f)
    for name in ['monthly_target_store.py','external_metrics.py','score_external.py','paired_block_bootstrap.py','energy_application_diagnostics.py']:
        f=SOURCE/name;pins[str(f)]=sha(f)
    for origin in ORIGINS:
        f=HERE/'external_v1/prepared'/origin/'manifest.json'
        pins[str(f)]=sha(f);pins.update(read(f)['artifact_pins'])
    pins.update(r['input_sha256'])
    write(DEST/'synthetic_checks.json',checks())
    write(DEST/'release_v1.json',{'status':'FROZEN_EXTERNAL_HISTORY_MATCHED_BASELINES','pins':pins,
        'binding':str(binding),'origins':ORIGINS,'arms':ARMS,
        'created_at':datetime.datetime.now().astimezone().isoformat(),
        'protocol':'Exact unchanged main672hour aggregation rules,1488hour horizon,external sequence eligibility and fixedLGBfallback. All12forecasts precede scoring. Report every arm.',
        'application_metrics':'Complete24hour stream-day energy and peak MAE;paired7day block intervals;one physical building. No control or savings claim.',
        'main_results_already_inspected':True,'external_candidate_results_available_at_freeze':False,
        'final_test_read':False,'novelty_claim':False})
    print('FROZEN',sha(DEST/'release_v1.json'),flush=True)


def predict(digest):
    release=read(DEST/'release_v1.json');need(sha(DEST/'release_v1.json')==digest,'Changed release');verify(release['pins'])
    root=DEST/'predictions';root.mkdir(exist_ok=False);predictions=[];pins={}
    for origin in ORIGINS:
        panel=HERE/'external_v1/prepared'/origin;cat=pd.read_parquet(panel/'catalog.parquet')
        indices=cat.loc[cat.sequence_eligible,'series_index'].to_numpy()
        arrays=predict_history(np.load(panel/'past_log.npy',mmap_mode='r')[indices,-CONTEXT:],
                               np.load(panel/'past_mask.npy',mmap_mode='r')[indices,-CONTEXT:])
        meta=pd.read_parquet(panel/'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
        loc=pd.Index(indices).get_indexer(meta.series_index);eligible=loc>=0
        for arm,array in arrays.items():
            values=np.full(len(meta),np.nan);values[eligible]=array[loc[eligible],meta.horizon_hour.to_numpy()[eligible]]
            frame=pd.DataFrame({'row_id':meta.original_row_id,'prediction_log':values,'sequence_eligible':eligible})
            out=root/f'{origin}_{arm}.parquet';frame.to_parquet(out,index=False);pins[str(out)]=sha(out)
            predictions.append({'origin':origin,'arm':arm,'path':str(out),'eligible_rows':int(eligible.sum()),'fallback_rows':int((~eligible).sum())})
        print('PREDICTED',origin,flush=True)
    write(DEST/'prediction_completion.json',{'status':'COMPLETE12EXTERNAL_HISTORY_BASELINE_PREDICTIONS',
        'release_sha256':digest,'predictions':predictions,'prediction_pins':pins,'outer_targets_read':False})


def score(digest):
    release=read(DEST/'release_v1.json');need(sha(DEST/'release_v1.json')==digest,'Changed release');verify(release['pins'])
    done=read(DEST/'prediction_completion.json')
    need(done['status']=='COMPLETE12EXTERNAL_HISTORY_BASELINE_PREDICTIONS' and len(done['predictions'])==12 and done['release_sha256']==digest,'Incomplete predictions')
    verify(done['prediction_pins']);binding=read(release['binding']);contract=read(binding['contract']);old=read(binding['original_per_origin_metrics'])
    dest=DEST/'scoring_v1';dest.mkdir(exist_ok=False)
    methods=['reference','seasonal']+ARMS;reports={m:[] for m in methods};errors={m:{} for m in methods};daily={};drows=[];access={};source_pins={}
    for origin in ORIGINS:
        meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON));preds={}
        for method in ['reference','seasonal']:
            item=next(i for i in binding['references'] if i['origin']==origin and i['method']==method)
            need(sha(item['path'])==item['sha256'],'Changed reference');source_pins[item['path']]=item['sha256']
            preds[method]=pd.read_csv(item['path'],float_precision='round_trip')
            np.testing.assert_array_equal(preds[method].row_id,meta.row_id)
        for arm in ARMS:
            item=next(i for i in done['predictions'] if i['origin']==origin and i['arm']==arm)
            frame=pd.read_parquet(item['path']);np.testing.assert_array_equal(frame.row_id,meta.row_id)
            eligible=frame.sequence_eligible.to_numpy()
            need(frame.loc[eligible,'prediction_log'].notna().all() and frame.loc[~eligible,'prediction_log'].isna().all(),'Bad fallback')
            preds[arm]=pd.DataFrame({'row_id':meta.row_id,'prediction_log':np.where(eligible,frame.prediction_log,preds['reference'].prediction_log)})
        target,access[origin]=load_score_targets(binding['stores'],contract,origin=origin)
        for method,p in preds.items():
            report,scored=score_observations(meta,target,p);report['origin']=origin;reports[method].append(report);errors[method][origin]=scored
            if method in ['reference','seasonal']:
                previous=next(v for v in old[method] if v['origin']==origin)
                for k in ['n','rmsle_kw','macro_stream_rmsle_kw','mae_kw','rmse_kw','missing_target_rows']:
                    np.testing.assert_allclose(report[k],previous[k],rtol=1e-11,atol=1e-11)
            frame,coverage=daily_rows(scored);daily[origin,method]=frame
            drows.append({'origin':origin,'method':method,**coverage,**summarize_daily(frame)})
        print('SCORED',origin,flush=True)
    metrics={m:{'equal_origin_rmsle_kw':equal_origin_primary(reports[m]),
        'equal_origin_macro_rmsle_kw':float(np.mean([x['macro_stream_rmsle_kw'] for x in reports[m]])),
        'equal_origin_mae_kw':float(np.mean([x['mae_kw'] for x in reports[m]])),
        'equal_origin_rmse_kw':float(np.mean([x['rmse_kw'] for x in reports[m]]))} for m in methods}
    contrasts={m:{b:paired_block_bootstrap(errors[b],errors[m]) for b in ['reference','seasonal']} for m in ARMS}
    energy_contrasts={m:{b:daily_intervals(daily,b,m) for b in ['reference','seasonal']} for m in ARMS}
    df=pd.DataFrame(drows);df.to_csv(dest/'daily_metrics_by_origin.csv',index=False)
    daymetrics=df.groupby('method')[['daily_energy_mae_kwh','daily_peak_mae_kw']].mean().reset_index().to_dict('records')
    write(dest/'per_origin_metrics.json',reports);write(dest/'target_access.json',access)
    write(dest/'summary.json',{'status':'COMPLETE_EXTERNAL_HISTORY_AND_ENERGY_BASELINE_COMPARISON',
        'equal_origin_metrics':metrics,'paired_weekly_block_comparisons':contrasts,
        'equal_origin_daily_metrics':daymetrics,'daily_energy_peak_comparisons':energy_contrasts,
        'all12predictions_preceded_scoring':True,'release_sha256':digest,'reference_prediction_pins':source_pins,
        'physical_buildings':1,'final_test_read':False,'novelty_claim':False,'model_fits':0,
        'limitations':['Previously inspected external cohort;onebuilding120correlatedsubmeters.',
            'Daily endpoints exclude incomplete24hourdays;nozeroimputation.','Streampeaks arenotcoincidentwholebuildingpeak;nocontrolbenefitsclaimed.',
            'Samehistory as neural models;weatherinputnotincluded in thesethreebaselines.']})
    print(metrics,flush=True);print(daymetrics,flush=True)


if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    a=argparse.ArgumentParser();a.add_argument('action',choices=['freeze','predict','score']);a.add_argument('--sha256');x=a.parse_args()
    if x.action=='freeze':freeze()
    elif x.action=='predict':predict(x.sha256)
    else:score(x.sha256)
