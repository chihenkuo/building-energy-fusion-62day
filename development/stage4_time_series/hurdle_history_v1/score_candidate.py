"""Independent all-origin scorer; authenticates all42forecasts before labels."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import sys,argparse
from pathlib import Path
import pyarrow as pa
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
from score_sequence_family import CACHE_RANGES,summarize
from analyse_fixed_history_blends_v1 import contrast
from components import ARMS
ROOT=Path(__file__).resolve().parent
CU=RESEARCH/'external_candidates/cu_bems'
sys.path.insert(0,str(CU))
from monthly_target_store import metadata_grid
from score_external import load_score_targets
from external_metrics import score_observations,equal_origin_primary
from paired_block_bootstrap import paired_block_bootstrap
from energy_application_diagnostics import daily_rows,summarize_daily,daily_intervals
METHODS=['global_hurdle']+list(ARMS)


def occurrence(y,p):
    z=np.asarray(y)>0;p=np.asarray(p,dtype='float64');q=np.clip(p,1e-15,1-1e-15)
    need(z.shape==p.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalidoccurrenceinputs')
    return {'rows':len(p),'brier':float(np.mean((p-z)**2)),'logloss':float(-np.mean(z*np.log(q)+(1-z)*np.log1p(-q))),
        'observed_positive_fraction':float(z.mean()),'mean_predicted_positive_probability':float(p.mean())}


def read_candidate(item):
    f=pd.read_parquet(item['path']);need(f.original_row_id.is_unique and len(f)==item['rows'],'Badcandidateidentity')
    need(list(f.columns)==META+['sequence_eligible']+sum(([f'prediction_{m}',f'probability_{m}'] for m in METHODS),[]),'Wrongforecastschema')
    for m in METHODS:
        p=f['prediction_'+m].to_numpy();q=f['probability_'+m].to_numpy()
        need(np.isfinite(p).all() and (p>=0).all() and np.isfinite(q).all() and ((q>=0)&(q<=1)).all(),'Invalidforecast')
    return f


def direct_blend(dataset,origin):
    folder=HERE/'fixed_history_blends_v1';c=read(folder/'prediction_completion.json')
    item=next(x for x in c['predictions'] if x['dataset']==dataset and x['origin']==origin and x['arm']=='half_weekly_mean28d')
    need(sha(item['path'])==c['prediction_pins'][item['path']],'Changedstrongcomparator')
    return pd.read_parquet(item['path'])


def score_main(items,dest):
    binding=read(RESEARCH/'stage3/local_calendar_temperature/release_v1.json')
    old=read(RESEARCH/'stage3/hurdle_replication_v1/scoring_v1/summary.json');rows=[];strata=[];probability=[]
    for item in items:
        origin=item['origin'];f=read_candidate(item);blend=direct_blend('main',origin)
        pd.testing.assert_frame_equal(f[META],blend[META])
        parts=[]
        for x in binding['references']:
            if x['origin']==origin:
                need(sha(x['path'])==x['sha256'],'ChangedLGBreference');parts.append(pd.read_parquet(x['path']))
        reference=pd.concat(parts,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(f[META],reference[META])
        start=pd.Timestamp(origin);end=start+pd.Timedelta(hours=HORIZON);parts=[]
        for name,(lo,hi) in CACHE_RANGES.items():
            if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
            path=RESEARCH/'data_cache'/name;need(sha(path)==binding['input_sha256'][str(path.resolve())],'Changedtargetcache')
            parts.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
        truth=pd.concat(parts,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(truth[META],f[META]);need(truth.timestamp.max()<pd.Timestamp('2016-11-01'),'Finalboundarycrossed')
        y=np.log1p(truth.meter_reading.to_numpy(dtype='float32')).astype('float64')
        predictions={m:f['prediction_'+m].to_numpy() for m in METHODS}
        predictions.update(LGB127=reference.prediction_log.to_numpy(),direct_history_half=blend.prediction_log.to_numpy())
        masks={'all':np.ones(len(f),bool),'zero':truth.meter_reading.eq(0).to_numpy(),'positive':truth.meter_reading.gt(0).to_numpy(),
            'history_eligible':f.sequence_eligible.to_numpy(),'fallback':~f.sequence_eligible.to_numpy(),
            'site0_electricity':(f.site_id.eq(0)&f.meter.eq(0)).to_numpy(),
            **{f'meter{m}':f.meter.eq(m).to_numpy() for m in range(4)},
            **{f'horizon_days{a+1}_{b}':((f.timestamp-start)/pd.Timedelta(days=1)).between(a,b,inclusive='left').to_numpy() for a,b in [(0,7),(7,28),(28,62)]}}
        for method,p in predictions.items():
            report,groups=summarize(f,y,p);rows.append({'origin':origin,'method':method,**report})
            groups.to_csv(dest/f'{origin}_{method}_groups.csv',index=False)
            if method=='global_hurdle':np.testing.assert_allclose(report['rmsle'],old['results'][origin]['metrics']['hurdle']['rmsle'],rtol=1e-11,atol=1e-11)
            for label,mask in masks.items():
                m,_=summarize(f,y,p,mask);strata.append({'origin':origin,'method':method,'stratum':label,**m})
            if method in METHODS:probability.append({'origin':origin,'method':method,**occurrence(truth.meter_reading.to_numpy(),f['probability_'+method])})
        print('SCORED_MAIN',origin,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(dest/'per_origin_metrics.csv',index=False)
    pd.DataFrame(strata).to_csv(dest/'strata.csv',index=False);pd.DataFrame(probability).to_csv(dest/'occurrence_metrics.csv',index=False)
    intervals={}
    for arm in ARMS:
        intervals[arm]={}
        for ref in ['global_hurdle','point_half','direct_history_half','LGB127']:
            if ref!=arm:intervals[arm][ref]=contrast(dest,ref,arm)[0]
    means=frame.groupby('method')[['rmsle','macro_stream_rmsle']].mean().reset_index().to_dict('records')
    write(dest/'summary.json',{'status':'COMPLETE_MAIN_SIX_ARM_HURDLE_HISTORY_COMPARISON','equal_origin_metrics':means,
        'paired_cluster_intervals':intervals,'ordinary_hurdle_metrics_replayed':True,'final_test_read':False,'novelty_claim':False})
    print(means,flush=True)


def score_external(items,dest):
    binding=read(CU/'local_calendar_temperature_v1/release_v1.json');contract=read(binding['contract'])
    old=read(CU/'hurdle_replication_v1/scoring_v1/per_origin_metrics.json')
    reports={};errors={};daily={};drows=[];probabilities=[];access={}
    for item in items:
        origin=item['origin'];f=read_candidate(item);blend=direct_blend('external',origin)
        np.testing.assert_array_equal(f.original_row_id,blend.row_id)
        meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
        np.testing.assert_array_equal(f.original_row_id,meta.row_id)
        predictions={m:f['prediction_'+m].to_numpy() for m in METHODS};predictions['direct_history_half']=blend.prediction_log.to_numpy()
        for method in ['reference','seasonal']:
            ref=next(x for x in binding['references'] if x['origin']==origin and x['method']==method)
            need(sha(ref['path'])==ref['sha256'],'Changedexternalreference');p=pd.read_csv(ref['path'],float_precision='round_trip')
            np.testing.assert_array_equal(p.row_id,meta.row_id);predictions[method]=p.prediction_log.to_numpy()
        target,access[origin]=load_score_targets(binding['stores'],contract,origin=origin)
        for method,p in predictions.items():
            forecast=pd.DataFrame({'row_id':meta.row_id,'prediction_log':p});report,scored=score_observations(meta,target,forecast)
            report['origin']=origin;reports.setdefault(method,[]).append(report);errors.setdefault(method,{})[origin]=scored
            if method in ['global_hurdle','reference','seasonal']:
                key='hurdle' if method=='global_hurdle' else method;previous=next(x for x in old[key] if x['origin']==origin)
                for k in ['n','rmsle_kw','mae_kw','rmse_kw']:np.testing.assert_allclose(report[k],previous[k],rtol=1e-11,atol=1e-11)
            d,coverage=daily_rows(scored);daily[origin,method]=d;drows.append({'origin':origin,'method':method,**coverage,**summarize_daily(d)})
            if method in METHODS:
                q=pd.Series(f['probability_'+method].to_numpy(),index=f.original_row_id).loc[scored.row_id].to_numpy()
                probabilities.append({'origin':origin,'method':method,**occurrence(scored.actual_kw.to_numpy(),q)})
        print('SCORED_EXTERNAL',origin,flush=True)
    means={m:{'rmsle_kw':equal_origin_primary(v),'macro_stream_rmsle_kw':float(np.mean([x['macro_stream_rmsle_kw'] for x in v])),
        'mae_kw':float(np.mean([x['mae_kw'] for x in v])),'rmse_kw':float(np.mean([x['rmse_kw'] for x in v]))} for m,v in reports.items()}
    intervals={};energy={}
    for arm in ARMS:
        refs=[r for r in ['global_hurdle','point_half','direct_history_half','seasonal'] if r!=arm]
        intervals[arm]={r:paired_block_bootstrap(errors[r],errors[arm]) for r in refs}
        energy[arm]={r:daily_intervals(daily,r,arm) for r in refs}
    frame=pd.DataFrame(drows);frame.to_csv(dest/'daily_metrics_by_origin.csv',index=False)
    pd.DataFrame(probabilities).to_csv(dest/'occurrence_metrics.csv',index=False)
    write(dest/'per_origin_metrics.json',reports);write(dest/'target_access.json',access)
    write(dest/'summary.json',{'status':'COMPLETE_EXTERNAL_SIX_ARM_HURDLE_HISTORY_COMPARISON','equal_origin_metrics':means,
        'equal_origin_daily_metrics':frame.groupby('method')[['daily_energy_mae_kwh','daily_peak_mae_kw']].mean().reset_index().to_dict('records'),
        'paired_weekly_intervals':intervals,'paired_daily_intervals':energy,'ordinary_hurdle_metrics_replayed':True,
        'physical_buildings':1,'final_test_read':False,'novelty_claim':False})
    print(means,flush=True)


def score(digest):
    release=ROOT/'release_v1.json';need(sha(release)==digest,'Changedrelease');verify(read(release)['pins'])
    path=ROOT/'runs/run_v1/completion.json';c=read(path)
    need(c['status']=='COMPLETE42HURDLE_HISTORY_FORECASTS' and c['release_sha256']==digest and not c['outer_targets_read'],'Incompletecandidateforecasts')
    need(len(c['predictions'])==7 and all(x['arms']==list(ARMS) for x in c['predictions']),'Wrong42forecastroster')
    expected={('main',x) for x in ['2016-06-01','2016-07-01','2016-08-01']}|{('external',x) for x in ['2019-01-01','2019-04-01','2019-07-01','2019-10-01']}
    need({(x['dataset'],x['origin']) for x in c['predictions']}==expected,'Wrongoriginroster')
    verify(c['artifact_pins']);verify(c['input_pins'])
    # Inspect every origin before the first target-loader invocation.
    for item in c['predictions']:read_candidate(item)
    dest=ROOT/'scoring_v1';dest.mkdir(exist_ok=False)
    for dataset,fn in [('main',score_main),('external',score_external)]:
        out=dest/dataset;out.mkdir();fn([x for x in c['predictions'] if x['dataset']==dataset],out)
    write(dest/'completion.json',{'status':'COMPLETE_SIX_ARM_TWO_DATASET_HURDLE_HISTORY_ABLATION','release_sha256':digest,
        'prediction_completion_sha256':sha(path),'all42forecasts_preceded_scoring':True,'final_test_read':False,'primary_promoted':False,'novelty_claim':False,
        'limitations':['Reuseddevelopmentcohorts;newshrinkageconstantsnotouteroptimizedbutmotivatedbydevelopmentfindings.',
            'Incompletehistoryfallsbacktoglobalhurdle consistently acrossall sixarms;neuralcomparatorsuseLGB127fallback.',
            'Probabilityscores donotestablishcalibration;no fullpredictivedistribution.',
            'Complete24hourstreamdays only forenergy/peak;oneexternalphysicalbuilding.']})


if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    a=argparse.ArgumentParser();a.add_argument('--sha256',required=True);x=a.parse_args();score(x.sha256)
