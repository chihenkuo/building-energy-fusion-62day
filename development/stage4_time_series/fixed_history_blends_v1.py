"""Finite exploratory equal-weight log-prediction ensembles on both datasets."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import argparse,sys,datetime
import pyarrow as pa
from panel import *
from score_sequence_family import CACHE_RANGES,summarize
from history_baselines_v1 import ARMS
SOURCE=RESEARCH/'external_candidates/cu_bems'
sys.path.insert(0,str(SOURCE))
from monthly_target_store import metadata_grid
from score_external import load_score_targets
from external_metrics import score_observations,equal_origin_primary
from paired_block_bootstrap import paired_block_bootstrap
from energy_application_diagnostics import daily_rows,summarize_daily,daily_intervals
DEST=HERE/'fixed_history_blends_v1'
ROOTS={'main':HERE/'history_baselines_v1','external':HERE/'external_history_baselines_v1'}


def packet(dataset):
    root=ROOTS[dataset];r=read(root/'release_v1.json')
    binding=read(r['reference_binding' if dataset=='main' else 'binding'])
    return root,r,binding,read(root/'prediction_completion.json')


def reference(binding,origin,dataset,method='reference'):
    items=[i for i in binding['references'] if i['origin']==origin and (dataset=='main' or i['method']==method)]
    frames=[]
    for i in items:
        need(sha(i['path'])==i['sha256'],'Reference changed')
        frames.append(pd.read_parquet(i['path']) if dataset=='main' else pd.read_csv(i['path'],float_precision='round_trip'))
    key='original_row_id' if dataset=='main' else 'row_id'
    b=pd.concat(frames,ignore_index=True).sort_values(key).reset_index(drop=True)
    need(b[key].is_unique,'Repeated reference IDs');return b


def freeze():
    DEST.mkdir(exist_ok=False);pins={str(Path(__file__).resolve()):sha(__file__)}
    for dataset in ROOTS:
        root,r,b,c=packet(dataset)
        pins.update(r['pins']);pins.update(c['prediction_pins'])
        for f in [root/'release_v1.json',root/'prediction_completion.json',root/'scoring_v1/summary.json']:
            pins[str(f)]=sha(f)
    write(DEST/'release_v1.json',{'status':'FROZEN_FIXED_HALF_HISTORY_ENSEMBLES','pins':pins,
        'created_at':datetime.datetime.now().astimezone().isoformat(),'arms':['half_'+x for x in ARMS],
        'formula':'prediction_log=0.5*fixed_LGB127_log+0.5*history_log;ineligiblehistory usesfixedLGB127sofallbackunchanged.',
        'weight_selection':'Exactlyonehalf,chosen as conventional equal-weight comparator;no fitted or outer-optimized weights.',
        'motivation':'Test complementary errors between calendar/weather trees and recentenergyhistory.',
        'development_disclosure':'Bothparent model outcomes werealreadyinspected in bothdatasets. Thisis adaptivedevelopment,notprospectiveconfirmation.',
        'scope':'Threefixedblends across3main and4external origins. All21predictions completedbefore newblend scores. Reportallarms. No noveltyclaim.',
        'model_fits':0,'final_test_read':False})
    print('FROZEN',sha(DEST/'release_v1.json'),flush=True)


def verify_release(digest):
    path=DEST/'release_v1.json';need(sha(path)==digest,'Changedrelease');r=read(path);verify(r['pins']);return r


def predict(digest):
    verify_release(digest);dest=DEST/'predictions';dest.mkdir(exist_ok=False);rows=[];pins={}
    for dataset in ROOTS:
        root,r,b,done=packet(dataset);verify(done['prediction_pins'])
        for origin in r['origins']:
            base=reference(b,origin,dataset);key='original_row_id' if dataset=='main' else 'row_id'
            for arm in ARMS:
                item=next(i for i in done['predictions'] if i['origin']==origin and i['arm']==arm)
                history=pd.read_parquet(item['path']).sort_values(key).reset_index(drop=True)
                np.testing.assert_array_equal(history[key],base[key]);eligible=history.sequence_eligible.to_numpy()
                need(history.loc[eligible,'prediction_log'].notna().all() and history.loc[~eligible,'prediction_log'].isna().all(),'Badparent fallback')
                h=np.where(eligible,history.prediction_log,base.prediction_log).astype('float64')
                p=(base.prediction_log.to_numpy(dtype='float64')+h)/2
                need(np.isfinite(p).all() and (p>=0).all(),'Invalidblend')
                np.testing.assert_array_equal(p[~eligible],base.prediction_log.to_numpy()[~eligible])
                frame=base.copy();frame['prediction_log']=p;frame['sequence_eligible']=eligible
                out=dest/f'{dataset}_{origin}_half_{arm}.parquet';frame.to_parquet(out,index=False)
                pins[str(out)]=sha(out);rows.append({'dataset':dataset,'origin':origin,'arm':'half_'+arm,'path':str(out),'rows':len(frame)})
            print('PREDICTED',dataset,origin,flush=True)
    need(len(rows)==21,'Wrongforecastroster')
    write(DEST/'prediction_completion.json',{'status':'COMPLETE21FIXED_HISTORY_BLEND_PREDICTIONS','release_sha256':digest,
        'predictions':rows,'prediction_pins':pins,'outer_targets_read':False,'model_fits':0})


def load_predictions(dataset,origin,binding,done,blend):
    base=reference(binding,origin,dataset);key='original_row_id' if dataset=='main' else 'row_id'
    predictions={'reference':base.prediction_log.to_numpy(dtype='float64')};eligible=None
    for arm in ARMS:
        source=next(i for i in done['predictions'] if i['origin']==origin and i['arm']==arm)
        raw=pd.read_parquet(source['path']).sort_values(key).reset_index(drop=True)
        np.testing.assert_array_equal(raw[key],base[key]);eligible=raw.sequence_eligible.to_numpy()
        predictions[arm]=np.where(eligible,raw.prediction_log,predictions['reference'])
        item=next(i for i in blend['predictions'] if i['dataset']==dataset and i['origin']==origin and i['arm']=='half_'+arm)
        frame=pd.read_parquet(item['path']);np.testing.assert_array_equal(frame[key],base[key])
        if dataset=='main':pd.testing.assert_frame_equal(frame[META],base[META])
        p=frame.prediction_log.to_numpy();np.testing.assert_array_equal(p,(predictions['reference']+predictions[arm])/2)
        predictions['half_'+arm]=p
    if dataset=='external':predictions['seasonal']=reference(binding,origin,dataset,'seasonal').prediction_log.to_numpy()
    return base,predictions,eligible


def score_main(done,dest):
    root,r,b,parent=packet('main');old=read(root/'scoring_v1/summary.json');metrics=[];strata=[]
    for origin in r['origins']:
        base,predictions,eligible=load_predictions('main',origin,b,parent,done)
        start=pd.Timestamp(origin);end=start+pd.Timedelta(hours=HORIZON);truth=[]
        for cache,(lo,hi) in CACHE_RANGES.items():
            if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
            path=RESEARCH/'data_cache'/cache;need(sha(path)==b['input_sha256'][str(path.resolve())],'Changedcache')
            truth.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
        raw=pd.concat(truth,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(raw[META],base[META]);need(raw.timestamp.max()<pd.Timestamp('2016-11-01'),'Finalboundary')
        y=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
        masks={'all':np.ones(len(raw),bool),'zero':raw.meter_reading.eq(0).to_numpy(),'positive':raw.meter_reading.gt(0).to_numpy(),
               'site0_electricity':(raw.site_id.eq(0)&raw.meter.eq(0)).to_numpy(),
               **{f'meter{m}':raw.meter.eq(m).to_numpy() for m in range(4)}}
        for arm,p in predictions.items():
            report,groups=summarize(raw,y,p);metrics.append({'origin':origin,'arm':arm,**report})
            groups.to_csv(dest/f'{origin}_{arm}_groups.csv',index=False)
            if not arm.startswith('half_'):
                name='fixed_LGB127' if arm=='reference' else arm
                prior=next(x for x in old['per_origin'] if x['origin']==origin and x['arm']==name)
                for key in ['rows','rmsle','macro_stream_rmsle','sse']:np.testing.assert_allclose(report[key],prior[key],rtol=1e-12,atol=1e-12)
            for label,mask in masks.items():
                m,_=summarize(raw,y,p,mask);strata.append({'origin':origin,'arm':arm,'stratum':label,**m})
        print('SCORED_MAIN',origin,flush=True)
    frame=pd.DataFrame(metrics);frame.to_csv(dest/'per_origin_metrics.csv',index=False)
    pd.DataFrame(strata).to_csv(dest/'strata.csv',index=False)
    means=frame.groupby('arm')[['rmsle','macro_stream_rmsle']].mean().reset_index().to_dict('records')
    write(dest/'summary.json',{'status':'COMPLETE_MAIN_FIXED_HISTORY_BLEND_COMPARISON','equal_origin_metrics':means,
        'per_origin':metrics,'parent_scores_replayed':True,'final_test_read':False,'novelty_claim':False})
    print('MAIN',means,flush=True)


def score_external(done,dest):
    root,r,b,parent=packet('external');old=read(root/'scoring_v1/per_origin_metrics.json');contract=read(b['contract'])
    reports={};errors={};daily={};drows=[];access={}
    for origin in r['origins']:
        base,predictions,eligible=load_predictions('external',origin,b,parent,done)
        meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
        np.testing.assert_array_equal(base.row_id,meta.row_id)
        target,access[origin]=load_score_targets(b['stores'],contract,origin=origin)
        for arm,p in predictions.items():
            pred=pd.DataFrame({'row_id':meta.row_id,'prediction_log':p});report,scored=score_observations(meta,target,pred)
            report['origin']=origin;reports.setdefault(arm,[]).append(report);errors.setdefault(arm,{})[origin]=scored
            if not arm.startswith('half_'):
                prior=next(x for x in old[arm] if x['origin']==origin)
                for key in ['n','rmsle_kw','mae_kw','rmse_kw','macro_stream_rmsle_kw']:np.testing.assert_allclose(report[key],prior[key],rtol=1e-11,atol=1e-11)
            frame,coverage=daily_rows(scored);daily[origin,arm]=frame
            drows.append({'origin':origin,'arm':arm,**coverage,**summarize_daily(frame)})
        print('SCORED_EXTERNAL',origin,flush=True)
    means={arm:{'rmsle_kw':equal_origin_primary(rows),'mae_kw':float(np.mean([x['mae_kw'] for x in rows])),
        'rmse_kw':float(np.mean([x['rmse_kw'] for x in rows])),'macro_stream_rmsle_kw':float(np.mean([x['macro_stream_rmsle_kw'] for x in rows]))} for arm,rows in reports.items()}
    intervals={};energy_intervals={}
    for arm in ARMS:
        name='half_'+arm;comparators=['reference',arm,'seasonal']
        intervals[name]={ref:paired_block_bootstrap(errors[ref],errors[name]) for ref in comparators}
        energy_intervals[name]={ref:daily_intervals(daily,ref,name) for ref in comparators}
    frame=pd.DataFrame(drows);frame.to_csv(dest/'daily_metrics_by_origin.csv',index=False)
    daymeans=frame.groupby('arm')[['daily_energy_mae_kwh','daily_peak_mae_kw']].mean().reset_index().to_dict('records')
    write(dest/'per_origin_metrics.json',reports);write(dest/'target_access_receipts.json',access)
    write(dest/'summary.json',{'status':'COMPLETE_EXTERNAL_FIXED_HISTORY_BLEND_COMPARISON','equal_origin_metrics':means,
        'paired_weekly_intervals':intervals,'equal_origin_daily_metrics':daymeans,'paired_daily_intervals':energy_intervals,
        'physical_buildings':1,'parent_scores_replayed':True,'final_test_read':False,'novelty_claim':False,
        'limitations':['Adaptiveexploratorydevelopment;fixedweightnotfittedbutparentoutcomesalreadyseen.',
            'Dailyendpointsusecomplete24hourstreamdays;nocoincidentwholebuildingpeak orcontrolsavingsclaim.']})
    print('EXTERNAL',means,flush=True);print('DAILY',daymeans,flush=True)


def score(digest):
    verify_release(digest);done=read(DEST/'prediction_completion.json')
    need(done['status']=='COMPLETE21FIXED_HISTORY_BLEND_PREDICTIONS' and len(done['predictions'])==21 and done['release_sha256']==digest,'Incompletepredictions')
    verify(done['prediction_pins'])
    for dataset,fn in [('main',score_main),('external',score_external)]:
        dest=DEST/(dataset+'_scoring_v1');dest.mkdir(exist_ok=False);fn(done,dest)
    write(DEST/'completion.json',{'status':'COMPLETE_BOTH_DATASET_FIXED_HISTORY_BLEND_COMPARISON','release_sha256':digest,
        'all21predictions_preceded_blend_scoring':True,'model_fits':0,'final_test_read':False,'primary_promoted':False,'novelty_claim':False})


if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    a=argparse.ArgumentParser();a.add_argument('action',choices=['freeze','predict','score']);a.add_argument('--sha256');x=a.parse_args()
    if x.action=='freeze':freeze()
    elif x.action=='predict':predict(x.sha256)
    else:score(x.sha256)
