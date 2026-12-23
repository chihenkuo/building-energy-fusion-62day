"""Three fixed, history-matched comparators; all forecasts precede scoring."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
import argparse, datetime
import pyarrow as pa
from panel import *
from score_sequence_family import summarize, CACHE_RANGES, ORIGINS

ARMS=['mean28d','weekly_mean28d','weekly_latest28d']
DEST=HERE/'history_baselines_v1'


def predict_history(y, mask):
    """History ends immediately before t=0; phase0 repeats at horizon0."""
    need(y.shape==mask.shape and y.ndim==2 and y.shape[1]==CONTEXT,'Bad history dimensions')
    need(mask.dtype==np.bool_ and np.isfinite(y[mask]).all() and (y[mask]>=0).all(),'Bad observed targets')
    count=mask.sum(1)
    need((count>=168).all(),'Only predeclared eligible streams allowed')
    mean=np.where(mask,y,0).sum(1,dtype='float64')/count
    weeks=np.where(mask,y,0).astype('float64').reshape(-1,4,168)
    wm=mask.reshape(-1,4,168)
    counts=wm.sum(1)
    weekly=np.divide(weeks.sum(1),counts,out=np.repeat(mean[:,None],168,axis=1),where=counts>0)
    latest=np.repeat(mean[:,None],168,axis=1)
    for w in range(4):latest=np.where(wm[:,w],weeks[:,w],latest)
    # Any observed zero remains zero; missing cells do not enter means.
    phase=np.arange(HORIZON)%168
    return {'mean28d':np.repeat(mean[:,None],HORIZON,axis=1),
            'weekly_mean28d':weekly[:,phase],'weekly_latest28d':latest[:,phase]}


def checks():
    y=np.tile(np.arange(168,dtype='float32'),(2,4));mask=np.ones_like(y,dtype=bool)
    p=predict_history(y,mask)
    np.testing.assert_array_equal(p['weekly_mean28d'][0],np.arange(HORIZON)%168)
    np.testing.assert_array_equal(p['weekly_latest28d'][0],np.arange(HORIZON)%168)
    # One phase absent in all weeks falls back to the observed history mean.
    mask[0,5::168]=False;y[0,5::168]=99999
    # Most recent observed zero must replace older positive values.
    y[1,3]=100;y[1,171]=200;y[1,339]=300;y[1,507]=0
    p=predict_history(y,mask)
    need(p['weekly_latest28d'][1,3]==0,'Observed zero discarded')
    need(p['weekly_mean28d'][1,3]==150,'Four-week mean wrong')
    np.testing.assert_allclose(p['weekly_mean28d'][0,5],y[0][mask[0]].mean(dtype='float64'))
    need(np.max(p['weekly_mean28d'][0])<168,'Missing placeholder entered forecast')
    mask[1,507]=False;p=predict_history(y,mask)
    need(p['weekly_latest28d'][1,3]==300,'Missing latest week not skipped')
    return {'status':'PASS_PERIODIC_PHASE_TRUE_ZERO_MISSING_AND_FALLBACK_CHECKS',
            'model_fits':0,'project_target_values_read':False}


def freeze():
    DEST.mkdir(exist_ok=False)
    pins={str(Path(__file__).resolve()):sha(__file__),str(HERE/'panel.py'):sha(HERE/'panel.py'),
          str(HERE/'score_sequence_family.py'):sha(HERE/'score_sequence_family.py')}
    binding=RESEARCH/'stage3/local_calendar_temperature/release_v1.json'
    need(sha(binding)=='3a2893455653cfbc35e9d5387990fdf26bfe5467a84be2bbcd95d3f700fe8f7d','Reference binding changed')
    pins[str(binding)]=sha(binding)
    for origin in ORIGINS:
        path=HERE/'prepared_main'/origin/'manifest.json'
        manifest=read(path);pins[str(path)]=sha(path);pins.update(manifest['artifact_pins'])
    write(DEST/'synthetic_checks.json',checks())
    write(DEST/'release_v1.json',{'status':'FROZEN_HISTORY_MATCHED_BASELINES','arms':ARMS,'origins':ORIGINS,
        'horizon_hours':HORIZON,'history_hours':CONTEXT,'pins':pins,'reference_binding':str(binding),
        'created_at':datetime.datetime.now().astimezone().isoformat(),
        'protocol':'Use exactly the same last672hour clean log targets, masks, eligibility and fixed fallback as sequence models. Three fixed conventional aggregation rules. All3origin predictions complete before labels decoded. No future energy feedback.',
        'weekly_missing_phase_rule':'If all4same-weekday-hour observations missing, use observed672hour history mean. Latest rule scans backward across4weeks, retaining truezero.',
        'limitations':['No weather covariates;compare directly with history-only DLinear/PatchTST; other sequence models additionally receive weather.',
                       'Reused development;these are conventional baselines,not a novel method.','Uses sameforecast information,but no global across-building parameter fitting.'],
        'final_test_read':False})
    print('FROZEN',sha(DEST/'release_v1.json'),flush=True)


def run(digest):
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    path=DEST/'release_v1.json';need(sha(path)==digest,'Release changed');release=read(path);verify(release['pins'])
    root=DEST/'predictions';root.mkdir(exist_ok=False);pins={};rows=[]
    for origin in ORIGINS:
        panel=HERE/'prepared_main'/origin
        cat=pd.read_parquet(panel/'catalog.parquet');selected=cat.loc[cat.sequence_eligible]
        indices=selected.series_index.to_numpy()
        y=np.load(panel/'past_log.npy',mmap_mode='r')[indices,-CONTEXT:]
        mask=np.load(panel/'past_mask.npy',mmap_mode='r')[indices,-CONTEXT:]
        arrays=predict_history(y,mask)
        meta=pd.read_parquet(panel/'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
        location=pd.Index(indices).get_indexer(meta.series_index)
        eligible=location>=0
        for arm,p in arrays.items():
            values=np.full(len(meta),np.nan)
            values[eligible]=p[location[eligible],meta.horizon_hour.to_numpy()[eligible]]
            frame=meta[META].copy();frame['sequence_eligible']=eligible;frame['prediction_log']=values
            out=root/f'{origin}_{arm}.parquet';frame.to_parquet(out,index=False)
            pins[str(out)]=sha(out);rows.append({'origin':origin,'arm':arm,'path':str(out),
                'rows':len(meta),'eligible_rows':int(eligible.sum()),'fallback_rows':int((~eligible).sum())})
        print('PREDICTED',origin,flush=True)
    write(DEST/'prediction_completion.json',{'status':'COMPLETE9HISTORY_BASELINE_PREDICTIONS',
          'release_sha256':digest,'predictions':rows,'prediction_pins':pins,'outer_targets_read':False})


def score(digest):
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    release=read(DEST/'release_v1.json');need(sha(DEST/'release_v1.json')==digest,'Changed release');verify(release['pins'])
    done=read(DEST/'prediction_completion.json')
    need(done['status']=='COMPLETE9HISTORY_BASELINE_PREDICTIONS' and len(done['predictions'])==9 and done['release_sha256']==digest,'Incomplete predictions')
    verify(done['prediction_pins']);ref=read(release['reference_binding'])
    dest=DEST/'scoring_v1';dest.mkdir(exist_ok=False);allmetrics=[];strata_rows=[]
    for origin in ORIGINS:
        panel=HERE/'prepared_main'/origin
        meta=pd.read_parquet(panel/'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
        base=[]
        for item in ref['references']:
            if item['origin']==origin:
                need(sha(item['path'])==item['sha256'],'Baseline changed');base.append(pd.read_parquet(item['path']))
        base=pd.concat(base).sort_values('original_row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(base[META],meta[META]);preds={};eligible=None
        for arm in ARMS:
            item=next(i for i in done['predictions'] if i['origin']==origin and i['arm']==arm)
            frame=pd.read_parquet(item['path']);pd.testing.assert_frame_equal(frame[META],meta[META])
            eligible=frame.sequence_eligible.to_numpy()
            need(frame.loc[eligible,'prediction_log'].notna().all() and frame.loc[~eligible,'prediction_log'].isna().all(),'Incorrect fallback pattern')
            preds[arm]=np.where(eligible,frame.prediction_log,base.prediction_log)
        preds['fixed_LGB127']=base.prediction_log.to_numpy(dtype='float64')
        start=pd.Timestamp(origin);end=start+pd.Timedelta(hours=HORIZON);truth=[]
        for cache,(lo,hi) in CACHE_RANGES.items():
            if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
            path=RESEARCH/'data_cache'/cache
            need(sha(path)==ref['input_sha256'][str(path.resolve())],'Target cache changed')
            truth.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
        raw=pd.concat(truth,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(raw[META],meta[META]);need(raw.timestamp.max()<pd.Timestamp('2016-11-01'),'Final boundary crossed')
        y=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
        masks={'all':np.ones(len(meta),bool),'sequence_eligible':eligible,'fallback':~eligible,
            'zero':raw.meter_reading.eq(0).to_numpy(),'positive':raw.meter_reading.gt(0).to_numpy(),
            'site0_electricity':(raw.site_id.eq(0)&raw.meter.eq(0)).to_numpy(),
            **{f'meter{m}':raw.meter.eq(m).to_numpy() for m in range(4)}}
        for arm,p in preds.items():
            need(np.isfinite(p).all() and (p>=0).all(),'Invalid predictions')
            metrics,groups=summarize(raw,y,p);allmetrics.append({'origin':origin,'arm':arm,**metrics})
            groups.to_csv(dest/f'{origin}_{arm}_groups.csv',index=False)
            for name,mask in masks.items():
                m,_=summarize(raw,y,p,mask);strata_rows.append({'origin':origin,'arm':arm,'stratum':name,**m})
        print('SCORED',origin,flush=True)
    frame=pd.DataFrame(allmetrics);frame.to_csv(dest/'per_origin_metrics.csv',index=False)
    pd.DataFrame(strata_rows).to_csv(dest/'strata.csv',index=False)
    averaged=frame.groupby('arm')[['rmsle','macro_stream_rmsle']].mean().reset_index().to_dict('records')
    write(dest/'summary.json',{'status':'COMPLETE_THREE_ORIGIN_HISTORY_BASELINE_COMPARISON',
        'equal_origin_metrics':averaged,'per_origin':allmetrics,'release_sha256':digest,
        'all9predictions_preceded_scoring':True,'model_fits':0,'final_test_read':False,'novelty_claim':False,
        'scope':'Conventional deterministic aggregation of identical28daycontext;fixed all-row fallback;reused development only.'})
    print(averaged,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['freeze','predict','score']);a.add_argument('--sha256');x=a.parse_args()
    if x.action=='freeze':freeze()
    elif x.action=='predict':run(x.sha256)
    else:score(x.sha256)
