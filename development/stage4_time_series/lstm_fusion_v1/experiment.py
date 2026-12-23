"""Fixed mixtures adding a native LSTM to the existing four experts."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,importlib.util,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;PARENT=TS/'learned_hybrid_v3'
sys.path.insert(0,str(PARENT));sys.path.insert(0,str(TS))
from panel import *
sp=importlib.util.spec_from_file_location('lstm_fusion_parent',PARENT/'run_gate.py');parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
NEW=['equal5_lstm','half_lstm_equal4'];CONTROLS=['equal4','half_hurdle_equal4','lstm_native'];ARMS=CONTROLS+NEW
ORIGINS={'main':['2016-06-01','2016-07-01','2016-08-01'],'external':['2019-01-01','2019-04-01','2019-07-01','2019-10-01']}


def strong_root(dataset):
    return TS.parent/('stage3/hurdle_ensemble_v1' if dataset=='main' else 'external_candidates/cu_bems/hurdle_ensemble_v1')


def event(state,**kw):
    row=dict(time=datetime.datetime.now().astimezone().isoformat(),pid=os.getpid(),state=state,**kw)
    with (ROOT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    print(row,flush=True)


def fusion(experts,lstm,eligible):
    p=np.asarray(experts,dtype='float64');q=np.asarray(lstm,dtype='float64')
    need(p.ndim==2 and p.shape[1]==4 and q.shape==(len(p),),'Wrong expert dimensions')
    need(np.isfinite(p).all() and np.isfinite(q).all() and (p>=0).all() and (q>=0).all(),'Invalid experts')
    outputs={'equal5_lstm':(p.sum(1)+q)/5,'half_lstm_equal4':(p.mean(1)+q)/2}
    for values in outputs.values():values[~eligible]=p[~eligible,0]
    return outputs


def inputs(dataset,origin):
    base,key,meta,location,eligible,p,state=parent.outer_inputs(dataset,origin);frames=[]
    for meter,folder in enumerate(parent.outer_paths(dataset,origin,'LSTM')):
        r=read(folder/'result.json');need(r['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING' and r['family']=='LSTM' and r['meter']==meter and r['outer_target_values_read'] is False,'Wrong LSTM receipt')
        path=folder/'predictions_with_fallback_required.parquet';need(sha(path)==r['prediction_sha256'],'Changed native LSTM forecasts');frames.append(pd.read_parquet(path))
    q=pd.concat(frames).sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(q.original_row_id,base[key]);np.testing.assert_array_equal(q.sequence_eligible,eligible)
    need(q.loc[eligible,'prediction_log'].notna().all() and q.loc[~eligible,'prediction_log'].isna().all(),'Incorrect native fallback mask')
    lstm=np.where(eligible,q.prediction_log.to_numpy(dtype='float64'),p[:,0])
    fixed=pd.read_parquet(strong_root(dataset)/'predictions'/f'{origin}_half_hurdle_equal4.parquet');np.testing.assert_array_equal(fixed[key],base[key])
    outputs={'equal4':p.mean(1),'lstm_native':lstm,'half_hurdle_equal4':fixed.prediction_log.to_numpy(dtype='float64'),**fusion(p,lstm,eligible)}
    return base,key,eligible,outputs


def freeze():
    checks=read(ROOT/'checks.json');need(checks['status']=='PASS_FIXED_WEIGHTS_FALLBACK_AND_TWO_ACTUAL_FORECAST_ASSEMBLIES','Unchecked assembly');verify(checks['source_pins'])
    prior=read(PARENT/'gate_release_v1.json');pins=dict(prior['pins']);pins[str(PARENT/'gate_release_v1.json')]=sha(PARENT/'gate_release_v1.json');rows=[]
    external_source=TS/'external_v1/scoring_v1/per_origin_metrics.json';ext=read(external_source);pins[str(external_source)]=sha(external_source)
    for ds,origins in ORIGINS.items():
        root=strong_root(ds);completed=read(root/'prediction_completion.json');pins.update(completed['pins'])
        for path in [root/'prediction_completion.json',root/'scoring/per_origin.csv']:pins[str(path)]=sha(path)
        old=pd.read_csv(root/'scoring/per_origin.csv')
        for origin in origins:
            for arm in ['equal4','half_hurdle_equal4']:
                row=old[(old.origin==origin)&(old.arm==arm)].iloc[0]
                rows.append(dict(dataset=ds,origin=origin,arm=arm,rows=int(row['rows' if ds=='main' else 'n']),rmsle=row['rmsle' if ds=='main' else 'rmsle_kw'],macro_stream_rmsle=row['macro_building_meter_rmsle' if ds=='main' else 'macro_stream_rmsle_kw']))
            for folder in parent.outer_paths(ds,origin,'LSTM'):
                r=read(folder/'result.json');path=folder/'predictions_with_fallback_required.parquet'
                need(sha(path)==r['prediction_sha256'],'Changed LSTM');pins[str(path)]=sha(path);pins[str(folder/'result.json')]=sha(folder/'result.json')
            if ds=='main':
                path=TS/'scoring_v2'/f'{origin}_LSTM'/'summary.json';pins[str(path)]=sha(path);v=read(path)['metrics']['sequence_plus_fixed_fallback']
                rows.append(dict(dataset=ds,origin=origin,arm='lstm_native',rows=v['rows'],rmsle=v['rmsle'],macro_stream_rmsle=v['macro_stream_rmsle']))
            else:
                v=next(x for x in ext['LSTM'] if x['origin']==origin)
                rows.append(dict(dataset=ds,origin=origin,arm='lstm_native',rows=v['n'],rmsle=v['rmsle_kw'],macro_stream_rmsle=v['macro_stream_rmsle_kw']))
    pd.DataFrame(rows).to_csv(ROOT/'control_replay.csv',index=False)
    for path in list(ROOT.glob('*.py'))+[ROOT/'checks.json',ROOT/'control_replay.csv',ROOT/'scorer_derivation.json']:pins[str(path)]=sha(path)
    verify(pins)
    write(ROOT/'release.json',dict(status='FROZEN_NATIVE_LSTM_FIXED_FUSIONS_14_NEW_35_TOTAL',pins=pins,origins=ORIGINS,arms=ARMS,new_fits=0,new_forecasts=14,control_forecasts=21,
        formulas={'equal5_lstm':'Each of LGB127,weekly,Chronos2,TimesFM3,nativeLSTM has weight0.2 in log space.','half_lstm_equal4':'Native LSTM0.5; each of the four previous experts0.125 in log space.'},
        selection='LSTM chosen after the six-family native and conditioning screens. Both datasets use native LSTM; no main-only target-floor recipe substitution. Both fixed mixtures retained, no ratio search.',
        fallback='New blends and nativeLSTM/equal4 use exactly direct LGB at ineligible histories. The existing half_hurdle_equal4 comparator retains its original different fallback.',
        limitations=prior['limitations']+['Conventional fixed mixtures; not a new architecture or demonstrated algorithmic novelty.','Adaptive selection after observing prior model results.','Native LSTM serialization parity was not asserted by all old receipts; prediction files are hash pinned and their old scores replayed.','The stronger hurdle comparator has a different fallback; equal4 is the matched-fallback parent.','All14 new forecasts precede all35 scores. No external target-floor validation claimed.']))
    print('FROZEN',sha(ROOT/'release.json'),flush=True)


def generate(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');r=read(ROOT/'release.json');verify(r['pins']);dest=ROOT/'predictions';dest.mkdir(exist_ok=False);items=[];pins={}
    for ds,origins in ORIGINS.items():
        for origin in origins:
            base,key,eligible,outputs=inputs(ds,origin)
            for arm,values in outputs.items():
                need(np.isfinite(values).all() and (values>=0).all(),'Invalid forecast');path=dest/f'{ds}_{origin}_{arm}.parquet'
                pd.DataFrame({key:base[key],'prediction_log':values}).to_parquet(path,index=False);pins[str(path)]=sha(path)
                items.append(dict(dataset=ds,origin=origin,arm=arm,path=str(path),rows=len(values)))
            event('PREDICTED_LSTM_FUSIONS',dataset=ds,origin=origin,eligible_rows=int(eligible.sum()))
    need(len(items)==35,'Wrong forecast roster')
    write(ROOT/'prediction_completion.json',dict(status='COMPLETE35_FIXED_LSTM_FUSION_FORECASTS',release_sha256=digest,predictions=items,pins=pins,historical_expert_pins={},new_fits=0,outer_targets_read=False,final_test_read=False))


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:generate(sys.argv[2])
