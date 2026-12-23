"""Foundation-free learned fusion of direct tree, weekly history and hurdle tree."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,importlib.util,importlib.metadata,datetime,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;PARENT=TS/'learned_hybrid_v3'
sys.path[:0]=[str(TS),str(PARENT)]
from panel import *
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
two=load_module('three_pool_two_kernel',TS/'learned_two_expert_v1/experiment.py')
hurdle=load_module('three_pool_hurdle_kernel',TS/'hurdle_gate_v1/pipeline.py')
gate=two.gate
CONTROLS=['half_control','hurdle','half_hurdle_equal4','equal3_chronos']
MODELS=['global3','generic3','conditional3','head_conditional3']
ARMS=CONTROLS+['equal3_hurdle']+MODELS

def event(state,**kw):
    row=dict(time=datetime.datetime.now().astimezone().isoformat(),pid=os.getpid(),state=state,**kw)
    with (ROOT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def historical_heads(case):
    prefix=f"{case['dataset']}_{case['outer_origin']}_prior{case['offset_days']}d"
    paths=[TS/'nested_hurdle_v1/runs'/f'{prefix}_meter{m}' for m in range(4 if case['dataset']=='main' else 3)]
    pred=pd.concat([pd.read_parquet(p/'predictions.parquet') for p in paths]).sort_values('original_row_id').reset_index(drop=True)
    comp=pd.concat([pd.read_parquet(p/'components.parquet') for p in paths]).sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(pred.original_row_id,np.arange(len(pred)));np.testing.assert_array_equal(comp.original_row_id,pred.original_row_id)
    q,heads=hurdle.head_summary(comp,[20261009] if case['dataset']=='main' else [20261009,20261010,20261011])
    np.testing.assert_array_equal(q,pred.prediction_log)
    return q,heads

def authenticate():
    pins={}
    for folder,name,status,release_name in [(PARENT,'tree_completion_v1.json','COMPLETE48_NESTED_LGB127_FORECASTS','tree_release_v1.json'),(TS/'nested_hurdle_v1','completion.json','COMPLETE48_HISTORICAL_HURDLE_JOBS_288_FITS','release.json')]:
        completion=read(folder/name);release=read(folder/release_name)
        need(completion['status']==status and completion['release_sha256']==sha(folder/release_name),'Incomplete dependency')
        keys=['dataset','outer_origin','offset_days','meter'];actual=[tuple(j[k] for k in keys) for j in completion['results']]
        need(len(actual)==len(set(actual))==48 and set(actual)=={tuple(j[k] for k in keys) for j in release['jobs']},'Wrong historical roster')
        pins[str(folder/name)]=sha(folder/name);pins[str(folder/release_name)]=sha(folder/release_name)
        for item in completion['results']:
            out=Path(item['path']);receipt=read(out/'result.json')
            need(item['status']=='COMPLETE' and sha(out/'result.json')==item['receipt_sha256'],'Changed receipt')
            need(not receipt['outer_targets_read'] and not receipt['calibration_targets_read'],'Unsafe expert')
            need(receipt['meter']==item['meter'] and all(receipt['case'][k]==item[k] for k in keys[:-1]),'Wrong historical identity')
            pins[str(out/'result.json')]=sha(out/'result.json')
            for file,key in [('predictions.parquet','prediction_sha256')]+([('components.parquet','component_sha256')] if folder.name=='nested_hurdle_v1' else []):
                path=out/file;need(sha(path)==receipt[key],'Changed forecast');pins[str(path)]=receipt[key]
    return pins

def sample_case(case):
    need(pd.Timestamp(case['inner_end_exclusive'])<=pd.Timestamp(case['outer_origin']),'Calibration boundary')
    p2,selected,state=two.historical_inputs(case);q,heads=historical_heads(case)
    need(len(q)==len(p2),'Wrong historical shape')
    # Only reached after all 96 direct/hurdle historical jobs are authenticated.
    with np.load(case['private_calibration_targets']) as values:
        observed=values['observed_mask'];target=values['target_log']
        local,hours,w=two.sampled_rows(observed,selected,case['offset_days'])
        flat=selected[local]*1488+hours;p=np.column_stack([p2[flat],q[flat]])
        y=target[selected[local],hours].astype('float64')
        available=int(observed[selected].sum())
    x,names=gate.features(state,local,hours,p)
    return p,y,w,x,names,heads[flat],dict(inner_origin=case['inner_origin'],samples=len(y),available_rows=available,calibration_max_time=str(pd.Timestamp(case['inner_end_exclusive'])-pd.Timedelta(hours=1)))

def outer_inputs(ds,origin):
    base,key,meta,location,eligible,p2,state=two.outer_inputs(ds,origin)
    if ds=='main':pairs,q,pins=hurdle.heads_source.main_heads(origin,meta)
    else:pairs,q,pins=hurdle.heads_source.external_heads(origin,meta,read(hurdle.heads_source.EXT/'runs/run_v1/completion.json'))
    replay=np.mean([np.maximum(a*b,0).astype('float32').astype('float64') for a,b in pairs],axis=0)
    np.testing.assert_array_equal(replay,q)
    heads=np.column_stack([np.mean([a for a,b in pairs],axis=0),np.mean([np.maximum(b,0) for a,b in pairs],axis=0)])
    return base,key,meta,location,eligible,np.column_stack([p2,q]),state,heads

def inputs_for(arm,x,names,heads):
    if arm=='head_conditional3':return np.column_stack([x,heads]),names+['occurrence_probability','clipped_positive_log_mean']
    return x,names

def fit_models(p,y,w,x,names,heads):
    models={'global3':gate.fit_global(p,y,w)}
    for arm in MODELS[1:]:
        raw,nn=inputs_for(arm,x,names,heads)
        models[arm]=gate.fit_conditional(p,y,w,raw,nn,'generic3' if arm=='generic3' else 'conditional3',models['global3'])
        models[arm]['experiment_arm']=arm
    return models

def freeze():
    need(not (ROOT/'release.json').exists(),'Existing release')
    check=read(ROOT/'checks.json');need(check['status']=='PASS_SYNTHETIC4_GATE_FITS_AND2_ACTUAL_OUTER_HEAD_REPLAYS','Unchecked adapter');verify(check['source_pins'])
    prior=read(TS/'learned_two_expert_v1/release.json');pins={**prior['pins'],**authenticate()}
    for f in [TS/'learned_two_expert_v1/experiment.py',TS/'hurdle_gate_v1/pipeline.py',TS/'hurdle_history_v1/run_candidate.py',TS/'hurdle_history_v1/components.py',ROOT/'checks.json',ROOT/'control_replay.csv',ROOT/'scorer_derivation.json']+list(ROOT.glob('*.py')):
        pins[str(f)]=sha(f)
    # Preserve authenticated outer head sources and fixed foundation comparators.
    hr=read(TS/'hurdle_gate_v1/release.json');pins.update(hr['pins'])
    for ds in prior['origins']:
        source=hurdle.strong_root(ds);done=read(source/'prediction_completion.json');pins.update(done['pins'])
        p=source/'prediction_completion.json';pins[str(p)]=sha(p)
    predictions=read(TS/'reliability_hybrid_v1/prediction_completion.json');pins.update(predictions['pins'])
    p=TS/'reliability_hybrid_v1/prediction_completion.json';pins[str(p)]=sha(p)
    verify(pins)
    write(ROOT/'release.json',dict(status='FROZEN28_THREE_EXPERT_GATE_FITS_63_FORECASTS',pins=pins,origins=prior['origins'],arms=ARMS,
        versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy']},new_fits=28,new_forecasts=35,control_forecasts=28,
        experts=['direct_LGB127','weekly_mean28d','ordinary_hurdle'],features='Same historical descriptors and three point predictions as original gate; head_conditional3 adds mean predicted occurrence and clipped positive-log head.',
        training='Two preceding origins at offsets90/62days,64 uniformly sampled observed hours per eligible stream, case-balanced inverse sampling weights, unchanged global and linear softmax optimizers. All48 direct and48 hurdle historical jobs authenticated before any calibration decoder.',
        fallback='All five new arms use two-thirds direct LGB plus one-third hurdle for histories with fewer than168 observations in the last672hours. This matches equal3_hurdle. Legacy controls retain their original fallback and are performance comparators.',
        controls=CONTROLS,information='New gates use no foundation prediction as input. Two existing foundation ensembles are retained only as outer scored comparators.',
        selection='All63 forecasts before fresh scoring; no outer score tuning or model promotion.',
        limitations=prior['limitations']+['Adaptive addition after observing earlier hurdle and two-expert results.','This is a controlled three-expert fusion, not a new algorithm or a TimeXL reproduction.','Base trees use observed future weather under the existing development protocol.','No training-seed replication; shared and overlapping development windows; no universal superiority claim.']))
    print('FROZEN',sha(ROOT/'release.json'),flush=True)

def generate(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');r=read(ROOT/'release.json');verify(r['pins'])
    for k,v in r['versions'].items():need(importlib.metadata.version(k)==v,'Changed runtime')
    expert_pins=authenticate();cases_all=read(PARENT/'preparation_completion_v1.json')['cases']
    historical=read(TS/'reliability_hybrid_v1/prediction_completion.json')['predictions']
    dest=ROOT/'predictions';dest.mkdir(exist_ok=False);items=[];pins={};fit_count=0;weight_rows=[]
    for ds,origins in r['origins'].items():
        for origin in origins:
            cases=[c for c in cases_all if c['dataset']==ds and c['outer_origin']==origin];need(len(cases)==2,'Wrong historical cases')
            blocks=[sample_case(c) for c in cases]
            p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks]);x=np.concatenate([b[3] for b in blocks]);names=blocks[0][4];heads=np.concatenate([b[5] for b in blocks])
            need(all(b[4]==names for b in blocks),'Changed feature names');models=fit_models(p,y,w,x,names,heads)
            folder=ROOT/'models'/f'{ds}_{origin}';folder.mkdir(parents=True,exist_ok=False)
            for arm,m in models.items():
                path=folder/(arm+'.json');write(path,m);restored=read(path);raw,nn=inputs_for(arm,x[:512],names,heads[:512])
                np.testing.assert_array_equal(gate.predict(m,p[:512],raw,nn)[0],gate.predict(restored,p[:512],raw,nn)[0]);models[arm]=restored;fit_count+=1
            write(folder/'training_receipt.json',dict(cases=[b[6] for b in blocks],samples=len(y),models=list(models),outer_targets_read=False))
            event('FITTED_FOUR_THREE_EXPERT_GATES',dataset=ds,origin=origin)
            base,key,meta,location,eligible,p,state,heads=outer_inputs(ds,origin);fallback=p.mean(1)
            outputs={'half_control':p[:,:2].mean(1),'hurdle':p[:,2],'equal3_hurdle':fallback}
            old=pd.read_parquet(hurdle.strong_root(ds)/'predictions'/f'{origin}_half_hurdle_equal4.parquet');np.testing.assert_array_equal(old[key],base[key]);outputs['half_hurdle_equal4']=old.prediction_log.to_numpy()
            item=next(i for i in historical if (i['dataset'],i['origin'],i['arm'])==(ds,origin,'equal3_chronos'))
            old=pd.read_parquet(item['path']);np.testing.assert_array_equal(old[key],base[key]);outputs['equal3_chronos']=old.prediction_log.to_numpy()
            for arm in models:outputs[arm]=fallback.copy()
            indices=np.flatnonzero(eligible);sums={arm:np.zeros(3) for arm in models}
            for start in range(0,len(indices),65536):
                take=indices[start:start+65536];x,names=gate.features(state,location[take],meta.horizon_hour.to_numpy()[take],p[take])
                for arm,m in models.items():
                    raw,nn=inputs_for(arm,x,names,heads[take]);pred,ww=gate.predict(m,p[take],raw,nn);outputs[arm][take]=pred;sums[arm]+=ww.sum(0)
            for arm,q in outputs.items():
                need(np.isfinite(q).all() and (q>=0).all(),'Invalid forecast')
                if arm not in CONTROLS:np.testing.assert_array_equal(q[~eligible],fallback[~eligible])
                path=dest/f'{ds}_{origin}_{arm}.parquet';pd.DataFrame({key:base[key],'prediction_log':q}).to_parquet(path,index=False)
                items.append(dict(dataset=ds,origin=origin,arm=arm,path=str(path),rows=len(q)));pins[str(path)]=sha(path)
            for f in folder.iterdir():pins[str(f)]=sha(f)
            weight_rows.extend(dict(dataset=ds,origin=origin,arm=a,mean_eligible_weights=(ww/len(indices)).tolist()) for a,ww in sums.items())
            event('PREDICTED_NINE_THREE_EXPERT_ARMS',dataset=ds,origin=origin)
            del blocks,p,y,w,x,heads,models,outputs;gc.collect()
    need(fit_count==28 and len(items)==63,'Incomplete experiment')
    write(ROOT/'prediction_completion.json',dict(status='COMPLETE63_THREE_EXPERT_FORECASTS_28_FITS',release_sha256=digest,predictions=items,pins=pins,historical_expert_pins=expert_pins,gate_model_fits=fit_count,weight_diagnostics=weight_rows,outer_targets_read=False,final_test_read=False))

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:generate(sys.argv[2])
