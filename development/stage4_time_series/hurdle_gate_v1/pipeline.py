"""Matched five-expert mixtures including the historical hurdle expert."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
import sys,json,argparse,gc,importlib.util,importlib.metadata
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;TS=HERE.parent;R=TS.parent;PARENT=TS/'learned_hybrid_v3';HURDLE=TS/'nested_hurdle_v1'
sys.path.insert(0,str(PARENT))
import run_gate as parent
import gate
import numpy as np
import pandas as pd
import pyarrow as pa
read,write,sha,verify,need=parent.read,parent.write,parent.sha,parent.verify,parent.need
sys.path.insert(0,str(TS/'hurdle_history_v1'))
spec=importlib.util.spec_from_file_location('completed_hurdle_heads',TS/'hurdle_history_v1/run_candidate.py');heads_source=importlib.util.module_from_spec(spec);spec.loader.exec_module(heads_source)
MODELS=['global5','generic5','conditional5','no_support5','no_stability5','no_horizon5','no_zero5','head_generic5','head_conditional5']
NEW=['equal5']+MODELS
CONTROLS=['equal3_chronos','equal4','conditional4','hurdle','half_hurdle_equal4'];ARMS=CONTROLS+NEW
def strong_root(dataset):return R/('stage3/hurdle_ensemble_v1' if dataset=='main' else 'external_candidates/cu_bems/hurdle_ensemble_v1')
def fit_model(p,y,w,x,names,head_features,arm,global_model=None):
    if arm=='global5':return gate.fit_global(p,y,w)
    if arm.startswith('head_'):x=np.column_stack([x,head_features]);names=names+['occurrence_probability','clipped_positive_log_mean']
    mapped='generic3' if arm in ['generic5','head_generic5'] else arm[:-1]+'3' if arm.startswith('no_') else 'conditional3'
    m=gate.fit_conditional(p,y,w,x,names,mapped,global_model);m['registered_arm']=arm;return m
def predict_model(model,p,x,names,head_features,arm):
    if arm.startswith('head_'):x=np.column_stack([x,head_features]);names=names+['occurrence_probability','clipped_positive_log_mean']
    return gate.predict(model,p,x,names)
def head_summary(components,seeds):
    probability=np.column_stack([components[f'occurrence_{s}'].to_numpy(dtype='float64') for s in seeds]);positive=np.column_stack([components[f'positive_log_{s}'].to_numpy(dtype='float64') for s in seeds])
    need(np.isfinite(probability).all() and np.isfinite(positive).all() and ((probability>=0)&(probability<=1)).all(),'Invalid hurdle components')
    q=np.mean(np.maximum(probability*positive,0).astype('float32').astype('float64'),axis=1)
    return q,np.column_stack([probability.mean(1),np.maximum(positive,0).mean(1)])
def sample_case(case,maximum):
    original=parent.sample_case(case,maximum);panel=Path(case['panel']);cat=pd.read_parquet(panel/'catalog.parquet');selected=cat.loc[cat.sequence_eligible,'series_index'].to_numpy()
    with np.load(case['private_calibration_targets']) as values:observed=values['observed_mask']
    rng=np.random.default_rng(20261009+case['offset_days']);series=[];hours=[]
    for local,s in enumerate(selected):
        available=np.flatnonzero(observed[s]);n=len(available)
        if n:
            h=np.sort(rng.choice(available,min(maximum,n),replace=False));series.extend([local]*len(h));hours.extend(h.tolist())
    series=np.asarray(series,dtype=int);hours=np.asarray(hours,dtype=int);flat=selected[series]*1488+hours
    pieces=[];components=[];seeds=[20261009] if case['dataset']=='main' else [20261009,20261010,20261011]
    for meter in range(4 if case['dataset']=='main' else 3):
        path=HURDLE/'runs'/f"{case['dataset']}_{case['outer_origin']}_prior{case['offset_days']}d_meter{meter}";pieces.append(pd.read_parquet(path/'predictions.parquet'));components.append(pd.read_parquet(path/'components.parquet'))
    pred=pd.concat(pieces).sort_values('original_row_id').reset_index(drop=True);component=pd.concat(components).sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(pred.original_row_id,np.arange(len(pred)));np.testing.assert_array_equal(component.original_row_id,pred.original_row_id);q,head=head_summary(component,seeds);np.testing.assert_array_equal(q,pred.prediction_log)
    pp=np.column_stack([original[0],q[flat]]);need(len(flat)==len(original[1]),'Changed sampling rows')
    state=gate.history_state(np.load(panel/'past_log.npy',mmap_mode='r')[selected,-672:],np.load(panel/'past_mask.npy',mmap_mode='r')[selected,-672:]);x,names=gate.features(state,series,hours,pp)
    oldx,oldnames=gate.features(state,series,hours,pp[:,:4]);np.testing.assert_array_equal(oldx,original[5]);need(oldnames==original[6],'Changed parent features')
    return pp,original[1],original[2],x,names,head[flat],original[7]
def outer_inputs(dataset,origin):
    base,key,meta,location,eligible,p,state=parent.outer_inputs(dataset,origin)
    if dataset=='main':heads,q,pins=heads_source.main_heads(origin,meta)
    else:heads,q,pins=heads_source.external_heads(origin,meta,read(heads_source.EXT/'runs/run_v1/completion.json'))
    head=np.column_stack([np.mean([a for a,b in heads],axis=0),np.mean([np.maximum(b,0) for a,b in heads],axis=0)])
    replay=np.mean([np.maximum(a*b,0).astype('float32').astype('float64') for a,b in heads],axis=0);np.testing.assert_array_equal(replay,q)
    return base,key,meta,location,eligible,np.column_stack([p,q]),state,head,pins
def authenticate(r):
    d=read(PARENT/'gate_prediction_completion_v1.json');need(d['status']=='COMPLETE84_LEARNED_MIXTURE_FORECASTS' and d['release_sha256']==r['parent_release_sha256'],'Parent gates incomplete');verify(d['pins']);verify(d['historical_expert_pins']);parent.ready()
    done=read(HURDLE/'completion.json');need(done['status']=='COMPLETE48_HISTORICAL_HURDLE_JOBS_288_FITS' and done['release_sha256']==r['hurdle_release_sha256'],'Historical hurdle incomplete')
    keys=['dataset','outer_origin','offset_days','meter'];expected={tuple(j[k] for k in keys) for j in read(HURDLE/'release.json')['jobs']};actual=[tuple(j[k] for k in keys) for j in done['results']];need(len(actual)==len(set(actual))==48 and set(actual)==expected,'Wrong hurdle roster')
    for item in done['results']:
        path=Path(item['path']);need(item['status']=='COMPLETE' and sha(path/'result.json')==item['receipt_sha256'],'Changed historical hurdle result');receipt=read(path/'result.json');need(receipt['release_sha256']==r['hurdle_release_sha256'] and not receipt['outer_targets_read'] and not receipt['calibration_targets_read'],'Unsafe historical hurdle')
        for name,key in [('predictions.parquet','prediction_sha256'),('components.parquet','component_sha256')]:need(sha(path/name)==receipt[key],'Changed historical hurdle artifact')
    return d
def freeze():
    checks=read(HERE/'checks.json');need(checks['status']=='PASS_NINE_FIVE_EXPERT_FITS_FEATURE_ABLATIONS_SAMPLE_ASSEMBLY_AND_TWO_REAL_OUTER_REPLAYS','Unchecked five-expert integration');verify(checks['source_pins'])
    prior_path=PARENT/'gate_release_v1.json';h_path=HURDLE/'release.json';prior=read(prior_path);pins={**prior['pins'],str(prior_path):sha(prior_path),str(h_path):sha(h_path)}
    need(sha(prior_path)=='a384bc28011b53529aaf53d763a3b4afedb350219acbc32b447f3a17b351e6f3' and sha(h_path)=='4056b6ff1eb497ac8960fc1295c9e80f74e33b60372a88e0f710510509c8c492','Changed dependency releases')
    for p in list(HERE.glob('*.py'))+[HERE/'checks.json',TS/'hurdle_history_v1/run_candidate.py',TS/'hurdle_history_v1/components.py']:pins[str(p)]=sha(p)
    history=read(TS/'hurdle_history_v1/runs/run_v1/completion.json');pins.update(history['input_pins'])
    for ds,origins in prior['origins'].items():
        root=strong_root(ds);done=read(root/'prediction_completion.json');pins.update(done['pins'])
        for path in [root/'release.json',root/'prediction_completion.json',root/'scoring/per_origin.csv']:pins[str(path)]=sha(path)
    verify(pins);write(HERE/'release.json',{'status':'FROZEN63_FIVE_EXPERT_GATE_FITS_AND105_COMPARISON_SETS','created_at':datetime.now(timezone.utc).isoformat(),'pins':pins,'origins':prior['origins'],'parent_release_sha256':sha(prior_path),'hurdle_release_sha256':sha(h_path),'arms':ARMS,'new_arms':NEW,'controls':CONTROLS,'new_fits':63,'new_forecasts':70,'control_scores':35,'max_samples_per_stream_per_inner_case':64,'versions':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','pyarrow']},'expert_order':['LGB127','weekly_mean28d','Chronos2','TimesFM3','ordinary_hurdle'],'optimization':'Reuse unchanged parent convex global optimizer and regularized linear softmax;ridge0.001,max250iterations,convergence required. No outer tuning.','head_features':'Average occurrence probability and average clipped positive-log output across the same seeds. The hurdle point remains the average of within-seed products; never a product of averaged heads.','fallback':'All10newarms use equal5 for histories failing the existing eligibility test. This fallback includes one-fifth hurdle and four-fifths directLGB. Control fallbacks remain unchanged; equal5 is the matched fallback control.','calibration':'Same two historical cases, sampled rows and inverse sampling weights as original learned mixture. Add only authenticated out-of-time hurdle forecasts.','limits':prior['limitations']+['Generic and load-conditioned gates are established methods; novelty not demonstrated.','Head features may improve access to expert information without proving new learning algorithm.','New fallback differs from some old controls; all new arms share exactly the same equal5 fallback.','Adaptive development, one gate fit per origin; no multiplicity adjustment.']});print('FROZEN',sha(HERE/'release.json'),flush=True)
def load_release(digest):
    need(sha(HERE/'release.json')==digest,'Changed release');r=read(HERE/'release.json');verify(r['pins'])
    for name,version in r['versions'].items():need(importlib.metadata.version(name)==version,'Changed gate runtime')
    return r
def generate(r,digest):
    previous=authenticate(r);dest=HERE/'predictions';dest.mkdir(exist_ok=False);items=[];pins={};fit_count=0;weights=[]
    for dataset,origins in r['origins'].items():
        for origin in origins:
            cases=[c for c in read(PARENT/'preparation_completion_v1.json')['cases'] if (c['dataset'],c['outer_origin'])==(dataset,origin)];need(len(cases)==2,'Wrong calibration cases');blocks=[sample_case(c,64) for c in cases]
            p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks]);x=np.concatenate([b[3] for b in blocks]);names=blocks[0][4];h=np.concatenate([b[5] for b in blocks]);need(all(b[4]==names for b in blocks),'Changed feature roster')
            old=read(PARENT/'gate_models'/f'{dataset}_{origin}'/'training_receipt.json');need(old['samples']==len(y) and old['cases']==[b[6] for b in blocks],'Changed parent calibration sample')
            modeldir=HERE/'models'/f'{dataset}_{origin}';modeldir.mkdir(parents=True,exist_ok=False);models={}
            for arm in MODELS:
                model=fit_model(p,y,w,x,names,h,arm,models.get('global5'));write(modeldir/(arm+'.json'),model);restored=read(modeldir/(arm+'.json'));a,wa=predict_model(model,p[:512],x[:512],names,h[:512],arm);b,wb=predict_model(restored,p[:512],x[:512],names,h[:512],arm);np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(wa,wb);models[arm]=restored;fit_count+=1;print('FITTED',dataset,origin,arm,flush=True)
            write(modeldir/'training_receipt.json',{'cases':[b[6] for b in blocks],'samples':len(y),'weights_sum':float(w.sum()),'models':MODELS,'outer_targets_read':False})
            base,key,meta,location,eligible,experts,state,head,source_pins=outer_inputs(dataset,origin);pins.update(source_pins);q=experts.mean(1);outputs={a:q.copy() for a in NEW};sums={a:np.zeros(5) for a in MODELS};eligible_rows=np.flatnonzero(eligible)
            for start in range(0,len(eligible_rows),65536):
                take=eligible_rows[start:start+65536];raw,nn=gate.features(state,location[take],meta.horizon_hour.to_numpy()[take],experts[take])
                for arm,model in models.items():pred,ww=predict_model(model,experts[take],raw,nn,head[take],arm);outputs[arm][take]=pred;sums[arm]+=ww.sum(0)
            outputs['hurdle']=experts[:,4]
            path=strong_root(dataset)/'predictions'/f'{origin}_half_hurdle_equal4.parquet';f=pd.read_parquet(path);np.testing.assert_array_equal(f[key],base[key]);outputs['half_hurdle_equal4']=f.prediction_log.to_numpy()
            for arm in ['equal3_chronos','equal4','conditional4']:
                item=next(i for i in previous['predictions'] if (i['dataset'],i['origin'],i['arm'])==(dataset,origin,arm));f=pd.read_parquet(item['path']);np.testing.assert_array_equal(f[key],base[key]);outputs[arm]=f.prediction_log.to_numpy()
            for arm in ARMS:
                if arm in NEW:np.testing.assert_array_equal(outputs[arm][~eligible],q[~eligible])
                path=dest/f'{dataset}_{origin}_{arm}.parquet';pd.DataFrame({key:base[key],'prediction_log':outputs[arm]}).to_parquet(path,index=False);pins[str(path)]=sha(path);items.append({'dataset':dataset,'origin':origin,'arm':arm,'path':str(path),'new':arm in NEW})
            for path in modeldir.iterdir():pins[str(path)]=sha(path)
            weights.extend({'dataset':dataset,'origin':origin,'arm':arm,'mean_eligible_weights':(v/len(eligible_rows)).tolist()} for arm,v in sums.items());del blocks,p,y,w,x,h,models,outputs,experts;gc.collect()
    need(fit_count==63 and len(items)==105,'Incomplete five-expert roster');verify(r['pins']);write(HERE/'prediction_completion.json',{'status':'COMPLETE63_HURDLE_GATE_FITS_AND105_FORECASTS','release_sha256':digest,'fits':fit_count,'predictions':items,'pins':pins,'parent_completion_sha256':sha(PARENT/'gate_prediction_completion_v1.json'),'weight_diagnostics':weights,'outer_targets_read':False})
if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1);a=argparse.ArgumentParser();a.add_argument('mode',choices=['freeze','predict']);a.add_argument('--sha256');args=a.parse_args();freeze() if args.mode=='freeze' else generate(load_release(args.sha256),args.sha256)
