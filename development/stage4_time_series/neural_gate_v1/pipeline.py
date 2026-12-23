import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import sys,json,hashlib,argparse,importlib.metadata,gc
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;TS=HERE.parent;R=TS.parent;PARENT=TS/'learned_hybrid_v3'
sys.path.insert(0,str(PARENT))
import run_gate as parent
from neural_gate import ARMS as NEW,SPEC,fit,predict
import numpy as np
import pandas as pd
import pyarrow as pa
CONTROLS=['equal3_chronos','equal4','generic3','conditional3','conditional4','half_hurdle_equal4'];ARMS=CONTROLS+NEW
read,write,sha,verify,need=parent.read,parent.write,parent.sha,parent.verify,parent.need
def strong_root(dataset):return R/('stage3/hurdle_ensemble_v1' if dataset=='main' else 'external_candidates/cu_bems/hurdle_ensemble_v1')
def freeze():
    ch=read(HERE/'checks.json');need(ch['status']=='PASS_FOUR_NEURAL_GATES_LEARNING_CONVEXITY_FEATURE_ISOLATION_BATCH_EDGE_AND_RELOAD' and ch['neural_gate_sha256']==sha(HERE/'neural_gate.py'),'Unchecked neural gates')
    integration=read(HERE/'pipeline_checks.json');need(integration['status']=='PASS_SYNTHETIC_CALIBRATION_FOUR_FITS_AND_TWO_DATASET_FORECAST_ASSEMBLY','Unchecked pipeline');verify(integration['source_pins'])
    p=PARENT/'gate_release_v1.json';need(sha(p)=='a384bc28011b53529aaf53d763a3b4afedb350219acbc32b447f3a17b351e6f3','Changed parent')
    prior=read(p);pins={**prior['pins'],str(p):sha(p)}
    for f in HERE.glob('*.py'):pins[str(f)]=sha(f)
    pins[str(HERE/'checks.json')]=sha(HERE/'checks.json')
    pins[str(HERE/'pipeline_checks.json')]=sha(HERE/'pipeline_checks.json')
    for ds in ['main','external']:
        root=strong_root(ds);done=read(root/'prediction_completion.json')
        for f in [root/'release.json',root/'prediction_completion.json',root/'scoring/per_origin.csv']:pins[str(f)]=sha(f)
        for origin in prior['origins'][ds]:
            path=root/'predictions'/f'{origin}_half_hurdle_equal4.parquet';pins[str(path)]=done['pins'][str(path)]
    verify(pins)
    write(HERE/'release.json',{'status':'FROZEN28_NEURAL_ROUTER_FITS_AND70_FORECAST_COMPARISON','created_at':datetime.now(timezone.utc).isoformat(),'pins':pins,'origins':prior['origins'],'parent_release_sha256':sha(p),'new_arms':NEW,'control_arms':CONTROLS,'arms':ARMS,'spec':SPEC,
      'max_samples_per_stream_per_inner_case':prior['max_samples_per_stream_per_inner_case'],'new_fits':28,'new_forecasts':28,'reused_controls':42,
      'versions':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','torch','pyarrow']},
      'calibration':'Exactly the parent sampled pre-origin rows and inverse sampling weights; reuse parent global weights as initialization priors. No outer targets in fitting.',
      'network':'256/128/64 ELU hidden units; BatchNorm; dropout0.3 after first two layers; residual logits anchored at parent global prior; CPUfloat32 training, normalized float64 prediction weights.',
      'objectives':'MSE arms optimize weighted mixture squared log error scaled by calibration variance. CE arm classifies the least-squared-error expert on TIME-OUT-OF-SAMPLE calibration predictions, not in-sample expert fits.',
      'selection':'Fixed80epochs without early stopping, candidate selection or hyperparameter search. Generic3 versus conditional3 uses identical architecture, objective, budget and sampled outcomes; only feature groups differ.',
      'relation_to_AMMoE':'Architecture/objective-inspired controlled adaptation, not exact reproduction: existing expert pool, chronological calibration, loss-weighted samples, global anchor and fixed epochs differ from published code.',
      'limits':prior['limitations']+['Fixed-budget neural controls; convergence not established by completing80epochs.','Single initialization seed; adaptive development and no multiplicity correction.','No claim that nonlinear routing or generic MoE is novel.','Strong hurdle hybrid included as a control but hurdle is not yet an inner-calibration expert of these routers.']})
    print('FROZEN',sha(HERE/'release.json'),flush=True)
def authenticate(r):
    d=read(PARENT/'gate_prediction_completion_v1.json');need(d['status']=='COMPLETE84_LEARNED_MIXTURE_FORECASTS' and d['release_sha256']==r['parent_release_sha256'],'Parent gates incomplete');verify(d['pins']);verify(d['historical_expert_pins']);parent.ready();return d
def generate(r,digest):
    previous=authenticate(r);prepared=read(PARENT/'preparation_completion_v1.json');dest=HERE/'predictions';dest.mkdir(exist_ok=False);items=[];pins={};weights_report=[];fit_count=0
    for dataset,origins in r['origins'].items():
        for origin in origins:
            cases=[c for c in prepared['cases'] if c['dataset']==dataset and c['outer_origin']==origin];need(len(cases)==2,'Wrong calibration cases')
            blocks=[parent.sample_case(c,r['max_samples_per_stream_per_inner_case']) for c in cases];p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks]);x3=np.concatenate([b[3] for b in blocks]);n3=blocks[0][4];x4=np.concatenate([b[5] for b in blocks]);n4=blocks[0][6]
            need(all(b[4]==n3 and b[6]==n4 for b in blocks),'Feature roster changed');models={}
            parent_dir=PARENT/'gate_models'/f'{dataset}_{origin}';modeldir=HERE/'models'/f'{dataset}_{origin}'
            prior_train=read(parent_dir/'training_receipt.json');need(prior_train['samples']==len(y) and prior_train['cases']==[b[7] for b in blocks],'Changed calibration sampling')
            for arm in NEW:
                four='4_' in arm;k=4 if four else 3;source_prior=read(parent_dir/f'global{k}.json')['weights'];model,meta=fit(p[:,:k],y,w,x4 if four else x3,n4 if four else n3,arm,source_prior,modeldir/arm,spec=r['spec']);models[arm]=(model,meta);fit_count+=1;print('FIT',dataset,origin,arm,flush=True)
            write(modeldir/'calibration_receipt.json',{'status':'FOUR_NEURAL_GATES_ON_IDENTICAL_PARENT_CALIBRATION','cases':[b[7] for b in blocks],'samples':len(y),'weights_sum':float(w.sum()),'outer_targets_read':False,'models':NEW})
            base,key,meta,location,eligible,experts,state=parent.outer_inputs(dataset,origin);eligible_rows=np.flatnonzero(eligible);outputs={a:experts[:,0].copy() for a in NEW};sums={a:np.zeros(4 if '4_' in a else 3) for a in NEW}
            for start in range(0,len(eligible_rows),65536):
                take=eligible_rows[start:start+65536];h=meta.horizon_hour.to_numpy()[take];pp=experts[take];x3o,n3o=parent.features(state,location[take],h,pp[:,:3]);x4o,n4o=parent.features(state,location[take],h,pp)
                for arm,(model,metadata) in models.items():
                    four='4_' in arm;k=4 if four else 3;q,ww=predict(model,metadata,pp[:,:k],x4o if four else x3o,n4o if four else n3o);outputs[arm][take]=q;sums[arm]+=ww.sum(0)
            for arm,q in outputs.items():
                np.testing.assert_array_equal(q[~eligible],experts[~eligible,0]);path=dest/f'{dataset}_{origin}_{arm}.parquet';pd.DataFrame({key:base[key],'prediction_log':q}).to_parquet(path,index=False);pins[str(path)]=sha(path);items.append({'dataset':dataset,'origin':origin,'arm':arm,'path':str(path),'rows':len(q),'new':True});weights_report.append({'dataset':dataset,'origin':origin,'arm':arm,'mean_eligible_weights':(sums[arm]/len(eligible_rows)).tolist()})
            for arm in CONTROLS:
                if arm=='half_hurdle_equal4':path=strong_root(dataset)/'predictions'/f'{origin}_{arm}.parquet'
                else:path=Path(next(i['path'] for i in previous['predictions'] if i['dataset']==dataset and i['origin']==origin and i['arm']==arm))
                f=pd.read_parquet(path);np.testing.assert_array_equal(f[key],base[key]);need(np.isfinite(f.prediction_log).all(),'Invalid control');pins[str(path)]=sha(path);items.append({'dataset':dataset,'origin':origin,'arm':arm,'path':str(path),'rows':len(f),'new':False})
            for path in modeldir.rglob('*'):
                if path.is_file():pins[str(path)]=sha(path)
            del blocks,p,y,w,x3,x4,models,experts,outputs;gc.collect();print('PREDICTED_ALL',dataset,origin,flush=True)
    need(fit_count==28 and len(items)==70 and sum(i['new'] for i in items)==28,'Wrong result roster');verify(r['pins'])
    write(HERE/'prediction_completion.json',{'status':'COMPLETE28_NEURAL_ROUTER_FITS_AND70_FORECASTS','release_sha256':digest,'fits':fit_count,'predictions':items,'pins':pins,'parent_completion_sha256':sha(PARENT/'gate_prediction_completion_v1.json'),'weight_diagnostics':weights_report,'outer_targets_read':False})
def load_release(digest):
    need(sha(HERE/'release.json')==digest,'Changed neural release');r=read(HERE/'release.json');verify(r['pins'])
    for k,v in r['versions'].items():need(importlib.metadata.version(k)==v,'Changed runtime '+k)
    return r
if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1);p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','predict']);p.add_argument('--sha256');a=p.parse_args()
    if a.mode=='freeze':freeze()
    else:generate(load_release(a.sha256),a.sha256)
