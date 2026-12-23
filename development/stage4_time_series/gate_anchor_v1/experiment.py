"""Two-expert ablation of the reference weights used by ridge regularization."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,importlib.util,importlib.metadata,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;PARENT=TS/'learned_two_expert_v1'
sys.path.insert(0,str(TS))
from panel import *
sp=importlib.util.spec_from_file_location('anchor_parent',PARENT/'experiment.py');parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
gate=parent.gate
NEW=['uniform_generic2','uniform_conditional2'];ARMS=parent.ARMS+NEW


def event(state,**kw):
    row=dict(time=datetime.datetime.now().astimezone().isoformat(),pid=os.getpid(),state=state,**kw)
    with (ROOT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    print(row,flush=True)


def freeze():
    check=read(ROOT/'checks.json');need(check['status']=='PASS_IDENTICAL_FUNCTION_CLASS_DIFFERENT_RIDGE_REFERENCE_AND_UNIFORM_FITS','Unchecked anchor')
    verify(check['source_pins']);prior=read(PARENT/'release.json');done=read(PARENT/'prediction_completion.json')
    need(done['status']=='COMPLETE28_TWO_EXPERT_FORECASTS','Parent incomplete')
    need(read(PARENT/'gate_scoring_v1/interpretation_validation.json')['status']=='PASS28_RESULTS_12_MAIN_GROUP_STRATUM_RECONCILIATIONS_AND10_PAIRED_POINT_REPLAYS','Parent scores unverified')
    pins={**prior['pins'],**done['pins'],**done['historical_expert_pins']}
    for path in list(ROOT.glob('*.py'))+[ROOT/'checks.json',ROOT/'scorer_derivation.json',PARENT/'release.json',PARENT/'prediction_completion.json',PARENT/'gate_scoring_v1/per_origin.csv',PARENT/'gate_scoring_v1/interpretation_validation.json']:
        pins[str(path)]=sha(path)
    verify(pins)
    write(ROOT/'release.json',dict(status='FROZEN_UNIFORM_REFERENCE_ABLATION_14_NEW_FITS_42_COMPARISONS',pins=pins,origins=prior['origins'],arms=ARMS,versions=prior['versions'],
        new_fits=14,new_forecasts=14,unchanged_control_forecasts=28,parent_release_sha256=sha(PARENT/'release.json'),
        hypothesis='The previous main July global prior assigned98.714percent to LGB. Compare uniform prior with learned prior in the same penalized softmax gate. This changes the ridge reference, not the unpenalized function class.',
        fixed_settings='Same exact sampled historical rows, features, weighted standardization, ridge0.001 including intercept, variance scaling, optimizer tolerances and250iteration limit. Uniform weights[0.5,0.5], no sweep. Same directLGB fallback.',
        chronology='Defined after examining both datasets from the two-expert study. Adaptive development, not pre-registered independent confirmation.',
        limitations=prior['limitations']+['Only prior anchoring differs; no algorithmic novelty claim. Repeated development analysis and unadjusted intervals. All14 new forecasts complete before all42 comparisons are scored.']))
    print('FROZEN',sha(ROOT/'release.json'),flush=True)


def generate(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');r=read(ROOT/'release.json');verify(r['pins'])
    for k,v in r['versions'].items():need(importlib.metadata.version(k)==v,'Changed runtime')
    old=read(PARENT/'prediction_completion.json');items=list(old['predictions']);pins=dict(old['pins']);expert_pins=dict(old['historical_expert_pins']);diagnostics=[]
    dest=ROOT/'predictions';dest.mkdir(exist_ok=False);cases_all=read(parent.PARENT/'preparation_completion_v1.json')['cases'];fits=0
    for dataset,origins in r['origins'].items():
        for origin in origins:
            cases=[c for c in cases_all if c['dataset']==dataset and c['outer_origin']==origin];need(len(cases)==2,'Wrong cases')
            for c in cases:parent.authenticate_case(c)
            blocks=[parent.sample_case(c) for c in cases]
            p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks]);x=np.concatenate([b[3] for b in blocks]);names=blocks[0][4]
            prior_receipt=read(PARENT/'models'/f'{dataset}_{origin}'/'training_receipt.json')
            need(prior_receipt['cases']==[b[5] for b in blocks] and prior_receipt['samples']==len(y),'Changed calibration sample')
            modeldir=ROOT/'models'/f'{dataset}_{origin}';modeldir.mkdir(parents=True,exist_ok=False);models={}
            for arm,selector in zip(NEW,['generic3','conditional3']):
                m=gate.fit_conditional(p,y,w,x,names,selector,{'weights':[.5,.5]})
                m['experiment_arm']=arm;m['ridge_reference']='uniform';np.testing.assert_array_equal(m['prior'],[.5,.5])
                path=modeldir/(arm+'.json');write(path,m);restored=read(path)
                np.testing.assert_array_equal(gate.predict(m,p[:512],x[:512],names)[0],gate.predict(restored,p[:512],x[:512],names)[0])
                models[arm]=restored;fits+=1
            write(modeldir/'training_receipt.json',dict(cases=[b[5] for b in blocks],samples=len(y),models=list(models),outer_targets_read=False))
            event('FITTED_TWO_UNIFORM_REFERENCE_GATES',dataset=dataset,origin=origin)
            base,key,meta,location,eligible,p,state=parent.outer_inputs(dataset,origin);rows=np.flatnonzero(eligible)
            outputs={a:p[:,0].copy() for a in NEW};sums={a:np.zeros(2) for a in NEW}
            for start in range(0,len(rows),65536):
                take=rows[start:start+65536];x,names=gate.features(state,location[take],meta.horizon_hour.to_numpy()[take],p[take])
                for arm,m in models.items():
                    q,ww=gate.predict(m,p[take],x,names);outputs[arm][take]=q;sums[arm]+=ww.sum(0)
            for arm,q in outputs.items():
                need(np.isfinite(q).all() and (q>=0).all(),'Invalid forecast');np.testing.assert_array_equal(q[~eligible],p[~eligible,0])
                path=dest/f'{dataset}_{origin}_{arm}.parquet';pd.DataFrame({key:base[key],'prediction_log':q}).to_parquet(path,index=False)
                pins[str(path)]=sha(path);items.append(dict(dataset=dataset,origin=origin,arm=arm,path=str(path),rows=len(q)))
                diagnostics.append(dict(dataset=dataset,origin=origin,arm=arm,mean_eligible_weights=(sums[arm]/len(rows)).tolist()))
            for path in modeldir.iterdir():pins[str(path)]=sha(path)
            event('PREDICTED_TWO_UNIFORM_REFERENCE_ARMS',dataset=dataset,origin=origin)
    need(fits==14 and len(items)==42,'Incomplete study')
    write(ROOT/'prediction_completion.json',dict(status='COMPLETE14_NEW_ANCHOR_FORECASTS_AND28_CONTROLS',release_sha256=digest,predictions=items,pins=pins,historical_expert_pins=expert_pins,
        weight_diagnostics=diagnostics,gate_model_fits=fits,outer_targets_read=False,final_test_read=False))


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:generate(sys.argv[2])
