"""Missing matched four-expert controls, registered before pending core scores."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,importlib.util,importlib.metadata,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;PARENT=TS/'learned_hybrid_v3'
sys.path.insert(0,str(PARENT));sys.path.insert(0,str(TS))
from panel import *
sp=importlib.util.spec_from_file_location('matched_four_parent',PARENT/'run_gate.py');parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
CONTROLS=['equal4','global4','conditional4']
NEW=['generic4','no_support4','no_stability4','no_horizon4','no_zero4']
ARMS=CONTROLS+NEW

def fit(p,y,w,x,names,arm,anchor):
    need(p.shape[1]==4 and arm in NEW,'Expected a registered four-expert control')
    selector='generic3' if arm=='generic4' else arm
    m=parent.fit_conditional(p,y,w,x,names,selector,anchor)
    m['arm']=arm;m['feature_selector_alias']=selector;m['experts']=4
    return m

def event(state,**kw):
    r=dict(time=datetime.datetime.now().astimezone().isoformat(),pid=os.getpid(),state=state,**kw)
    with (ROOT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(r)+'\n')
    print(r,flush=True)

def freeze():
    need(not (ROOT/'release.json').exists(),'Existing release')
    need(not (PARENT/'gate_prediction_completion_v1.json').exists(),'Core predictions already complete; reassess registration timing')
    c=read(ROOT/'checks.json');need(c['status']=='PASS_FIVE_MATCHED_CONTROLS_SERIALIZATION_FEATURE_ISOLATION_AND_REAL_INPUTS','Incomplete integration checks')
    verify(c['source_pins'])
    guard=read(ROOT/'score_guard_checks.json');need(guard['status']=='PASS_INCOMPLETE_AND_DUPLICATE_FORECAST_REJECTION_BEFORE_SCORING','Scorer guards unchecked');verify(guard['source_pins'])
    prior=read(PARENT/'gate_release_v1.json')
    pins=dict(prior['pins']);pins[str(PARENT/'gate_release_v1.json')]=sha(PARENT/'gate_release_v1.json')
    for p in [*ROOT.glob('*.py'),ROOT/'checks.json',ROOT/'score_guard_checks.json',ROOT/'scorer_derivation.json']:pins[str(p)]=sha(p)
    verify(pins)
    r=dict(status='FROZEN35_MATCHED_FOUR_EXPERT_CONTROL_FITS_56_FORECAST_SETS',created_at=datetime.datetime.now().astimezone().isoformat(),
      parent_release_sha256=sha(PARENT/'gate_release_v1.json'),pins=pins,origins=prior['origins'],arms=ARMS,new_arms=NEW,control_arms=CONTROLS,
      new_fits=35,new_forecasts=35,reused_control_forecasts=21,
      versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','pyarrow']},
      expert_order=['LGB127','weekly_mean28d','Chronos2','TimesFM3'],
      rationale='Existing four-expert conditional gate lacks a same-pool generic gate and descriptor-removal controls. This extension isolates descriptor contribution without adding experts or changing any running release.',
      calibration='Unchanged parent.sample_case; two historical origins,64 hours per eligible stream, fixed seeds and case-balanced inverse-sampling weights. Same four-expert matrix and features as conditional4.',
      anchor='Reuse and authenticate the parent global4 model for the same origin; no refit or target-selected anchor.',
      optimization='Same linear softmax, weighted train-only standardization,clip8,ridge0.001,L-BFGS-B maximum250 and required convergence.',
      fallback='All three reused controls and five new controls use the identical direct LightGBM fallback.',
      registration_scope='Frozen before pending four-expert learned predictions and their outer scoring; older development results were already observed.',
      all_new_forecasts_before_new_scoring=True,primary_promoted=False,final_test_read=False,
      transfer_followup='Apply these same five unchanged source gates to the already registered four COFACTOR2020 origins and two weather scenarios, using latest source origins2016-08-01 and2019-10-01. No target scaler fitting or source selection. Reserved2021+ remains excluded.',
      limitations=prior['limitations']+['Necessary matched ablations, not a new model family or new algorithm.','No independent final evaluation, no multiplicity-adjusted superiority claim.'])
    write(ROOT/'release.json',r);print('FROZEN',sha(ROOT/'release.json'))

def generate(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');r=read(ROOT/'release.json');verify(r['pins'])
    for k,v in r['versions'].items():need(importlib.metadata.version(k)==v,'Changed runtime '+k)
    historical=parent.ready();parentdone=read(PARENT/'gate_prediction_completion_v1.json')
    need(parentdone['status']=='COMPLETE84_LEARNED_MIXTURE_FORECASTS' and parentdone['release_sha256']==r['parent_release_sha256'],'Incomplete or changed parent predictions')
    verify(parentdone['pins'])
    scorepath=PARENT/'gate_scoring_v1/per_origin.csv'
    parent_scores=pd.read_csv(scorepath);replay=parent_scores[parent_scores.arm.isin(CONTROLS)].copy()
    need(len(replay)==21,'Incomplete parent control scores')
    replay.to_csv(ROOT/'control_replay.csv',index=False)
    allcases=read(PARENT/'preparation_completion_v1.json')['cases'];dest=ROOT/'predictions';dest.mkdir(exist_ok=False)
    outputs=[];pins={str(ROOT/'control_replay.csv'):sha(ROOT/'control_replay.csv'),str(scorepath):sha(scorepath)};fits=0
    for ds,origins in r['origins'].items():
        for origin in origins:
            cases=[c for c in allcases if c['dataset']==ds and c['outer_origin']==origin];need(len(cases)==2,'Wrong calibration cases')
            blocks=[parent.sample_case(c,64) for c in cases]
            p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks]);x=np.concatenate([b[5] for b in blocks]);names=blocks[0][6]
            need(all(b[6]==names for b in blocks),'Changed feature order')
            modeldir=PARENT/'gate_models'/f'{ds}_{origin}';anchorpath=modeldir/'global4.json';receiptpath=modeldir/'training_receipt.json'
            for q in [anchorpath,receiptpath]:need(sha(q)==parentdone['pins'][str(q)],'Changed parent model/receipt');pins[str(q)]=sha(q)
            receipt=read(receiptpath);need(receipt['cases']==[b[7] for b in blocks] and receipt['samples']==len(y) and receipt['outer_targets_read'] is False,'Parent sample receipt differs')
            anchor=read(anchorpath);loss=float(np.sum((w/w.sum())*(p@np.asarray(anchor['weights'])-y)**2))
            np.testing.assert_allclose(loss,anchor['train_mse'],rtol=1e-11,atol=1e-12)
            folder=ROOT/'models'/f'{ds}_{origin}';folder.mkdir(parents=True,exist_ok=False);models={}
            for arm in NEW:
                m=fit(p,y,w,x,names,arm,anchor);q=folder/(arm+'.json');write(q,m);restored=read(q)
                np.testing.assert_array_equal(parent.predict(m,p[:1024],x[:1024],names)[0],parent.predict(restored,p[:1024],x[:1024],names)[0])
                models[arm]=restored;fits+=1
            write(folder/'training_receipt.json',dict(cases=[b[7] for b in blocks],samples=len(y),models=NEW,anchor_path=str(anchorpath),anchor_sha256=sha(anchorpath),outer_targets_read=False))
            base,key,meta,location,eligible,experts,state=parent.outer_inputs(ds,origin);idx=np.flatnonzero(eligible)
            predictions={arm:experts[:,0].copy() for arm in NEW}
            for start in range(0,len(idx),65536):
                take=idx[start:start+65536];xx,nn=parent.features(state,location[take],meta.horizon_hour.to_numpy()[take],experts[take])
                for arm,model in models.items():predictions[arm][take]=parent.predict(model,experts[take],xx,nn)[0]
            for arm in CONTROLS:
                matches=[a for a in parentdone['predictions'] if (a['dataset'],a['origin'],a['arm'])==(ds,origin,arm)];need(len(matches)==1,'Nonunique control')
                item=matches[0];path=Path(item['path']);need(sha(path)==parentdone['pins'][str(path)],'Changed control prediction');f=pd.read_parquet(path)
                np.testing.assert_array_equal(f[key],base[key]);np.testing.assert_allclose(f.prediction_log.to_numpy()[~eligible],experts[~eligible,0],rtol=0,atol=1e-12)
                outputs.append(dict(dataset=ds,origin=origin,arm=arm,path=str(path),rows=len(f)));pins[str(path)]=sha(path)
            for arm,q in predictions.items():
                need(np.isfinite(q).all() and (q>=0).all(),'Invalid forecast');np.testing.assert_array_equal(q[~eligible],experts[~eligible,0])
                path=dest/f'{ds}_{origin}_{arm}.parquet';pd.DataFrame({key:base[key],'prediction_log':q}).to_parquet(path,index=False)
                outputs.append(dict(dataset=ds,origin=origin,arm=arm,path=str(path),rows=len(q)));pins[str(path)]=sha(path)
            for q in folder.iterdir():pins[str(q)]=sha(q)
            event('COMPLETED_FIVE_MATCHED_CONTROL_FITS',dataset=ds,origin=origin)
    need(fits==35 and len(outputs)==56,'Incomplete matched controls')
    expected={(ds,o,a) for ds,oo in r['origins'].items() for o in oo for a in ARMS}
    need({(a['dataset'],a['origin'],a['arm']) for a in outputs}==expected,'Wrong forecast inventory')
    write(ROOT/'prediction_completion.json',dict(status='COMPLETE56_MATCHED_FOUR_EXPERT_FORECASTS_35_FITS',release_sha256=digest,predictions=outputs,pins=pins,historical_expert_pins=historical,
      parent_completion_sha256=sha(PARENT/'gate_prediction_completion_v1.json'),gate_model_fits=35,outer_targets_read=False,final_test_read=False))

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='predict':generate(sys.argv[2])
    else:raise ValueError('Unknown command')
