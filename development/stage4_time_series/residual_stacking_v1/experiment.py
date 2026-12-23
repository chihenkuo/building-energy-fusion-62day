"""Nested historical stacking on the identical four-expert calibration rows."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import sys,importlib.util,importlib.metadata,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;PARENT=TS/'learned_hybrid_v3'
sys.path.insert(0,str(PARENT));sys.path.insert(0,str(TS))
from panel import *
sp=importlib.util.spec_from_file_location('residual_parent',PARENT/'run_gate.py');parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
mp=importlib.util.spec_from_file_location('residual_models',ROOT/'models.py');models=importlib.util.module_from_spec(mp);mp.loader.exec_module(models)
CONTROLS=['equal4','half_hurdle_equal4','equal3_chronos'];ARMS=CONTROLS+['global4']+models.ARMS


def strong_root(ds):return TS.parent/('stage3/hurdle_ensemble_v1' if ds=='main' else 'external_candidates/cu_bems/hurdle_ensemble_v1')


def event(state,**kw):
    row=dict(time=datetime.datetime.now().astimezone().isoformat(),pid=os.getpid(),state=state,**kw)
    with (ROOT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    print(row,flush=True)


def freeze():
    checks=read(ROOT/'checks.json');need(checks['status']=='PASS_NONCONVEX_CALIBRATION_SERIALIZATION_WEIGHTED_INTERCEPT_AND_RUNTIME_FEATURE_PARITY','Unchecked stackers');verify(checks['source_pins'])
    prior=read(PARENT/'gate_release_v1.json');pins=dict(prior['pins']);pins[str(PARENT/'gate_release_v1.json')]=sha(PARENT/'gate_release_v1.json')
    old=pd.read_csv(TS/'lstm_fusion_v1/control_replay.csv');old=old[old.arm!='lstm_native'].copy()
    fixed_path=TS/'reliability_hybrid_v1/scoring_v1/per_origin.csv';extra=pd.read_csv(fixed_path);extra=extra[extra.arm=='equal3_chronos']
    columns=['dataset','origin','arm','rows','rmsle','macro_stream_rmsle'];control=pd.concat([old[columns],extra[columns]],ignore_index=True)
    need(len(control)==21,'Wrong controls');control.to_csv(ROOT/'control_replay.csv',index=False)
    for ds in prior['origins']:
        root=strong_root(ds);done=read(root/'prediction_completion.json');pins.update(done['pins']);pins[str(root/'prediction_completion.json')]=sha(root/'prediction_completion.json')
    for path in list(ROOT.glob('*.py'))+[ROOT/'checks.json',ROOT/'control_replay.csv',ROOT/'scorer_derivation.json',fixed_path,TS/'lstm_fusion_v1/control_replay.csv',ROOT/'runtime_fixture.npz',ROOT/'runtime_fixture.json']:
        pins[str(path)]=sha(path)
    verify(pins)
    write(ROOT/'release.json',dict(status='FROZEN28_META_FITS_AND49_STACKING_FORECASTS',pins=pins,origins=prior['origins'],arms=ARMS,
        versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','lightgbm']},new_fits=28,new_forecasts=28,control_forecasts=21,
        features='Same full12 history, horizon and four-expert prediction features as conditional4. No future target/mask, site/stream identifier or extra weather variable.',
        sampling='Call unchanged parent.sample_case:two historical origins,64 hours per eligible stream, identical seeds and case-balanced inverse sampling weights. All144 historical experts authenticated first.',
        models='Global convex weights; ridge0.01 residual with unpenalized intercept; LightGBM direct and equal4-residual controls,300trees,15leaves,learning_rate0.03,min_child_samples128,lambda10,CPU2. No outer-selected hyperparameters.',
        normalization='Weighted train-only feature mean/std with min1e-5,clip8. Direct and residual targets use the same training-target standard deviation with min1e-3. LightGBM weights rescaled to mean1 so regularization and Hessian limits have conventional scale.',
        fallback='Direct LGB for all new models and equal3/equal4. Existing hurdle comparator retains a different fallback.',
        runtime='Uses existing neural environment with LightGBM, without modifying the active time-series environment. Actual outer-feature and PCG64 sampling parity checked across runtimes; global4 is fitted in this same environment as the stackers.',
        limitations=prior['limitations']+['Standard stacking and residual correction controls, not a novel algorithm.','Adaptive development after observing existing errors and convex-oracle diagnostics.','Nonconvex outputs may extrapolate; only the physical nonnegative log-output constraint is imposed.','Cross-runtime parity check covers sampled actual feature rows and RNG outputs, not future fit equivalence.','All49 forecasts precede new scoring.']))
    print('FROZEN',sha(ROOT/'release.json'),flush=True)


def generate(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');r=read(ROOT/'release.json');verify(r['pins'])
    for k,v in r['versions'].items():need(importlib.metadata.version(k)==v,'Changed runtime '+k)
    historical=parent.ready();all_cases=read(PARENT/'preparation_completion_v1.json')['cases'];dest=ROOT/'predictions';dest.mkdir(exist_ok=False)
    items=[];pins={};fit_count=0
    for ds,origins in r['origins'].items():
        for origin in origins:
            cases=[c for c in all_cases if c['dataset']==ds and c['outer_origin']==origin];need(len(cases)==2,'Wrong cases');blocks=[parent.sample_case(c,64) for c in cases]
            p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks]);x=np.concatenate([b[5] for b in blocks]);names=blocks[0][6]
            need(all(b[6]==names for b in blocks),'Changed features');trained={'global4':parent.fit_global(p,y,w)}
            folder=ROOT/'models'/f'{ds}_{origin}';folder.mkdir(parents=True,exist_ok=False)
            for arm in models.ARMS:trained[arm]=models.fit(p,y,w,x,names,arm)
            for arm,m in trained.items():
                path=folder/(arm+'.json');write(path,m);restored=read(path)
                if arm=='global4':a=parent.predict(m,p[:1024])[0];b=parent.predict(restored,p[:1024])[0]
                else:a=models.predict(m,p[:1024],x[:1024],names);b=models.predict(restored,p[:1024],x[:1024],names)
                np.testing.assert_array_equal(a,b);trained[arm]=restored;fit_count+=1
            write(folder/'training_receipt.json',dict(cases=[b[7] for b in blocks],samples=len(y),models=list(trained),outer_targets_read=False))
            event('FITTED_FOUR_META_MODELS',dataset=ds,origin=origin)
            base,key,meta,location,eligible,p,state=parent.outer_inputs(ds,origin);rows=np.flatnonzero(eligible)
            outputs={'equal4':p.mean(1),'equal3_chronos':p[:,:3].mean(1)}
            old=pd.read_parquet(strong_root(ds)/'predictions'/f'{origin}_half_hurdle_equal4.parquet');np.testing.assert_array_equal(old[key],base[key]);outputs['half_hurdle_equal4']=old.prediction_log.to_numpy()
            for arm in trained:outputs[arm]=p[:,0].copy()
            for start in range(0,len(rows),65536):
                take=rows[start:start+65536];x,names=parent.features(state,location[take],meta.horizon_hour.to_numpy()[take],p[take])
                for arm,m in trained.items():outputs[arm][take]=parent.predict(m,p[take])[0] if arm=='global4' else models.predict(m,p[take],x,names)
            for arm,q in outputs.items():
                need(np.isfinite(q).all() and (q>=0).all(),'Invalid prediction')
                if arm not in CONTROLS:np.testing.assert_array_equal(q[~eligible],p[~eligible,0])
                path=dest/f'{ds}_{origin}_{arm}.parquet';pd.DataFrame({key:base[key],'prediction_log':q}).to_parquet(path,index=False)
                pins[str(path)]=sha(path);items.append(dict(dataset=ds,origin=origin,arm=arm,path=str(path),rows=len(q)))
            for path in folder.iterdir():pins[str(path)]=sha(path)
            event('PREDICTED_SEVEN_STACKING_ARMS',dataset=ds,origin=origin)
    need(fit_count==28 and len(items)==49,'Incomplete stacking study')
    write(ROOT/'prediction_completion.json',dict(status='COMPLETE49_STACKING_FORECASTS_28_FITS',release_sha256=digest,predictions=items,pins=pins,historical_expert_pins=historical,gate_model_fits=fit_count,outer_targets_read=False,final_test_read=False))


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:generate(sys.argv[2])
