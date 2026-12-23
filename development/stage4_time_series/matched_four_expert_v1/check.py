from experiment import *
import gate
out=ROOT/'checks'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
fixture=PARENT/'gate_pipeline_checks_v2/synthetic_fixture';oldroot,oldfoundation=parent.ROOT,parent.FOUNDATION_ROOT
parent.ROOT=fixture;parent.FOUNDATION_ROOT=fixture
cases=[]
for offset,inner,end in [(90,'2016-03-03','2016-05-04'),(62,'2016-03-31','2016-06-01')]:
    base=fixture/f'main_2016-06-01_prior{offset}d'
    cases.append(dict(dataset='main',outer_origin='2016-06-01',offset_days=offset,inner_origin=inner,inner_end_exclusive=end,panel=str(base/'panel'),private_calibration_targets=str(base/'calibration_targets.npz'),history_path=str(base/'history_forecasts.npz')))
blocks=[parent.sample_case(c,64) for c in cases]
p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks]);x=np.concatenate([b[5] for b in blocks]);names=blocks[0][6]
anchor=parent.fit_global(p,y,w);models={}
for arm in NEW:
    model=fit(p,y,w,x,names,arm,anchor);models[arm]=model;q,ww=parent.predict(model,p,x,names)
    path=out/(arm+'.json');write(path,model);qq,www=parent.predict(read(path),p,x,names)
    np.testing.assert_array_equal(q,qq);np.testing.assert_array_equal(ww,www);np.testing.assert_allclose(ww.sum(1),1,atol=1e-14)
    need(len(model['prior'])==4 and len(model['beta'][0])==3,'Wrong expert dimension')
    excluded=set(range(len(names)))-set(model['selected_indices']);changed=x.copy()
    for i in excluded:changed[:,i]+=1000
    np.testing.assert_array_equal(q,parent.predict(model,p,changed,names)[0])
    need(names.index('expert3') in model['selected_indices'],'Fourth expert prediction excluded')
    expected=set(gate.GROUPS['support']+gate.GROUPS['stability']+gate.GROUPS['zero']) if arm=='generic4' else set(gate.GROUPS[arm[3:-1]])
    need({names[i] for i in excluded}==expected,'Wrong feature removal')
    print('PASS',arm,flush=True)
parent.ROOT=oldroot;parent.FOUNDATION_ROOT=oldfoundation
replays=[]
for ds,origin in [('main','2016-06-01'),('external','2019-01-01')]:
    base,key,meta,loc,eligible,p,state=parent.outer_inputs(ds,origin)
    ix=np.flatnonzero(eligible)[::max(1,int(eligible.sum())//96)][:96]
    xx,nn=parent.features(state,loc[ix],meta.horizon_hour.to_numpy()[ix],p[ix])
    for arm,model in models.items():
        q,ww=parent.predict(model,p[ix],xx,nn);need(np.isfinite(q).all(),'Bad real-input prediction');np.testing.assert_allclose(ww.sum(1),1,atol=1e-14)
    np.testing.assert_allclose(p[~eligible],np.repeat(p[~eligible,0,None],4,axis=1),rtol=0,atol=1e-12)
    replays.append(dict(dataset=ds,origin=origin,rows=len(p),sampled_rows=len(ix),fallback_rows=int((~eligible).sum())))
for changed_names in [names[::-1],names[:-1]]:
    try:parent.predict(models['generic4'],p[ix],xx,changed_names)
    except ValueError:pass
    else:raise AssertionError('Changed feature order accepted')
write(ROOT/'checks.json',dict(status='PASS_FIVE_MATCHED_CONTROLS_SERIALIZATION_FEATURE_ISOLATION_AND_REAL_INPUTS',
 synthetic_model_fits=6,project_model_fits=0,outer_target_values_read=False,reserved_target_values_read=False,
 real_input_replays=replays,source_pins={str(q):sha(q) for q in [Path(__file__),ROOT/'experiment.py',PARENT/'gate.py',PARENT/'run_gate.py']}))
print('PASS_MATCHED_FOUR_EXPERT_INTEGRATION')
