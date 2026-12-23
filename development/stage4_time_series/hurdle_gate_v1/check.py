from pipeline import *
dest=HERE/'checks';dest.mkdir(exist_ok=False);fixture=PARENT/'gate_pipeline_checks_v2/synthetic_fixture';synthetic=dest/'hurdle';synthetic.mkdir();old_root,old_foundation,old_hurdle=parent.ROOT,parent.FOUNDATION_ROOT,HURDLE
import pipeline
parent.ROOT=fixture;parent.FOUNDATION_ROOT=fixture;pipeline.HURDLE=synthetic
rng=np.random.default_rng(20261010);cases=[]
for offset,inner,end in [(90,'2016-03-03','2016-05-04'),(62,'2016-03-31','2016-06-01')]:
    prefix=f'main_2016-06-01_prior{offset}d';root=fixture/prefix
    cases.append({'dataset':'main','outer_origin':'2016-06-01','offset_days':offset,'inner_origin':inner,'inner_end_exclusive':end,'panel':str(root/'panel'),'private_calibration_targets':str(root/'calibration_targets.npz'),'history_path':str(root/'history_forecasts.npz')})
    for meter in range(4):
        out=synthetic/'runs'/f'{prefix}_meter{meter}';out.mkdir(parents=True);ids=np.arange(meter*1488,(meter+1)*1488);prob=rng.uniform(.1,1,1488);mu=rng.uniform(.1,5,1488);point=np.maximum(prob*mu,0).astype('float32').astype('float64')
        pd.DataFrame({'original_row_id':ids,'prediction_log':point}).to_parquet(out/'predictions.parquet',index=False);pd.DataFrame({'original_row_id':ids,'occurrence_20261009':prob,'positive_log_20261009':mu}).to_parquet(out/'components.parquet',index=False)
blocks=[pipeline.sample_case(c,64) for c in cases];p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks]);x=np.concatenate([b[3] for b in blocks]);names=blocks[0][4];h=np.concatenate([b[5] for b in blocks]);models={}
for arm in MODELS:
    model=fit_model(p,y,w,x,names,h,arm,models.get('global5'));models[arm]=model;path=dest/(arm+'.json');write(path,model);restored=read(path);q,ww=predict_model(model,p,x,names,h,arm);qq,rr=predict_model(restored,p,x,names,h,arm);np.testing.assert_array_equal(q,qq);np.testing.assert_array_equal(ww,rr);np.testing.assert_allclose(ww.sum(1),1,atol=1e-14)
    if arm in ['generic5','head_generic5']:
        mutated=x.copy();excluded=[i for i,n in enumerate(names) if n in ['coverage','phase_coverage','phase_noise','week_drift','zero_fraction']];mutated[:,excluded]+=100
        q2,_=predict_model(model,p,mutated,names,h,arm);np.testing.assert_array_equal(q,q2)
    if arm.startswith('no_'):
        group=arm[3:-1];mutated=x.copy();ix=[i for i,n in enumerate(names) if n in gate.GROUPS[group]];mutated[:,ix]+=100;q2,_=predict_model(model,p,mutated,names,h,arm);np.testing.assert_array_equal(q,q2)
    print('PASS_MODEL',arm,flush=True)
np.testing.assert_allclose(models['global5']['weights'],[.2,.3,.5,0,0],atol=1e-5)
# A corrupted hurdle prediction must be rejected before fitting.
path=synthetic/'runs/main_2016-06-01_prior90d_meter0/predictions.parquet';frame=pd.read_parquet(path);changed=frame.copy();changed.loc[0,'prediction_log']+=1;changed.to_parquet(path,index=False)
try:pipeline.sample_case(cases[0],64)
except AssertionError:pass
else:raise AssertionError('Corrupted hurdle accepted')
frame.to_parquet(path,index=False)
parent.ROOT=old_root;parent.FOUNDATION_ROOT=old_foundation;pipeline.HURDLE=old_hurdle
replays=[]
for dataset,origin in [('main','2016-06-01'),('external','2019-01-01')]:
    base,key,meta,location,eligible,p,state,head,pins=outer_inputs(dataset,origin);four=p[:,:4].mean(1);strong=pd.read_parquet(strong_root(dataset)/'predictions'/f'{origin}_half_hurdle_equal4.parquet');np.testing.assert_array_equal(strong[key],base[key]);np.testing.assert_allclose(.5*(four+p[:,4]),strong.prediction_log,rtol=1e-14,atol=1e-14)
    take=np.flatnonzero(eligible)[::max(1,int(eligible.sum())//128)][:128];raw,names=gate.features(state,location[take],meta.horizon_hour.to_numpy()[take],p[take])
    for arm,model in models.items():
        q,ww=predict_model(model,p[take],raw,names,head[take],arm);need(np.isfinite(q).all(),'Bad real assembly');np.testing.assert_allclose(ww.sum(1),1,atol=1e-14)
    np.testing.assert_allclose(p[~eligible].mean(1),(.8*p[~eligible,0]+.2*p[~eligible,4]),rtol=1e-14,atol=1e-14)
    replays.append({'dataset':dataset,'origin':origin,'rows':len(p),'sampled_eligible_rows':len(take),'fallback_rows':int((~eligible).sum())})
write(HERE/'checks.json',{'status':'PASS_NINE_FIVE_EXPERT_FITS_FEATURE_ABLATIONS_SAMPLE_ASSEMBLY_AND_TWO_REAL_OUTER_REPLAYS','synthetic_model_fits':9,'project_model_fits':0,'outer_target_values_read':False,'head_tamper_rejected':True,'real_replays':replays,'source_pins':{str(p):sha(p) for p in [Path(__file__),HERE/'pipeline.py',PARENT/'gate.py',PARENT/'run_gate.py',TS/'hurdle_history_v1/run_candidate.py']}})
print('PASS_FIVE_EXPERT_INTEGRATION',flush=True)
