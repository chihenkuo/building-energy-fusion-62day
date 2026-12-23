"""Synthetic calibration integration and real forecast identity checks; no project labels."""
from pipeline import *
import score as scoring
import controller

dest=HERE/'pipeline_checks_v2';dest.mkdir(exist_ok=False)
fixture=PARENT/'gate_pipeline_checks_v2/synthetic_fixture'
old_root,old_foundation=parent.ROOT,parent.FOUNDATION_ROOT
parent.ROOT=fixture;parent.FOUNDATION_ROOT=fixture
cases=[]
for offset,inner,end in [(90,'2016-03-03','2016-05-04'),(62,'2016-03-31','2016-06-01')]:
    root=fixture/f'main_2016-06-01_prior{offset}d'
    cases.append({'dataset':'main','outer_origin':'2016-06-01','offset_days':offset,'inner_origin':inner,'inner_end_exclusive':end,'panel':str(root/'panel'),'private_calibration_targets':str(root/'calibration_targets.npz'),'history_path':str(root/'history_forecasts.npz')})
blocks=[parent.sample_case(c,64) for c in cases]
p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks]);x3=np.concatenate([b[3] for b in blocks]);n3=blocks[0][4];x4=np.concatenate([b[5] for b in blocks]);n4=blocks[0][6]
prior=read(fixture/'fitted_models/training_receipt.json')
need(prior['samples']==len(y) and prior['cases']==[b[7] for b in blocks],'Calibration receipt mismatch')
models={}
for arm in NEW:
    four='4_' in arm;k=4 if four else 3
    models[arm]=fit(p[:,:k],y,w,x4 if four else x3,n4 if four else n3,arm,read(fixture/'fitted_models'/f'global{k}.json')['weights'],dest/arm,spec={**SPEC,'epochs':2})
parent.ROOT=old_root;parent.FOUNDATION_ROOT=old_foundation
replays=[]
for dataset,origin in [('main','2016-06-01'),('external','2019-01-01')]:
    base,key,meta,location,eligible,experts,state=parent.outer_inputs(dataset,origin)
    strong=pd.read_parquet(strong_root(dataset)/'predictions'/f'{origin}_half_hurdle_equal4.parquet')
    expected_columns=parent.META+['prediction_log'] if dataset=='main' else [key,'prediction_log']
    need(list(strong)==expected_columns,'Strong-control schema differs');np.testing.assert_array_equal(strong[key],base[key])
    take=np.flatnonzero(eligible)[::max(1,int(eligible.sum())//256)][:256]
    x3o,n3o=parent.features(state,location[take],meta.horizon_hour.to_numpy()[take],experts[take,:3]);x4o,n4o=parent.features(state,location[take],meta.horizon_hour.to_numpy()[take],experts[take])
    for arm,(model,metadata) in models.items():
        four='4_' in arm;k=4 if four else 3
        q,ww=predict(model,metadata,experts[take,:k],x4o if four else x3o,n4o if four else n3o)
        need(len(q)==len(take),'Wrong output shape');np.testing.assert_allclose(ww.sum(1),1,atol=1e-14)
        frame=pd.DataFrame({key:base[key].iloc[take].to_numpy(),'prediction_log':q});path=dest/f'{dataset}_{arm}.parquet';frame.to_parquet(path,index=False);pd.testing.assert_frame_equal(frame,pd.read_parquet(path))
    metrics=pd.read_csv(strong_root(dataset)/'scoring/per_origin.csv');row=metrics[(metrics.origin==origin)&(metrics.arm=='half_hurdle_equal4')];need(len(row)==1,'Strong score missing')
    for col in (['rmsle','macro_building_meter_rmsle'] if dataset=='main' else ['rmsle_kw','macro_stream_rmsle_kw']):need(np.isfinite(row.iloc[0][col]),'Strong metric missing')
    replays.append({'dataset':dataset,'origin':origin,'total_rows':len(base),'eligible_rows_checked':len(take)})
write(HERE/'pipeline_checks.json',{'status':'PASS_SYNTHETIC_CALIBRATION_FOUR_FITS_AND_TWO_DATASET_FORECAST_ASSEMBLY','source_pins':{str(HERE/name):sha(HERE/name) for name in ['neural_gate.py','pipeline.py','score.py','controller.py','check_pipeline.py']},'synthetic_fits':4,'project_fits':0,'outer_target_values_read':False,'replays':replays})
print('PASS_NEURAL_PIPELINE',replays,flush=True)
