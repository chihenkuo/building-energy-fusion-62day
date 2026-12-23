"""Synthetic file-level assembly checks plus real outer forecast identity replay."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import run_gate as runner
from panel import *

dest=ROOT/'gate_pipeline_checks_v2';dest.mkdir(exist_ok=False);fixture=dest/'synthetic_fixture';fixture.mkdir()
runner.ROOT=fixture;runner.FOUNDATION_ROOT=fixture;rng=np.random.default_rng(320261009);cases=[];source_arrays=[]
for offset,inner,end in [(90,'2016-03-03','2016-05-04'),(62,'2016-03-31','2016-06-01')]:
    prefix=f'main_2016-06-01_prior{offset}d';panel=fixture/prefix/'panel';panel.mkdir(parents=True)
    cat=pd.DataFrame({'series_index':range(4),'sequence_eligible':[True]*4,'meter':range(4)})
    cat.to_parquet(panel/'catalog.parquet',index=False)
    y=rng.uniform(0,4,(4,672));mask=np.ones_like(y,dtype=bool);mask[1,::3]=False
    np.save(panel/'past_log.npy',y);np.save(panel/'past_mask.npy',mask)
    write(panel/'manifest.json',{'origin':inner})
    lgb=rng.uniform(.1,4,(4,1488));history=rng.uniform(.1,4,(4,1488));chronos=rng.uniform(.1,4,(4,1488));timesfm=rng.uniform(.1,4,(4,1488))
    observed=np.ones((4,1488),dtype=bool);observed[1,::2]=False;observed[2,::4]=False
    target=.2*lgb+.3*history+.5*chronos
    private=panel.parent/'calibration_targets.npz';hist=panel.parent/'history_forecasts.npz'
    np.savez(private,target_log=target,observed_mask=observed);np.savez(hist,series_index=np.arange(4),weekly_mean28d=history)
    for meter in range(4):
        q=fixture/'tree_runs'/f'{prefix}_meter{meter}';q.mkdir(parents=True)
        frame=pd.DataFrame({'original_row_id':np.arange(meter*1488,(meter+1)*1488),'prediction_log':lgb[meter]});frame.to_parquet(q/'predictions.parquet',index=False)
        for name,array in [('Chronos2',chronos),('TimesFM3',timesfm)]:
            q=fixture/'foundation_runs'/f'{prefix}_{name}_meter{meter}';q.mkdir(parents=True)
            pd.DataFrame({'original_row_id':frame.original_row_id,'sequence_eligible':True,'prediction_log':array[meter]}).to_parquet(q/'predictions_with_fallback_required.parquet',index=False)
    case={'dataset':'main','outer_origin':'2016-06-01','offset_days':offset,'inner_origin':inner,'inner_end_exclusive':end,'panel':str(panel),
      'private_calibration_targets':str(private),'history_path':str(hist)};cases.append(case)
    pp,c=runner.inner_experts(case);np.testing.assert_array_equal(pp,np.column_stack([a.ravel() for a in [lgb,history,chronos,timesfm]]))
    b=runner.sample_case(case,64);assert len(b[1])==256;np.testing.assert_allclose(b[2].sum(),1)
    # Inverse sampling weights reproduce each stream's observed-row contribution.
    np.testing.assert_allclose(b[2].reshape(4,64).sum(1),observed.sum(1)/observed.sum())
    np.savez(private,target_log=target+100,observed_mask=observed)
    perturbed=runner.sample_case(case,64)
    for index in [0,2,3,5]:np.testing.assert_array_equal(b[index],perturbed[index])
    np.testing.assert_allclose(perturbed[1]-b[1],100);np.savez(private,target_log=target,observed_mask=observed)
    # A removed expert cannot affect three-branch gating features.
    for meter in range(4):
        path=fixture/'foundation_runs'/f'{prefix}_TimesFM3_meter{meter}'/'predictions_with_fallback_required.parquet';f=pd.read_parquet(path);f.prediction_log+=50;f.to_parquet(path,index=False)
    extra=runner.sample_case(case,64);np.testing.assert_array_equal(b[3],extra[3]);assert not np.array_equal(b[5],extra[5])
    for meter in range(4):
        path=fixture/'foundation_runs'/f'{prefix}_TimesFM3_meter{meter}'/'predictions_with_fallback_required.parquet';f=pd.read_parquet(path);f.prediction_log=timesfm[meter];f.to_parquet(path,index=False)
models=runner.train_models(cases,fixture/'fitted_models',64);assert len(models)==9
for name in ['global3','global4']:
    np.testing.assert_allclose(models[name]['weights'][:3],[.2,.3,.5],atol=1e-5)
# Reject duplicate completion inventories before any result or outcome is opened.
jobs=[{'dataset':'main','outer_origin':'2016-06-01','offset_days':90,'family':'Chronos2','meter':i,'status':'COMPLETE'} for i in range(96)]
write(fixture/'foundation_release_v1.json',{'jobs':jobs});write(fixture/'tree_release_v1.json',{'jobs':[]})
write(fixture/'foundation_completion_v1.json',{'status':'COMPLETE96_NESTED_FOUNDATION_FORECASTS','release_sha256':sha(fixture/'foundation_release_v1.json'),'results':[jobs[0]]*96})
write(fixture/'tree_completion_v1.json',{'status':'COMPLETE48_NESTED_LGB127_FORECASTS','release_sha256':sha(fixture/'tree_release_v1.json'),'results':[{}]*48})
try:runner.ready()
except ValueError as error:assert 'duplicated historical experts' in str(error)
else:raise AssertionError('Duplicate experts accepted')
runner.ROOT=ROOT
runner.FOUNDATION_ROOT=ROOT.parent/'learned_hybrid_v1'
# Target-free replay of genuine existing outer forecasts, one origin per dataset.
replays=[]
for dataset,origin in [('main','2016-06-01'),('external','2019-01-01')]:
    base,key,meta,location,eligible,p,state=runner.outer_inputs(dataset,origin)
    expected=pd.read_parquet(HERE/'reliability_hybrid_v1/predictions'/f'{dataset}_{origin}_equal3_chronos.parquet')
    np.testing.assert_array_equal(expected[key],base[key]);np.testing.assert_allclose(p[:,:3].mean(1),expected.prediction_log,rtol=1e-14,atol=1e-14)
    need((location[eligible]>=0).all() and (location[~eligible]==-1).all(),'Outer context mapping incorrect')
    replays.append({'dataset':dataset,'origin':origin,'rows':len(p),'eligible_rows':int(eligible.sum())})
write(dest/'checks.json',{'status':'PASS_INNER_ASSEMBLY_IMPORTANCE_WEIGHTS_LABEL_ISOLATION_REMOVED_EXPERT_AND_OUTER_REPLAY',
  'synthetic_inner_cases':2,'synthetic_gate_fits':9,'project_gate_fits':0,'outer_forecast_replays':replays,
  'duplicate_expert_inventory_rejected_before_outcome_access':True,
  'outer_target_values_read':False,'source_pins':{str(p):sha(p) for p in [Path(__file__),ROOT/'run_gate.py',ROOT/'gate.py']}})
print('PASS_GATE_PIPELINE',replays,flush=True)
