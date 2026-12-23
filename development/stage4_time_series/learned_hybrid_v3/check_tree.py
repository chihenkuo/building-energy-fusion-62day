import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from tree_worker import *
import lightgbm as lgb

dest=ROOT/'tree_checks_v2';dest.mkdir(exist_ok=False)
parent=RESEARCH/'stage3/forward_validation_runner/runs/run_v1/first_seed/2016-06-01/prepared'
filters=[('building_id','=',200),('meter','=',0)]
meta=pd.read_parquet(parent/'full_refit_metadata.parquet',filters=filters)
original=pd.read_parquet(parent/'full_refit_features.parquet',filters=filters)
need(len(meta)==len(original)>100,'Reference replay population missing')
take=np.linspace(0,len(meta)-1,128).astype(int)
new=make_features('main',meta.iloc[take].reset_index(drop=True),pd.Timestamp('2016-06-01'))
old=original.iloc[take].reset_index(drop=True);need(list(new)==list(old),'Main feature order differs')
contract=read(parent/'manifest.json')['feature_contract']
diff={}
for c in old:
    if c in contract['categoricals']:
        # Original storage writes integer category codes; contract restores labels.
        expected=old[c].cat.codes if isinstance(old[c].dtype,pd.CategoricalDtype) else old[c].to_numpy()
        np.testing.assert_array_equal(new[c].cat.codes,expected)
        np.testing.assert_array_equal(new[c].cat.categories,contract['categoricals'][c]['values'])
    else:
        np.testing.assert_allclose(new[c].to_numpy(),old[c].to_numpy(),rtol=1e-6,atol=1e-5,equal_nan=True)
        d=np.abs(new[c].to_numpy(dtype=float)-old[c].to_numpy(dtype=float));diff[c]=float(np.nanmax(d)) if np.isfinite(d).any() else 0.
done=read(ROOT/'preparation_completion_v1.json')
maincase=next(c for c in done['cases'] if c['dataset']=='main')
mainmeta,mainy,es=prior_data(Path(maincase['panel']),0)
need(mainmeta.timestamp.max()<pd.Timestamp(maincase['inner_origin']),'Main target boundary')
# Exercise the production boolean-mask intersection on actual historical rows
# with the same pandas3 runtime used by the queue, before any project fitting.
cut=pd.Timestamp(maincase['inner_origin'])-pd.Timedelta(days=28)
original_mask=mainmeta.timestamp.ge(cut).to_numpy()
membership=mainmeta.original_row_id.isin(es).to_numpy()
expected=original_mask.copy();expected &= membership
readonly_mask=original_mask.copy();readonly_mask.setflags(write=False)
try:readonly_mask &= membership
except ValueError:pass
else:raise AssertionError('Read-only regression fixture did not reproduce failure')
repaired=readonly_mask & membership
np.testing.assert_array_equal(repaired,expected)
np.testing.assert_array_equal(mainmeta.loc[repaired,'original_row_id'],mainmeta.loc[expected,'original_row_id'])
need(repaired.any() and repaired.flags.writeable,'Invalid repaired selection mask')
case=next(c for c in done['cases'] if c['dataset']=='external');p=Path(case['panel'])
prior,target,_=prior_data(p,0);future=pd.read_parquet(p/'future_mapping.parquet')
ef=make_features('external',future.loc[future.meter.eq(0),META].iloc[:128].reset_index(drop=True),pd.Timestamp(case['inner_end_exclusive']))
need(len(ef.columns)==57 and ef.shape[0]==128,'Wrong external feature count')
need(prior.timestamp.max()<pd.Timestamp(case['inner_origin']),'External target boundary')
# Real backend smoke uses synthetic data, not project energy labels.
rng=np.random.default_rng(20261009);x=pd.DataFrame({'x':rng.normal(size=1024),'category':pd.Categorical(np.arange(1024)%3)})
y=np.maximum(2*x.x.to_numpy()+3,0).astype('float32');out=dest/'backend';out.mkdir()
rounds,params,_=fit_predict(x.iloc[:768],y[:768],x.iloc[768:],y[768:],x.iloc[768:],out,cap=3,patience=2)
params['n_estimators']=rounds;model=lgb.LGBMRegressor(**params).fit(x,y)
saved=model.booster_.model_to_string();restored=lgb.Booster(model_str=saved)
np.testing.assert_allclose(restored.predict(x,num_threads=1),model.predict(x,num_threads=1),rtol=0,atol=1e-12)
ensemble,seeds=refit_predict('external',x,y,x,rounds,out)
assert seeds==[20261009,20261010,20261011]
replay=np.mean([np.maximum(lgb.Booster(model_str=(out/f'model_seed{s}.txt').read_text(encoding='utf-8')).predict(x,num_threads=1),0) for s in seeds],axis=0)
np.testing.assert_allclose(ensemble,replay,rtol=0,atol=1e-12)
write(dest/'checks.json',{'status':'PASS_MAIN_FEATURE_REPLAY_EXTERNAL_MAPPING_PRIOR_BOUNDARIES_AND_BACKEND_RELOAD',
  'main_replayed_rows':128,'main_numeric_max_abs_difference':diff,'external_features':len(ef.columns),
  'main_prior_rows':len(mainy),'external_prior_rows':len(target),'synthetic_backend_fits':5,'external_three_seed_clip_then_mean_replay':True,'project_model_fits':0,
  'pandas_version':pd.__version__,'readonly_mask_failure_reproduced':True,'out_of_place_repair_has_identical_selected_rows':True,'repaired_early_rows':int(repaired.sum()),
  'calibration_outcome_files_read':False,'outer_targets_read':False,
  'source_pins':{str(p):sha(p) for p in [Path(__file__),ROOT/'tree_worker.py',parent/'full_refit_metadata.parquet',parent/'full_refit_features.parquet']}})
print('PASS_TREE_ADAPTER_CHECKS',flush=True)
