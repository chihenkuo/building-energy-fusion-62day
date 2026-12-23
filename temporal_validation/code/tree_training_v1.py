"""LGB127 selector/refit over the common cleaned and globally sampled history.

No data readers or scorer. Caller prepares the full population once across all
meters, then supplies ID-indexed covariates and an unchanged forecast ledger.
"""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
from training_population_v1 import meter_views
from score_kernel_v2 import META,need
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'external_candidates/cu_bems'))
from external_estimator import source_parameters

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,value):
    with Path(p).open('x',encoding='utf8') as f:json.dump(value,f,indent=2,ensure_ascii=False)

def fit(population,history_features,future_features,*,dataset,meter,out,cap=9999,patience=60):
    import lightgbm as lgb
    need(lgb.__version__=='4.7.0','Changed LightGBM backend')
    need(dataset in ['bdg2017','cofactor2021'],'Unknown dataset')
    need(type(cap) is int and 1<=cap<=9999 and type(patience) is int and 1<=patience<=60,'Invalid training budget')
    positions=meter_views(population,meter)
    need(history_features.index.name=='original_row_id' and history_features.index.is_unique,'Explicit unique feature row IDs required')
    np.testing.assert_array_equal(history_features.index,population.original_row_id)
    need(future_features and isinstance(future_features,dict),'Forecast scenario matrices required')
    need(set(history_features.columns).isdisjoint({'original_row_id','row_id','target_log','target_native','meter_reading','timestamp'}),'Target/row identity predictor')
    schema={c:(str(history_features[c].dtype),history_features[c].cat.categories.tolist(),history_features[c].cat.ordered)
        for c in history_features if isinstance(history_features[c].dtype,pd.CategoricalDtype)}
    for label,frame in future_features.items():
        need(frame.index.name=='original_row_id' and frame.index.is_unique,'Unique forecast row IDs required')
        need(list(frame)==list(history_features),'Changed forecast feature columns')
        need(all(frame[c].dtype==history_features[c].dtype for c in frame),'Changed forecast feature dtypes')
        other={c:(str(frame[c].dtype),frame[c].cat.categories.tolist(),frame[c].cat.ordered)
            for c in frame if isinstance(frame[c].dtype,pd.CategoricalDtype)}
        need(other==schema,'Changed categorical vocabulary/order')
    frames=list(future_features.values())
    for frame in frames[1:]:np.testing.assert_array_equal(frame.index,frames[0].index)
    need(np.isfinite(population.target_log).all() and population.target_log.ge(0).all(),'Invalid historical log target')
    out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    y=population.target_log.to_numpy(dtype='float32')
    inner=positions['selection_fit'];early=positions['selection_validation'];allrows=positions['refit']
    seeds=[20261009] if dataset=='bdg2017' else [20261009,20261010,20261011]
    write(out/'fit_spec.json',dict(dataset=dataset,meter=meter,selector_fit_rows=len(inner),
        selector_validation_rows=len(early),refit_rows=len(allrows),cap=cap,patience=patience,seeds=seeds,
        feature_columns=list(history_features),categoricals=schema,cpu_threads=2,
        production_budget=cap==9999 and patience==60,scope='Forecast only; no held-out target input or score'))
    def metric(yt,yp):return 'rmsle_clipped',float(np.sqrt(np.mean((np.asarray(yt,dtype='float64')-np.maximum(yp,0))**2))),False
    def progress(env):
        if (env.iteration+1)%100==0:print('ROUND',env.iteration+1,flush=True)
    progress.order=20
    selector=lgb.LGBMRegressor(**source_parameters('lgb',127,seed=20261009,rounds=cap))
    selector.fit(history_features.iloc[inner],y[inner],eval_set=[(history_features.iloc[early],y[early])],
        eval_metric=metric,callbacks=[lgb.early_stopping(patience,first_metric_only=True,verbose=False),progress])
    rounds=int(selector.best_iteration_);need(1<=rounds<=cap,'Invalid selected iteration')
    (out/'selector.txt').write_text(selector.booster_.model_to_string(num_iteration=rounds),encoding='utf8')
    write(out/'selection_curve.json',selector.evals_result_)
    pred={label:[] for label in future_features}
    for seed in seeds:
        print('REFIT',seed,'ROUNDS',rounds,flush=True)
        reg=lgb.LGBMRegressor(**source_parameters('lgb',127,seed=seed,rounds=rounds))
        reg.fit(history_features.iloc[allrows],y[allrows],callbacks=[progress])
        model=out/f'model_seed{seed}.txt';model.write_text(reg.booster_.model_to_string(),encoding='utf8')
        restored=lgb.Booster(model_str=model.read_text(encoding='utf8'))
        for scenario,frame in future_features.items():
            p=np.maximum(restored.predict(frame,num_threads=2),0)
            np.testing.assert_allclose(p[:256],np.maximum(reg.predict(frame.iloc[:256],num_threads=2),0),rtol=0,atol=1e-12)
            need(np.isfinite(p).all(),'Nonfinite tree predictions');pred[scenario].append(p)
    result={label:np.mean(values,axis=0) for label,values in pred.items()}
    receipt=dict(status='COMPLETE_COMMON_POPULATION_TREE_FIT_PREDICTIONS_IN_MEMORY',selected_rounds=rounds,
        cap_hit=rounds==cap,seeds=seeds,real_model_fits=1+len(seeds),wall_seconds=time.perf_counter()-started,
        production_budget=cap==9999 and patience==60,serialization_parity_scope='First256forecast rows per seed and weather scenario at absolute tolerance1e-12',
        target_values_from_forecast_window_read=False,ensemble='Clip each seed nonnegative, then arithmetic mean',
        artifact_pins={str(p.resolve()):sha(p) for p in out.iterdir() if p.is_file()})
    write(out/'fit_receipt.json',receipt)
    return result,receipt
