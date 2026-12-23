"""Ordinary hurdle over the exact common tree history, with forecast-only output."""
from pathlib import Path
import importlib.util,time
import numpy as np
import pandas as pd
from training_population_v1 import meter_views
from tree_training_v1 import sha,write,need
H=Path(__file__).resolve().parent;R=H.parent
SOURCES={'bdg2017':R/'stage3/matched_hurdle/estimator.py',
         'cofactor2021':H/'cofactor_hurdle_head_v1.py'}

def load_head(dataset):
    spec=importlib.util.spec_from_file_location('confirmatory_hurdle_'+dataset,SOURCES[dataset])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def fit(population,history_features,future_features,*,dataset,meter,out,cap=9999,patience=60):
    need(dataset in SOURCES,'Unknown dataset')
    need(type(cap) is int and 1<=cap<=9999 and type(patience) is int and 1<=patience<=60,'Invalid budget')
    positions=meter_views(population,meter)
    x=history_features
    need(x.index.name=='original_row_id' and x.index.is_unique,'Unique historical feature IDs required')
    np.testing.assert_array_equal(x.index,population.original_row_id)
    need(set(x.columns).isdisjoint({'original_row_id','row_id','target_log','target_native','meter_reading','timestamp'}),'Target/identity predictor')
    need(isinstance(future_features,dict) and len(future_features)>0,'Forecast scenarios required')
    schema={c:(x[c].cat.categories.tolist(),x[c].cat.ordered) for c in x if isinstance(x[c].dtype,pd.CategoricalDtype)}
    first=None
    for scenario,frame in future_features.items():
        need(frame.index.name=='original_row_id' and frame.index.is_unique,'Unique forecast feature IDs required')
        need(list(frame)==list(x) and frame.dtypes.equals(x.dtypes),'Changed forecast feature schema')
        other={c:(frame[c].cat.categories.tolist(),frame[c].cat.ordered) for c in frame if isinstance(frame[c].dtype,pd.CategoricalDtype)}
        need(other==schema,'Changed categorical vocabulary/order')
        if first is not None:np.testing.assert_array_equal(frame.index,first)
        first=frame.index
    # One refit per seed/head predicts the concatenated fixed weather scenarios.
    px=pd.concat(list(future_features.values()),ignore_index=True)
    y=population.target_log.to_numpy(dtype='float32');need(np.isfinite(y).all() and (y>=0).all(),'Invalid history target')
    inner=positions['selection_fit'];early=positions['selection_validation'];allrows=positions['refit']
    module=load_head(dataset);module.CAP=cap;module.PATIENCE=patience
    seeds=[20261009] if dataset=='bdg2017' else [20261009,20261010,20261011]
    out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    write(out/'fit_spec.json',dict(dataset=dataset,meter=meter,feature_columns=list(x),categoricals=schema,
        selector_fit_rows=len(inner),selector_validation_rows=len(early),refit_rows=len(allrows),
        cap=cap,patience=patience,seeds=seeds,production_budget=cap==9999 and patience==60,
        source=str(SOURCES[dataset].resolve()),source_sha256=sha(SOURCES[dataset]),
        scenario_rows={s:len(f) for s,f in future_features.items()},future_targets_received=False))
    rounds={};receipts=[]
    for head in ['occurrence','positive_log']:
        print('SELECTOR',head,len(inner),len(early),flush=True)
        selected=module.fit_head(head=head,phase='selector',train_features=x.iloc[inner],train_log_target=y[inner],
            predict_features=x.iloc[early],inner_es_log_target=y[early],destination=out/f'{head}_selector')
        rounds[head]=selected['rounds'];receipts.append(selected['receipt'])
    components={};predictions=[]
    for seed in seeds:
        heads={}
        for head in ['occurrence','positive_log']:
            print('REFIT',head,seed,'ROUNDS',rounds[head],flush=True)
            result=module.fit_head(head=head,phase='refit',train_features=x.iloc[allrows],train_log_target=y[allrows],
                predict_features=px,fixed_rounds=rounds[head],seed=seed,destination=out/f'{head}_refit{seed}')
            heads[head]=result['prediction'];components[f'{head}_{seed}']=result['prediction'];receipts.append(result['receipt'])
        predictions.append(module.combine(heads['occurrence'],heads['positive_log']).astype('float64'))
    blended=np.mean(predictions,axis=0);answer={};parts={};offset=0
    for scenario,frame in future_features.items():
        end=offset+len(frame);answer[scenario]=blended[offset:end]
        parts[scenario]={name:p[offset:end] for name,p in components.items()};offset=end
    receipt=dict(status='COMPLETE_COMMON_POPULATION_HURDLE_PREDICTIONS_IN_MEMORY',
        selected_rounds=rounds,cap_hit={h:n==cap for h,n in rounds.items()},seeds=seeds,real_model_fits=len(receipts),
        wall_seconds=time.perf_counter()-started,production_budget=cap==9999 and patience==60,
        ensemble='Each seed float32 clipped p*mu; arithmetic mean of seeds in float64',
        future_target_values_read=False,head_receipts=receipts,
        artifact_pins={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file()})
    write(out/'fit_receipt.json',receipt)
    return answer,parts,receipt
