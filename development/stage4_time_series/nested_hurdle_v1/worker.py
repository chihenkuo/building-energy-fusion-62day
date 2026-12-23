"""Historical hurdle expert on the same pre-origin population as nested LGB127."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='2'
import sys,argparse,time,importlib.util,importlib.metadata
from pathlib import Path
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent/'learned_hybrid_v3';R=HERE.parent.parent
sys.path.insert(0,str(PARENT))
import tree_worker as tree
np,pd,read,write,sha,verify,need,META=tree.np,tree.pd,tree.read,tree.write,tree.sha,tree.verify,tree.need,tree.META
SOURCES={'main':R/'stage3/matched_hurdle/estimator.py','external':R/'external_candidates/cu_bems/hurdle_replication_v1/external_head_v2.py'}
def head_module(dataset):
    spec=importlib.util.spec_from_file_location('frozen_nested_hurdle_'+dataset,SOURCES[dataset]);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def roles(meta,es_ids,origin,dataset):
    cut=pd.Timestamp(origin)-pd.Timedelta(days=28);inner=meta.timestamp.lt(cut).to_numpy();early=meta.timestamp.ge(cut).to_numpy()
    if dataset=='main':early=early & meta.original_row_id.isin(es_ids).to_numpy()
    need(inner.any() and early.any() and not (inner&early).any(),'Invalid temporal selection')
    need(meta.timestamp.max()<pd.Timestamp(origin),'Prior data boundary');return inner,early,cut
def fit_pair(dataset,x,y,inner,early,px,out,module=None):
    module=head_module(dataset) if module is None else module;seeds=[20261009] if dataset=='main' else [20261009,20261010,20261011];choices={};fits=[];seed_predictions=[];components={}
    for head in ['occurrence','positive_log']:
        dest=out/'fits'/f'{head}_selector';print('SELECTOR',head,flush=True)
        result=module.fit_head(head=head,phase='selector',train_features=x.loc[inner],train_log_target=y[inner],predict_features=x.loc[early],inner_es_log_target=y[early],destination=dest)
        choices[head]=result['rounds'];fits.append({'head':head,'phase':'selector','seed':20261009,'path':str(dest),'receipt_sha256':sha(dest/'receipt.json')})
    for seed in seeds:
        heads={}
        for head in ['occurrence','positive_log']:
            dest=out/'fits'/f'{head}_refit{seed}';print('REFIT',head,seed,'ROUNDS',choices[head],flush=True)
            result=module.fit_head(head=head,phase='refit',train_features=x,train_log_target=y,predict_features=px,fixed_rounds=choices[head],seed=seed,destination=dest)
            heads[head]=result['prediction'];components[f'{head}_{seed}']=result['prediction'];fits.append({'head':head,'phase':'refit','seed':seed,'path':str(dest),'receipt_sha256':sha(dest/'receipt.json')})
        seed_predictions.append(module.combine(heads['occurrence'],heads['positive_log']).astype('float64'))
    q=np.mean(seed_predictions,axis=0);need(np.isfinite(q).all() and (q>=0).all(),'Invalid hurdle forecasts')
    return q,components,choices,fits,seeds
def run(case,meter,out,release,digest):
    need(sha(release)==digest,'Changed release');r=read(release);verify(r['pins'])
    for name,version in r['worker_versions'].items():need(importlib.metadata.version(name)==version,'Changed worker package '+name)
    expected=[j for j in r['jobs'] if (j['dataset'],j['outer_origin'],j['offset_days'],j['meter'])==(case['dataset'],case['outer_origin'],case['offset_days'],meter)];need(len(expected)==1,'Unregistered job')
    started=time.perf_counter();out.mkdir(parents=True,exist_ok=False);panel=Path(case['panel']);manifest=read(panel/'manifest.json');verify(manifest['artifact_pins'])
    origin=pd.Timestamp(manifest['origin']);need(origin==pd.Timestamp(case['inner_origin']) and pd.Timestamp(case['inner_end_exclusive'])<=pd.Timestamp(case['outer_origin']),'Case chronology mismatch')
    meta,y,es_ids=tree.prior_data(panel,meter);inner,early,cut=roles(meta,es_ids,origin,case['dataset'])
    future=pd.read_parquet(panel/'future_mapping.parquet');future=future.loc[future.meter.eq(meter)].reset_index(drop=True)
    need(future.timestamp.min()>=origin and future.timestamp.max()<pd.Timestamp(case['inner_end_exclusive']),'Prediction boundary')
    x=tree.make_features(case['dataset'],meta,origin);px=tree.make_features(case['dataset'],future[META],origin+pd.Timedelta(hours=1488));need(list(x)==list(px),'Feature roster mismatch')
    write(out/'fit_population.json',{'inner_origin':str(origin),'outer_origin':case['outer_origin'],'selector_train_end_exclusive':str(cut),'refit_train_end_exclusive':str(origin),'rows':len(y),'selector_rows':int(inner.sum()),'early_rows':int(early.sum()),'feature_columns':list(x),'inner_ids_sha256':__import__('hashlib').sha256(meta.original_row_id.to_numpy()[inner].tobytes()).hexdigest(),'early_ids_sha256':__import__('hashlib').sha256(meta.original_row_id.to_numpy()[early].tobytes()).hexdigest(),'calibration_targets_read':False,'outer_targets_read':False})
    q,components,choices,fits,seeds=fit_pair(case['dataset'],x,y,inner,early,px,out)
    f=future.copy();f['prediction_log']=q;f.to_parquet(out/'predictions.parquet',index=False)
    c=pd.DataFrame({'original_row_id':future.original_row_id,**components});c.to_parquet(out/'components.parquet',index=False)
    write(out/'result.json',{'status':'COMPLETE_NESTED_HURDLE_FORECAST','case':case,'meter':meter,'fits':fits,'real_model_fits':len(fits),'refit_seeds':seeds,'selected_rounds':choices,'prediction_sha256':sha(out/'predictions.parquet'),'component_sha256':sha(out/'components.parquet'),'ensemble':'Compute float32 clipped p*mu for each seed, then average in float64; same as matched outer hurdle.','serialization_verified':True,'wall_seconds':time.perf_counter()-started,'release_sha256':digest,'calibration_targets_read':False,'outer_targets_read':False})
    print('COMPLETE_NESTED_HURDLE_FORECAST',case['dataset'],case['inner_origin'],meter,flush=True)
if __name__=='__main__':
    tree.pa.set_cpu_count(1);tree.pa.set_io_thread_count(1)
    a=argparse.ArgumentParser();a.add_argument('--case',type=Path,required=True);a.add_argument('--meter',type=int,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True);p=a.parse_args();run(read(p.case),p.meter,p.output,p.release,p.sha256)
