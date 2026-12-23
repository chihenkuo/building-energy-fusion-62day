from worker import *
import lightgbm as lgb,json
dest=HERE/'checks';dest.mkdir(exist_ok=False);backend=[];rng=np.random.default_rng(20261010)
for dataset,dim in [('main',67),('external',57)]:
    x=pd.DataFrame(rng.normal(size=(768,dim)),columns=[f'x{i}' for i in range(dim)]);y=np.where(x.x0>0,np.maximum(2+x.x1,0.1),0).astype('float32');inner=np.arange(len(x))<512;early=~inner;module=head_module(dataset)
    # Test-only short budget; production source constants remain unchanged.
    module.CAP=4;module.PATIENCE=2;out=dest/dataset;out.mkdir()
    q,components,choices,fits,seeds=fit_pair(dataset,x,y,inner,early,x.iloc[:128],out,module)
    replay=[]
    for seed in seeds:
        predictions={}
        for head in ['occurrence','positive_log']:
            path=out/'fits'/f'{head}_refit{seed}'/'model.txt';model=lgb.Booster(model_str=path.read_text(encoding='utf8'));predictions[head]=model.predict(x.iloc[:128],num_threads=2)
            np.testing.assert_array_equal(predictions[head],components[f'{head}_{seed}'])
        replay.append(module.combine(predictions['occurrence'],predictions['positive_log']).astype('float64'))
    np.testing.assert_array_equal(q,np.mean(replay,axis=0));need(len(fits)==(4 if dataset=='main' else 8),'Wrong fit count')
    backend.append({'dataset':dataset,'fits':len(fits),'feature_count':dim,'exact_reloaded_head_and_ensemble_replay':True})
# Confirm every planned temporal role has required classes using historical labels only.
populations=[];prepared=read(PARENT/'preparation_completion_v1.json')
for case in prepared['cases']:
    for meter in range(4 if case['dataset']=='main' else 3):
        meta,y,es=tree.prior_data(Path(case['panel']),meter);inner,early,cut=roles(meta,es,case['inner_origin'],case['dataset'])
        counts={name:{'positive':int((y[mask]>0).sum()),'zero':int((y[mask]==0).sum())} for name,mask in [('inner',inner),('early',early)]}
        need(counts['inner']['positive']>0 and counts['inner']['zero']>0 and counts['early']['positive']>0,'Untrainable historical head')
        if case['dataset']=='main':need(counts['early']['zero']>0,'Main source requires both ES classes')
        populations.append({'dataset':case['dataset'],'outer_origin':case['outer_origin'],'inner_origin':case['inner_origin'],'meter':meter,'counts':counts})
        print('CHECKED_PRIOR',case['dataset'],case['inner_origin'],meter,flush=True)
need(len(populations)==48,'Missing historical role checks')
write(HERE/'checks.json',{'status':'PASS12_SYNTHETIC_HEAD_FITS_AND48_HISTORICAL_ROLE_CHECKS','backend':backend,'populations':populations,'production_budget_changed':False,'project_model_fits':0,'calibration_target_files_read':False,'outer_targets_read':False,'versions':{k:importlib.metadata.version(k) for k in ['lightgbm','numpy','pandas','pyarrow']},'source_pins':{str(p):sha(p) for p in [Path(__file__),HERE/'worker.py',PARENT/'tree_worker.py',*SOURCES.values()]}})
print('PASS12_SYNTHETIC_HEAD_FITS_AND48_HISTORICAL_ROLE_CHECKS',flush=True)
