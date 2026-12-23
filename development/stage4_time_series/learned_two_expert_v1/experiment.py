"""Matched foundation-removal ablation: LGB127 plus weekly history only."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k] = '1'
import sys, importlib.util, importlib.metadata, time, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parent
TS = ROOT.parent
PARENT = TS/'learned_hybrid_v3'
sys.path.insert(0, str(TS))
from panel import *
from fixed_history_blends_v1 import packet, reference
spec = importlib.util.spec_from_file_location('two_expert_kernel', PARENT/'gate.py')
gate = importlib.util.module_from_spec(spec); spec.loader.exec_module(gate)
ARMS = ['half_control','global2','generic2','conditional2']


def event(state, **kw):
    row = dict(time=datetime.datetime.now().astimezone().isoformat(), state=state, pid=os.getpid(), **kw)
    with (ROOT/'events.jsonl').open('a', encoding='utf8') as f:
        f.write(json.dumps(row) + '\n')
    print(row, flush=True)


def case_sources(case):
    prefix = f"{case['dataset']}_{case['outer_origin']}_prior{case['offset_days']}d"
    return [PARENT/'tree_runs'/f'{prefix}_meter{m}' for m in range(4 if case['dataset']=='main' else 3)]


def authenticate_case(case):
    pins = {}
    for meter,folder in enumerate(case_sources(case)):
        r = read(folder/'result.json')
        need(r['status']=='COMPLETE_NESTED_LGB127_FORECAST' and r['outer_targets_read'] is False and r['calibration_targets_read'] is False, 'Incomplete or unsafe tree receipt')
        need(r['meter']==meter,'Wrong historical meter')
        need(all(r['case'][k]==case[k] for k in ['dataset','outer_origin','offset_days','inner_origin','panel_manifest_sha256']), 'Wrong tree case')
        pred = folder/'predictions.parquet'; need(sha(pred)==r['prediction_sha256'], 'Changed historical predictions')
        pins[str(pred)] = sha(pred); pins[str(folder/'result.json')] = sha(folder/'result.json')
    need(sha(case['history_path'])==case['history_sha256'], 'Changed weekly history')
    need(sha(case['private_calibration_targets'])==case['calibration_targets_sha256'], 'Changed calibration store')
    return pins


def historical_inputs(case):
    tree = pd.concat([pd.read_parquet(p/'predictions.parquet') for p in case_sources(case)]).sort_values('original_row_id').reset_index(drop=True)
    panel = Path(case['panel']); cat = pd.read_parquet(panel/'catalog.parquet')
    np.testing.assert_array_equal(tree.original_row_id, np.arange(len(cat)*1488))
    history = np.load(case['history_path']); selected = history['series_index']
    np.testing.assert_array_equal(selected, cat.loc[cat.sequence_eligible,'series_index'])
    p = np.repeat(tree.prediction_log.to_numpy(dtype='float64')[:,None], 2, axis=1)
    p[:,1].reshape(len(cat),1488)[selected] = history['weekly_mean28d']
    need(np.isfinite(p).all() and (p>=0).all(), 'Invalid historical forecasts')
    state = gate.history_state(np.load(panel/'past_log.npy',mmap_mode='r')[selected,-672:],np.load(panel/'past_mask.npy',mmap_mode='r')[selected,-672:])
    return p, selected, state


def sampled_rows(observed, selected, offset, maximum=64):
    rng = np.random.default_rng(20261009+offset); series=[]; hours=[]; weights=[]
    for loc,s in enumerate(selected):
        available = np.flatnonzero(observed[s]); n = len(available)
        if n==0: continue
        h = np.sort(rng.choice(available,min(maximum,n),replace=False))
        series.extend([loc]*len(h)); hours.extend(h.tolist()); weights.extend([n/len(h)]*len(h))
    series=np.asarray(series,dtype=int); hours=np.asarray(hours,dtype=int); weights=np.asarray(weights,dtype='float64')
    need(len(weights)>0,'No calibration observations'); weights/=weights.sum()
    return series,hours,weights


def sample_case(case):
    need(pd.Timestamp(case['inner_end_exclusive'])<=pd.Timestamp(case['outer_origin']), 'Calibration reaches outer horizon')
    p,selected,state=historical_inputs(case)
    private=np.load(case['private_calibration_targets']); observed=private['observed_mask']; target=private['target_log']
    series,hours,w=sampled_rows(observed,selected,case['offset_days'])
    pp=p[selected[series]*1488+hours]; yy=target[selected[series],hours].astype('float64')
    x,names=gate.features(state,series,hours,pp)
    return pp,yy,w,x,names,dict(inner_origin=case['inner_origin'],samples=len(yy),available_rows=int(observed[selected].sum()),calibration_max_time=str(pd.Timestamp(case['inner_end_exclusive'])-pd.Timedelta(hours=1)))


def outer_inputs(dataset,origin):
    _,_,binding,hist=packet(dataset); base=reference(binding,origin,dataset); key='original_row_id' if dataset=='main' else 'row_id'
    panel=TS/('prepared_main' if dataset=='main' else 'external_v1/prepared')/origin
    meta=pd.read_parquet(panel/'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(meta.original_row_id,base[key])
    cat=pd.read_parquet(panel/'catalog.parquet'); selected=cat.loc[cat.sequence_eligible,'series_index'].to_numpy()
    location=pd.Index(selected).get_indexer(meta.series_index); eligible=location>=0
    p=np.repeat(base.prediction_log.to_numpy(dtype='float64')[:,None],2,axis=1)
    item=next(i for i in hist['predictions'] if i['origin']==origin and i['arm']=='weekly_mean28d')
    h=pd.read_parquet(item['path']).sort_values(key).reset_index(drop=True)
    np.testing.assert_array_equal(h[key],base[key]); np.testing.assert_array_equal(h.sequence_eligible,eligible)
    p[:,1]=np.where(eligible,h.prediction_log,p[:,0])
    state=gate.history_state(np.load(panel/'past_log.npy',mmap_mode='r')[selected,-672:],np.load(panel/'past_mask.npy',mmap_mode='r')[selected,-672:])
    return base,key,meta,location,eligible,p,state


def freeze():
    checks=read(ROOT/'checks.json'); need(checks['status']=='PASS_TWO_EXPERT_FITS_SAMPLING_AND_ACTUAL_MAIN_EXTERNAL_REPLAYS','Unchecked experiment')
    verify(checks['source_pins']); verify(checks['historical_prediction_pins'])
    parent_path=PARENT/'gate_release_v1.json'; prior=read(parent_path)
    pins={**prior['pins'],str(parent_path):sha(parent_path),str(PARENT/'gate.py'):sha(PARENT/'gate.py')}
    for path in list(ROOT.glob('*.py'))+[ROOT/'checks.json',ROOT/'scorer_derivation.json']:
        pins[str(path)]=sha(path)
    verify(pins)
    write(ROOT/'release.json',dict(status='FROZEN_FOUNDATION_REMOVAL_ABLATION_21_FITS_28_FORECASTS',pins=pins,arms=ARMS,origins=prior['origins'],
        versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy']},parent_release_sha256=sha(parent_path),
        training='Same two preceding origins and sampling as parent; only two experts, same global and linear softmax optimization. Authenticate all historical tree receipts for each outer origin before accessing its calibration outcomes.',
        selectors={'generic2':'generic3 feature selector with two expert columns','conditional2':'conditional3 feature selector with two expert columns'},
        fallback='All four arms use original direct LGB on ineligible histories.',new_fits=21,new_forecasts=28,
        limitations=prior['limitations']+['Removing foundation models is an ablation, not a new algorithm. Same adaptive development outcomes; no untouched validation claim. Historical tree stages may finish concurrently, but all28 forecasts precede new scoring.']))
    print('FROZEN',sha(ROOT/'release.json'),flush=True)


def generate(digest):
    import psutil
    need(sha(ROOT/'release.json')==digest,'Changed release'); r=read(ROOT/'release.json'); verify(r['pins'])
    for k,v in r['versions'].items(): need(importlib.metadata.version(k)==v,'Changed runtime')
    dest=ROOT/'predictions'; dest.mkdir(exist_ok=False); items=[]; pins={}; expert_pins={}; weights=[]
    cases_all=read(PARENT/'preparation_completion_v1.json')['cases']
    for dataset,origins in r['origins'].items():
        for origin in origins:
            cases=[c for c in cases_all if c['dataset']==dataset and c['outer_origin']==origin]; need(len(cases)==2,'Wrong cases')
            sources=[p for c in cases for p in case_sources(c)]
            while not all((p/'result.json').exists() for p in sources):
                try:
                    proc=psutil.Process(22596); need(abs(proc.create_time()-1791567672.683454)<.01,'Tree PID reused')
                except psutil.NoSuchProcess:
                    raise RuntimeError('Tree controller ended with required receipts missing')
                time.sleep(15)
            for c in cases: expert_pins.update(authenticate_case(c))
            blocks=[sample_case(c) for c in cases]
            p=np.concatenate([b[0] for b in blocks]); y=np.concatenate([b[1] for b in blocks]); w=np.concatenate([b[2]/2 for b in blocks]); x=np.concatenate([b[3] for b in blocks]); names=blocks[0][4]
            need(all(b[4]==names for b in blocks),'Changed features')
            models={'global2':gate.fit_global(p,y,w)}
            for arm,selector in [('generic2','generic3'),('conditional2','conditional3')]:
                models[arm]=gate.fit_conditional(p,y,w,x,names,selector,models['global2'])
                models[arm]['experiment_arm']=arm; models[arm]['expert_count']=2
            modeldir=ROOT/'models'/f'{dataset}_{origin}'; modeldir.mkdir(parents=True,exist_ok=False)
            for arm,model in models.items():
                path=modeldir/(arm+'.json'); write(path,model); restored=read(path)
                np.testing.assert_array_equal(gate.predict(model,p[:512],x[:512],names)[0],gate.predict(restored,p[:512],x[:512],names)[0])
            write(modeldir/'training_receipt.json',dict(cases=[b[5] for b in blocks],samples=len(y),models=list(models),outer_targets_read=False))
            event('FITTED_THREE_TWO_EXPERT_GATES',dataset=dataset,origin=origin,samples=len(y))
            base,key,meta,location,eligible,p,state=outer_inputs(dataset,origin)
            outputs={a:p[:,0].copy() for a in models}; outputs['half_control']=p.mean(1); rows=np.flatnonzero(eligible); sums={a:np.zeros(2) for a in models}
            for start in range(0,len(rows),65536):
                take=rows[start:start+65536]; x,names=gate.features(state,location[take],meta.horizon_hour.to_numpy()[take],p[take])
                for arm,model in models.items():
                    q,ww=gate.predict(model,p[take],x,names); outputs[arm][take]=q; sums[arm]+=ww.sum(0)
            for arm,q in outputs.items():
                need(np.isfinite(q).all() and (q>=0).all(),'Invalid forecast'); np.testing.assert_array_equal(q[~eligible],p[~eligible,0])
                path=dest/f'{dataset}_{origin}_{arm}.parquet'; pd.DataFrame({key:base[key],'prediction_log':q}).to_parquet(path,index=False)
                pins[str(path)]=sha(path); items.append(dict(dataset=dataset,origin=origin,arm=arm,path=str(path),rows=len(q)))
            for path in modeldir.iterdir(): pins[str(path)]=sha(path)
            weights.extend(dict(dataset=dataset,origin=origin,arm=a,mean_eligible_weights=(v/len(rows)).tolist()) for a,v in sums.items())
            event('PREDICTED_FOUR_TWO_EXPERT_ARMS',dataset=dataset,origin=origin)
    need(len(items)==28,'Incomplete predictions')
    write(ROOT/'prediction_completion.json',dict(status='COMPLETE28_TWO_EXPERT_FORECASTS',release_sha256=digest,predictions=items,pins=pins,historical_expert_pins=expert_pins,weight_diagnostics=weights,gate_model_fits=21,outer_targets_read=False,final_test_read=False))


if __name__=='__main__':
    if sys.argv[1]=='freeze': freeze()
    else: generate(sys.argv[2])
