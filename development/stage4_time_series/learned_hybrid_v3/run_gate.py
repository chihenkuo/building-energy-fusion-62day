import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,argparse,datetime,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FOUNDATION_ROOT=ROOT.parent/'learned_hybrid_v1'
sys.path.insert(0,str(ROOT.parent))
from panel import *
from fixed_history_blends_v1 import packet,reference
from gate import ARMS,history_state,features,fit_global,fit_conditional,predict
import pyarrow as pa

FAMILIES=['Chronos2','TimesFM3']

def outer_paths(dataset,origin,family):
    root=HERE/('runs/run_v2' if dataset=='main' else 'external_v1/runs/run_v1')
    return [root/f'{origin}_{family}_meter{m}' for m in range(4 if dataset=='main' else 3)]

def freeze():
    check=read(ROOT/'gate_checks_v1.json');need(check['status']=='PASS_ANALYTIC_GRADIENT_MASK_ABLATION_CONVEXITY_LEARNING_SERIALIZATION','Unchecked gate')
    pipeline=read(ROOT/'gate_pipeline_checks_v2/checks.json');need(pipeline['status']=='PASS_INNER_ASSEMBLY_IMPORTANCE_WEIGHTS_LABEL_ISOLATION_REMOVED_EXPERT_AND_OUTER_REPLAY','Unchecked gate assembly');verify(pipeline['source_pins'])
    done=read(ROOT/'preparation_completion_v1.json');pins={str(p):sha(p) for p in [Path(__file__),ROOT/'gate.py',ROOT/'gate_checks_v1.json',ROOT/'score_gate.py',ROOT/'gate_queue.py',ROOT/'preparation_completion_v1.json',ROOT/'foundation_release_v1.json',ROOT/'tree_release_v1.json',HERE/'panel.py',HERE/'fixed_history_blends_v1.py']}
    for p in [ROOT/'gate_pipeline_checks_v2/checks.json',ROOT/'check_gate_pipeline.py',HERE/'reliability_hybrid_v1/scoring_v1/per_origin.csv',HERE/'analyse_fixed_history_blends_v1.py',HERE/'score_sequence_family.py']:
        pins[str(p)]=sha(p)
    for name in ['external_metrics.py','score_external.py','monthly_target_store.py','paired_block_bootstrap.py','energy_application_diagnostics.py']:
        p=RESEARCH/'external_candidates/cu_bems'/name;pins[str(p)]=sha(p)
    for case in done['cases']:
        for key,digest in [('private_calibration_targets','calibration_targets_sha256'),('history_path','history_sha256')]:pins[case[key]]=case[digest]
        p=Path(case['panel']);pins[str(p/'manifest.json')]=case['panel_manifest_sha256'];pins.update(read(p/'manifest.json')['artifact_pins'])
    origins={ds:sorted({c['outer_origin'] for c in done['cases'] if c['dataset']==ds}) for ds in ['main','external']}
    for ds,dates in origins.items():
        source,r,b,h=packet(ds);pins[str(source/'prediction_completion.json')]=sha(source/'prediction_completion.json');pins.update(h['prediction_pins'])
        binding=Path(r['reference_binding' if ds=='main' else 'binding']);pins[str(binding)]=sha(binding)
        for origin in dates:
            p=HERE/('prepared_main' if ds=='main' else 'external_v1/prepared')/origin;pins[str(p/'manifest.json')]=sha(p/'manifest.json');pins.update(read(p/'manifest.json')['artifact_pins'])
            for item in b['references']:
                if item['origin']==origin and (ds=='main' or item['method']=='reference'):pins[item['path']]=item['sha256']
            for family in FAMILIES:
                for path in outer_paths(ds,origin,family):
                    receipt=read(path/'result.json');p=path/'predictions_with_fallback_required.parquet';pins[str(p)]=receipt['prediction_sha256'];pins[str(path/'result.json')]=sha(path/'result.json')
    verify(pins)
    write(ROOT/'gate_release_v1.json',{'status':'FROZEN_NESTED_LEARNED_MIXTURE_EXPERIMENT','pins':pins,'origins':origins,'arms':ARMS,
      'created_at':datetime.datetime.now().astimezone().isoformat(),'versions':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy']},
      'expert_order':['LGB127','weekly_mean28d','Chronos2','TimesFM3'],'max_samples_per_stream_per_inner_case':64,
      'sampling':'Uniform available hours within eligible historical stream; inverse sampling weights reproduce pooled observed-row loss within each case, then equalize the two cases. Fixed PCG64 seed20261009+offset_days. No residual-based selection.',
      'primary_loss':'Weighted squared error of native log1p targets; conditional objective divided by training target variance.',
      'global':'Nonnegative sum-to-one SLSQP quadratic mixture, same calibration sample as conditional gate.',
      'conditional':'Softmax linear gate anchored at fitted global weights, standardized and clipped metadata, ridge0.001; L-BFGS-B max250, convergence required. No hyperparameter search on outer labels.',
      'features':'Pre-origin history mean, std, coverage, weekday-hour support, phase noise, adjacent-week drift, observed zero fraction, horizon, and the selected expert predictions. No series/site identifier or future target/mask feature.',
      'controls':'generic3 excludes support, stability and zero features; four ablations each remove one group from conditional3. Three-branch models do not consume TimesFM predictions as inputs.',
      'model_fits_planned':63,'prediction_sets_planned':84,'all_outer_predictions_before_new_scores':True,
      'limitations':['Two overlapping historical origins, not independent repeated cohorts.','Adaptive development; no SOTA, calibrated uncertainty or algorithmic novelty claim.','Inner LGB main early-stop cleaning differs from legacy parent, as disclosed in tree release.','Foundation pretraining independence unproven; weather-conditional experts.','External refit on one physical CU-BEMS building is not unchanged-weight transfer.'],
      'final_test_read':False})
    print('FROZEN',sha(ROOT/'gate_release_v1.json'),flush=True)

def ready():
    f=read(FOUNDATION_ROOT/'foundation_completion_v1.json');t=read(ROOT/'tree_completion_v1.json')
    need(f['status']=='COMPLETE96_NESTED_FOUNDATION_FORECASTS' and t['status']=='COMPLETE48_NESTED_LGB127_FORECASTS','Incomplete historical experts')
    need(len(f['results'])==96 and len(t['results'])==48,'Wrong expert inventory')
    for completion,name,keys in [(f,'foundation_release_v1.json',['dataset','outer_origin','offset_days','family','meter']),
                                 (t,'tree_release_v1.json',['dataset','outer_origin','offset_days','meter'])]:
        path=(FOUNDATION_ROOT if completion is f else ROOT)/name;need(completion['release_sha256']==sha(path),'Historical expert release mismatch')
        expected={tuple(j[k] for k in keys) for j in read(path)['jobs']}
        actual=[tuple(j[k] for k in keys) for j in completion['results']]
        need(len(set(actual))==len(actual) and set(actual)==expected,'Missing or duplicated historical experts')
        need(all(j['status']=='COMPLETE' for j in completion['results']),'Incomplete historical expert job')
    pins={}
    for job in f['results']+t['results']:
        path=Path(job['path']);receipt=path/'result.json';need(sha(receipt)==job['receipt_sha256'],'Changed expert receipt')
        r=read(receipt);need(not r['outer_targets_read'],'Unsafe expert')
        need(r['meter']==job['meter'],'Historical expert meter mismatch')
        if 'family' in job:
            need(r['family']==job['family'] and pd.Timestamp(r['origin'])==pd.Timestamp(job['inner_origin']),'Historical foundation case mismatch')
        else:
            need(all(r['case'][k]==job[k] for k in ['dataset','outer_origin','offset_days']),'Historical tree case mismatch')
        pred=path/('predictions_with_fallback_required.parquet' if 'family' in job else 'predictions.parquet')
        need(sha(pred)==r['prediction_sha256'],'Changed expert prediction');pins[str(pred)]=r['prediction_sha256'];pins[str(receipt)]=job['receipt_sha256']
    return pins

def inner_experts(case):
    prefix=f"{case['dataset']}_{case['outer_origin']}_prior{case['offset_days']}d";count=4 if case['dataset']=='main' else 3
    frames=[pd.read_parquet(ROOT/'tree_runs'/f'{prefix}_meter{m}'/'predictions.parquet') for m in range(count)]
    tree=pd.concat(frames).sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(tree.original_row_id,np.arange(len(tree)));p=np.repeat(tree.prediction_log.to_numpy(dtype='float64')[:,None],4,axis=1)
    cat=pd.read_parquet(Path(case['panel'])/'catalog.parquet');need(len(tree)==len(cat)*1488,'Incomplete dense tree grid')
    hist=np.load(case['history_path']);selected=hist['series_index'];need(set(selected)==set(cat.loc[cat.sequence_eligible,'series_index']),'History eligibility mismatch')
    grid=p[:,1].reshape(len(cat),1488);grid[selected]=hist['weekly_mean28d']
    for j,family in enumerate(FAMILIES,start=2):
        paths=[FOUNDATION_ROOT/'foundation_runs'/f'{prefix}_{family}_meter{m}'/'predictions_with_fallback_required.parquet' for m in range(count)]
        frame=pd.concat([pd.read_parquet(f) for f in paths]).sort_values('original_row_id').reset_index(drop=True)
        np.testing.assert_array_equal(frame.original_row_id,tree.original_row_id)
        eligible=np.repeat(cat.sequence_eligible.to_numpy(),1488);np.testing.assert_array_equal(frame.sequence_eligible,eligible)
        need(frame.loc[eligible,'prediction_log'].notna().all() and frame.loc[~eligible,'prediction_log'].isna().all(),'Wrong expert fallback')
        p[:,j]=np.where(eligible,frame.prediction_log,p[:,0])
    need(np.isfinite(p).all() and (p>=0).all(),'Bad calibration forecasts');return p,cat

def sample_case(case,maximum):
    panel=Path(case['panel']);m=read(panel/'manifest.json');need(pd.Timestamp(case['inner_end_exclusive'])<=pd.Timestamp(case['outer_origin']),'Calibration target boundary')
    p,cat=inner_experts(case);selected=cat.loc[cat.sequence_eligible,'series_index'].to_numpy()
    context=np.load(panel/'past_log.npy',mmap_mode='r')[selected,-672:];mask=np.load(panel/'past_mask.npy',mmap_mode='r')[selected,-672:];state=history_state(context,mask)
    # First analytic calibration-outcome access, after all144 expert jobs verified.
    private=np.load(case['private_calibration_targets']);observed=private['observed_mask'];target=private['target_log'];rng=np.random.default_rng(20261009+case['offset_days'])
    series=[];hours=[];weights=[]
    for loc,s in enumerate(selected):
        available=np.flatnonzero(observed[s]);n=len(available)
        if n==0:continue
        h=np.sort(rng.choice(available,min(maximum,n),replace=False));series.extend([loc]*len(h));hours.extend(h.tolist());weights.extend([n/len(h)]*len(h))
    series=np.asarray(series,dtype=int);hours=np.asarray(hours,dtype=int);global_series=selected[series];flat=global_series*1488+hours
    weights=np.asarray(weights,dtype='float64');weights/=weights.sum()
    pp=p[flat];yy=target[global_series,hours].astype('float64');need(np.isfinite(yy).all() and (yy>=0).all(),'Invalid calibration targets')
    x3,n3=features(state,series,hours,pp[:,:3]);x4,n4=features(state,series,hours,pp)
    return pp,yy,weights,x3,n3,x4,n4,{'inner_origin':case['inner_origin'],'samples':len(yy),'available_rows':int(observed[selected].sum()),'calibration_max_time':str(pd.Timestamp(case['inner_end_exclusive'])-pd.Timedelta(hours=1))}

def train_models(cases,out,maximum):
    blocks=[sample_case(c,maximum) for c in cases];need(len(blocks)==2,'Require two historical origins')
    p=np.concatenate([b[0] for b in blocks]);y=np.concatenate([b[1] for b in blocks]);w=np.concatenate([b[2]/2 for b in blocks])
    x3=np.concatenate([b[3] for b in blocks]);n3=blocks[0][4];x4=np.concatenate([b[5] for b in blocks]);n4=blocks[0][6]
    need(all(b[4]==n3 and b[6]==n4 for b in blocks),'Changed features')
    models={'global3':fit_global(p[:,:3],y,w),'global4':fit_global(p,y,w)}
    for arm in ['generic3','conditional3','no_support3','no_stability3','no_horizon3','no_zero3','conditional4']:
        four=arm.endswith('4');models[arm]=fit_conditional(p if four else p[:,:3],y,w,x4 if four else x3,n4 if four else n3,arm,models['global4' if four else 'global3'])
        print('FITTED_GATE',arm,models[arm]['iterations'],flush=True)
    out.mkdir(parents=True,exist_ok=False)
    for arm,model in models.items():write(out/(arm+'.json'),model)
    write(out/'training_receipt.json',{'cases':[b[7] for b in blocks],'samples':len(y),'models':list(models),'weight_sum':float(w.sum()),'outer_targets_read':False})
    return models

def outer_inputs(dataset,origin):
    _,_,binding,hist=packet(dataset);base=reference(binding,origin,dataset);key='original_row_id' if dataset=='main' else 'row_id'
    panel=HERE/('prepared_main' if dataset=='main' else 'external_v1/prepared')/origin
    meta=pd.read_parquet(panel/'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True);np.testing.assert_array_equal(meta.original_row_id,base[key])
    cat=pd.read_parquet(panel/'catalog.parquet');selected=cat.loc[cat.sequence_eligible,'series_index'].to_numpy();location=pd.Index(selected).get_indexer(meta.series_index);eligible=location>=0
    p=np.repeat(base.prediction_log.to_numpy(dtype='float64')[:,None],4,axis=1)
    source=next(i for i in hist['predictions'] if i['origin']==origin and i['arm']=='weekly_mean28d')
    h=pd.read_parquet(source['path']).sort_values(key).reset_index(drop=True);np.testing.assert_array_equal(h[key],base[key]);np.testing.assert_array_equal(h.sequence_eligible,eligible)
    p[:,1]=np.where(eligible,h.prediction_log,p[:,0])
    for j,family in enumerate(FAMILIES,start=2):
        f=pd.concat([pd.read_parquet(q/'predictions_with_fallback_required.parquet') for q in outer_paths(dataset,origin,family)]).sort_values('original_row_id').reset_index(drop=True)
        np.testing.assert_array_equal(f.original_row_id,base[key]);np.testing.assert_array_equal(f.sequence_eligible,eligible);p[:,j]=np.where(eligible,f.prediction_log,p[:,0])
    state=history_state(np.load(panel/'past_log.npy',mmap_mode='r')[selected,-672:],np.load(panel/'past_mask.npy',mmap_mode='r')[selected,-672:])
    return base,key,meta,location,eligible,p,state

def generate(digest):
    release=ROOT/'gate_release_v1.json';need(sha(release)==digest,'Changed release');r=read(release);verify(r['pins'])
    for k,v in r['versions'].items():need(importlib.metadata.version(k)==v,'Changed package '+k)
    expert_pins=ready();done=read(ROOT/'preparation_completion_v1.json');dest=ROOT/'gate_predictions';dest.mkdir(exist_ok=False);items=[];pins={};weights_report=[]
    for dataset,origins in r['origins'].items():
        for origin in origins:
            cases=[c for c in done['cases'] if c['dataset']==dataset and c['outer_origin']==origin]
            modelout=ROOT/'gate_models'/f'{dataset}_{origin}';models=train_models(cases,modelout,r['max_samples_per_stream_per_inner_case'])
            base,key,meta,location,eligible,p,state=outer_inputs(dataset,origin);rows=np.flatnonzero(eligible)
            outputs={'half_control':(p[:,0]+p[:,1])/2,'equal3_chronos':p[:,:3].mean(1),'equal4':p.mean(1)}
            for arm in models:outputs[arm]=p[:,0].copy()
            sums={arm:np.zeros(4 if arm.endswith('4') else 3) for arm in models}
            for start in range(0,len(rows),65536):
                take=rows[start:start+65536];h=meta.horizon_hour.to_numpy()[take];pp=p[take]
                x3,n3=features(state,location[take],h,pp[:,:3]);x4,n4=features(state,location[take],h,pp)
                for arm,model in models.items():
                    four=arm.endswith('4');q,w=predict(model,pp if four else pp[:,:3],x4 if four else x3,n4 if four else n3)
                    outputs[arm][take]=q;sums[arm]+=w.sum(0)
            for arm in ARMS:
                q=outputs[arm];need(np.isfinite(q).all(),'Invalid outer predictions');np.testing.assert_allclose(q[~eligible],p[~eligible,0],rtol=1e-14,atol=1e-14)
                path=dest/f'{dataset}_{origin}_{arm}.parquet';pd.DataFrame({key:base[key],'prediction_log':q}).to_parquet(path,index=False)
                items.append({'dataset':dataset,'origin':origin,'arm':arm,'path':str(path),'rows':len(q)});pins[str(path)]=sha(path)
            for arm in models:weights_report.append({'dataset':dataset,'origin':origin,'arm':arm,'mean_eligible_weights':(sums[arm]/len(rows)).tolist()})
            for path in modelout.iterdir():pins[str(path)]=sha(path)
            print('PREDICTED_ALL_GATES',dataset,origin,flush=True)
    need(len(items)==84,'Incomplete gate forecast inventory')
    write(ROOT/'gate_prediction_completion_v1.json',{'status':'COMPLETE84_LEARNED_MIXTURE_FORECASTS','release_sha256':digest,
      'predictions':items,'pins':pins,'historical_expert_pins':expert_pins,'weight_diagnostics':weights_report,'gate_model_fits':63,'outer_targets_read':False,'final_test_read':False})

if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','predict']);p.add_argument('--sha256');a=p.parse_args()
    if a.action=='freeze':freeze()
    else:generate(a.sha256)
