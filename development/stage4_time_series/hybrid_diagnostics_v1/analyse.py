"""Post-hoc mechanism diagnostics; no fitted model or new prediction rule."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import sys,argparse,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent
sys.path.insert(0,str(TS));sys.path.insert(0,str(TS/'learned_hybrid_v2'))
from panel import *
from run_gate import outer_inputs
from fixed_history_blends_v1 import packet,metadata_grid,load_score_targets,score_observations
from score_sequence_family import CACHE_RANGES
import pyarrow as pa
EXPERTS=['LGB127','weekly_mean28d','Chronos2','TimesFM3']
ARMS=EXPERTS+['half_control','equal3_chronos','equal4']

def decomposition(p,y):
    mean=p.mean(axis=1);individual=(p-y[:,None])**2
    diversity=((p-mean[:,None])**2).mean(axis=1)
    ensemble=(mean-y)**2
    np.testing.assert_allclose(individual.mean(axis=1)-diversity,ensemble,rtol=1e-9,atol=1e-10)
    return float(individual.mean()),float(diversity.mean()),float(ensemble.mean())

def freeze():
    y=np.array([0.,1.,2.]);p=np.array([[0.,1.,2.],[1.,2.,3.],[2.,3.,4.]])
    a,b,c=decomposition(p,y);np.testing.assert_allclose([a,b,c],[5/3,2/3,1],rtol=0,atol=1e-12)
    sources=[Path(__file__),TS/'learned_hybrid_v2/run_gate.py',TS/'learned_hybrid_v2/gate.py',TS/'fixed_history_blends_v1.py',TS/'score_sequence_family.py',TS/'panel.py',
      TS/'reliability_hybrid_v1/release_v1.json',TS/'reliability_hybrid_v1/prediction_completion.json',TS/'reliability_hybrid_v1/scoring_v1/per_origin.csv',TS/'reliability_hybrid_v1/scoring_v1/summary.json']
    pins={str(p):sha(p) for p in sources};original=read(TS/'reliability_hybrid_v1/release_v1.json');pins.update(original['pins'])
    done=read(TS/'reliability_hybrid_v1/prediction_completion.json');pins.update(done['pins'])
    for ds in original['origins']:
        _,_,binding,_=packet(ds)
        if ds=='main':pins.update(binding['input_sha256'])
    # Those target cache hashes cover authorized development files; no sealed cache is added.
    need(not any('test_month11' in p for p in pins),'Unexpected sealed source')
    verify(pins)
    write(ROOT/'release.json',{'status':'FROZEN_POSTHOC_HYBRID_MECHANISM_DIAGNOSTICS','pins':pins,'origins':original['origins'],
      'arms':ARMS,'strata':'all; eligible/fallback; meter; horizon[0,7),[7,28),[28,62); observed zero/positive; pre-origin coverage below/at0.95; past zero fraction 0,(0,0.5],>0.5; adjacent-week squared drift/history variance below0.5,0.5to1.5,atleast1.5.',
      'decomposition':'MSE(equal mean)=mean individual MSE-mean squared forecast dispersion. Exact identity, not causal proof.',
      'interpretation':'Post-hoc descriptive development analysis after outcomes inspected. No model selection, no fitted weights, no new hypothesis-confirmation p values.',
      'final_test_read':False,'unit_checks':'Exact synthetic squared-error decomposition passed.'})
    print('FROZEN',sha(ROOT/'release.json'),flush=True)

def labels(dataset,origin,base,key,mapping):
    _,_,binding,_=packet(dataset)
    if dataset=='main':
        start=pd.Timestamp(origin);end=start+pd.Timedelta(hours=1488);frames=[]
        for cache,(lo,hi) in CACHE_RANGES.items():
            if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
            path=RESEARCH/'data_cache'/cache;need(sha(path)==binding['input_sha256'][str(path.resolve())],'Changed target cache')
            frames.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
        raw=pd.concat(frames).sort_values(key).reset_index(drop=True);pd.testing.assert_frame_equal(raw[META],base[META]);need(raw.timestamp.max()<pd.Timestamp('2016-11-01'),'Sealed boundary')
        native=raw.meter_reading.to_numpy();return np.log1p(native.astype('float32')).astype('float64'),native,np.ones(len(raw),bool),{'scope':'same previously scored development windows'}
    contract=read(binding['contract']);meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=1488))
    np.testing.assert_array_equal(meta.row_id,base[key]);targets,receipt=load_score_targets(binding['stores'],contract,origin=origin)
    # Existing scorer validates full-grid predictions and outcome eligibility before analysis.
    report,scored=score_observations(meta,targets,base[['row_id','prediction_log']])
    ordered=targets.set_index('row_id').loc[base[key]];observed=ordered.complete_hour.to_numpy(dtype=bool);native=ordered.power_kw.to_numpy(dtype='float64')
    np.testing.assert_array_equal(base[key].to_numpy()[observed],scored.row_id)
    return np.log1p(native),native,observed,receipt

def strata(mapping,location,eligible,state,native):
    h=mapping.horizon_hour.to_numpy();n=len(h)
    masks={'all':np.ones(n,bool),'sequence_eligible':eligible,'fallback':~eligible,'observed_zero':native==0,'observed_positive':native>0}
    for m in sorted(mapping.meter.unique()):masks[f'meter{m}']=mapping.meter.eq(m).to_numpy()
    for lo,hi in [(0,7),(7,28),(28,62)]:masks[f'horizon_days{lo+1}_{hi}']=(h>=lo*24)&(h<hi*24)
    coverage=np.full(n,np.nan);zero=coverage.copy();drift=coverage.copy()
    ix=location[eligible];coverage[eligible]=state['coverage'][ix];zero[eligible]=state['zero_fraction'][ix];drift[eligible]=np.expm1(state['week_drift'][ix])
    masks.update({'history_coverage_below95pct':eligible&(coverage<.95),'history_coverage_atleast95pct':eligible&(coverage>=.95),
      'history_zero_none':eligible&(zero==0),'history_zero_upto50pct':eligible&(zero>0)&(zero<=.5),'history_zero_over50pct':eligible&(zero>.5),
      'history_drift_below0p5':eligible&(drift<.5),'history_drift_0p5to1p5':eligible&(drift>=.5)&(drift<1.5),'history_drift_atleast1p5':eligible&(drift>=1.5)})
    return masks

def run(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');r=read(ROOT/'release.json');verify(r['pins'])
    out=ROOT/'results';out.mkdir(exist_ok=False);rows=[];pairs=[];identities=[];streams=[];access={};replays=[]
    prior=pd.read_csv(TS/'reliability_hybrid_v1/scoring_v1/per_origin.csv')
    for dataset,origins in r['origins'].items():
        for origin in origins:
            base,key,mapping,loc,eligible,p,state=outer_inputs(dataset,origin)
            y,native,observed,receipt=labels(dataset,origin,base,key,mapping);access[f'{dataset}_{origin}']=receipt
            forecasts=np.column_stack([p,p[:,:2].mean(1),p[:,:3].mean(1),p.mean(1)])
            need(np.isfinite(forecasts).all(),'Invalid full-grid forecasts');need(np.isfinite(y[observed]).all(),'Invalid observed targets')
            masks=strata(mapping,loc,eligible,state,native);err=forecasts-y[:,None]
            for label,m in masks.items():
                m=m&observed
                if not m.any():continue
                e=err[m];se=e**2;count=int(m.sum());sse=se.sum(0);mse=sse/count
                for j,arm in enumerate(ARMS):rows.append({'dataset':dataset,'origin':origin,'stratum':label,'arm':arm,'n':count,'sse':float(sse[j]),'mse':float(mse[j]),'rmsle':float(np.sqrt(mse[j]))})
                if label=='all':
                    for j,arm in enumerate(ARMS[4:],start=4):
                        expected=float(prior.loc[prior.dataset.eq(dataset)&prior.origin.eq(origin)&prior.arm.eq(arm),'rmsle'].iloc[0]);np.testing.assert_allclose(np.sqrt(mse[j]),expected,rtol=1e-11,atol=1e-12)
                        replays.append({'dataset':dataset,'origin':origin,'arm':arm,'rmsle':expected})
                if label=='all' or label.startswith(('meter','history_drift','horizon_days')):
                    cov=np.cov(e[:,:4],rowvar=False,ddof=0);std=np.sqrt(np.diag(cov))
                    for i in range(4):
                        for j in range(i+1,4):
                            corr=float(cov[i,j]/(std[i]*std[j])) if std[i]*std[j]>0 else None
                            pairs.append({'dataset':dataset,'origin':origin,'stratum':label,'expert_a':EXPERTS[i],'expert_b':EXPERTS[j],
                              'n':count,'error_correlation':corr,'opposite_error_sign_fraction':float(np.mean(e[:,i]*e[:,j]<0)),
                              'a_lower_absolute_error_fraction':float(np.mean(np.abs(e[:,i])<np.abs(e[:,j]))),'tie_absolute_error_fraction':float(np.mean(np.abs(e[:,i])==np.abs(e[:,j])))})
                for k,arm in [(3,'equal3_chronos'),(4,'equal4')]:
                    individual,diversity,ensemble=decomposition(p[m,:k],y[m]);need(abs(ensemble-mse[ARMS.index(arm)])<1e-10,'Decomposition mismatch')
                    identities.append({'dataset':dataset,'origin':origin,'stratum':label,'arm':arm,'n':count,'mean_individual_mse':individual,'forecast_dispersion':diversity,'ensemble_mse':ensemble,'best_individual_mse':float(mse[:k].min()),'gain_mse_vs_half_control':float(mse[4]-ensemble)})
            sm=mapping.loc[observed,['building_id','meter','site_id']].copy();sm['n']=1
            for j,arm in enumerate(ARMS):sm[arm]=err[observed,j]**2
            agg=sm.groupby(['building_id','meter','site_id'],as_index=False).sum();agg.insert(0,'origin',origin);agg.insert(0,'dataset',dataset);streams.append(agg)
            print('DIAGNOSED',dataset,origin,int(observed.sum()),flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/'per_origin_strata.csv',index=False);pair=pd.DataFrame(pairs);pair.to_csv(out/'per_origin_error_pairs.csv',index=False)
    pd.DataFrame(identities).to_csv(out/'ensemble_decomposition.csv',index=False);pd.concat(streams).to_csv(out/'per_stream_sse.csv',index=False)
    average=frame.groupby(['dataset','stratum','arm'],as_index=False).agg(rmsle=('rmsle','mean'),origins=('origin','nunique'),observations_counting_overlapping_windows=('n','sum'))
    average.to_csv(out/'equal_origin_strata.csv',index=False)
    wide=average.pivot(index=['dataset','stratum'],columns='arm',values='rmsle')
    for arm in ['equal3_chronos','equal4']:wide[arm+'_gain_pct_vs_half']=100*(1-wide[arm]/wide.half_control)
    wide.to_csv(out/'stratum_comparison.csv');pair.groupby(['dataset','stratum','expert_a','expert_b'],as_index=False)[['error_correlation','opposite_error_sign_fraction','a_lower_absolute_error_fraction']].mean().to_csv(out/'equal_origin_error_pairs.csv',index=False)
    write(out/'target_access_receipts.json',access)
    write(out/'completion.json',{'status':'COMPLETE_POSTHOC_TWO_DATASET_HYBRID_DIAGNOSTICS','release_sha256':digest,'origins':7,'replayed_metrics':replays,
      'all_decomposition_identities_passed':True,'stratum_rows':len(rows),'model_fits':0,'new_prediction_rules':0,'final_test_read':False,
      'interpretation':'Associations and exact squared-error decomposition only; no causal mechanism proof or out-of-sample confirmation. Overlapping main windows are not independent.',
      'artifact_pins':{str(p):sha(p) for p in out.iterdir() if p.is_file()}})
    print(wide[['equal3_chronos_gain_pct_vs_half','equal4_gain_pct_vs_half']].to_string(),flush=True)

if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','run']);p.add_argument('--sha256');a=p.parse_args()
    if a.action=='freeze':freeze()
    else:run(a.sha256)
