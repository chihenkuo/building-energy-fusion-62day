"""Descriptive five-expert complementarity; oracle bounds are not predictors."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,json,importlib.util,argparse
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
H=Path(__file__).resolve().parent;TS=H.parent;R=TS.parent
spec=importlib.util.spec_from_file_location('existing_hybrid_diagnostics',TS/'hybrid_diagnostics_v1/analyse.py')
diag=importlib.util.module_from_spec(spec);spec.loader.exec_module(diag)
read,write,sha,need,verify=diag.read,diag.write,diag.sha,diag.need,diag.verify
MAIN=R/'stage3/hurdle_ensemble_v1';CU=R/'external_candidates/cu_bems/hurdle_ensemble_v1'
EXPERTS=diag.EXPERTS+['hurdle']
def quantities(p,y):
    need(p.ndim==2 and p.shape[1]==5 and len(y)==len(p),'Bad prediction shapes')
    e=p-y[:,None];se=e*e
    lo4=p[:,:4].min(1);hi4=p[:,:4].max(1);lo5=p.min(1);hi5=p.max(1)
    b4=(y-np.clip(y,lo4,hi4))**2;b5=(y-np.clip(y,lo5,hi5))**2
    best4=se[:,:4].min(1);best5=se.min(1)
    need((b5<=b4+1e-12).all() and (b5<=best5+1e-12).all() and (best5<=best4+1e-12).all(),'Invalid oracle ordering')
    ties=se==best5[:,None];credits=ties/ties.sum(1)[:,None]
    q=p[:,:4].mean(1);half=.5*(q+p[:,4])
    return e,se,credits,{'oracle_convex4':b4,'oracle_convex5':b5,'oracle_select4':best4,'oracle_select5':best5,
      'equal4':(q-y)**2,'half_hurdle_equal4':(half-y)**2,'hurdle':se[:,4]},lo4,hi4,lo5,hi5
def freeze():
    p=np.array([[1.,2.,3.,4.,0.],[0.,2.,4.,6.,8.],[2.,2.,2.,2.,2.]])
    y=np.array([0.,3.,5.]);e,se,credit,v,*_=quantities(p,y)
    np.testing.assert_array_equal(v['oracle_convex4'],[1,0,9]);np.testing.assert_array_equal(v['oracle_convex5'],[0,0,9]);np.testing.assert_array_equal(v['oracle_select5'],[0,1,9])
    np.testing.assert_allclose(credit.sum(1),1);np.testing.assert_array_equal(credit[2],np.full(5,.2))
    prior=read(TS/'hybrid_diagnostics_v1/release.json');pins=dict(prior['pins'])
    main=read(MAIN/'release.json');need(sha(MAIN/'release.json')=='0705d8765089464b06aaee2b09478af2a03bcb319b61db397f421ad93b811e79','Changed main recipe');pins.update(main['pins']);pins.update(main['target_pins'])
    external=read(CU/'release.json');need(sha(CU/'release.json')=='6fcebe8507a1e5c2242635918ec29592afb9aa80d10a9cc1c81950705f564c1f','Changed external recipe');pins.update(external['pins'])
    done=read(CU/'prediction_completion.json');compath=Path(external['hurdle_completion']);need(sha(compath)==done['hurdle_completion_sha256'],'Changed external hurdle completion')
    completion=read(compath)
    for x in completion['predictions']:pins[x['path']]=x['sha256']
    for p in [Path(__file__),TS/'hybrid_diagnostics_v1/analyse.py',TS/'hybrid_diagnostics_v1/release.json',MAIN/'release.json',MAIN/'scoring/per_origin.csv',CU/'release.json',CU/'prediction_completion.json',compath,CU/'scoring/per_origin.csv']:pins[str(p)]=sha(p)
    need(not any('test_month11' in p or 'external_sealed' in p for p in pins),'Sealed source must not be included');verify(pins)
    write(H/'release.json',{'status':'FROZEN_DESCRIPTIVE_FIVE_EXPERT_CAPACITY_AUDIT','pins':pins,'origins':prior['origins'],'main_cases':main['cases'],'external_hurdle_predictions':completion['predictions'],
      'experts':EXPERTS,'strata':['all','eligible','fallback','zero','positive','horizon1_7','horizon8_28','horizon29_62','meter'],
      'meaning':'Pointwise best-expert selection and projection of known outcomes onto forecast intervals are unavailable oracle bounds. They use the evaluation targets, are not deployable models, and must not appear as achieved performance in the main comparison.',
      'purpose':'Measure complementarity, common-direction misses and the marginal envelope expansion from hurdle, to interpret the already frozen routing tests. No weights, experts, hyperparameters or thresholds are changed.',
      'synthetic_checks':'Known exact bounds, nested envelope monotonicity and tie-shared oracle winner credits.',
      'new_fits':0,'deployable_prediction_sets':0,'scope':'Repeatedly inspected development windows. Main origins overlap; CU-BEMS is one physical building. Descriptive only.'})
    print('FROZEN',sha(H/'release.json'),flush=True)
def main(digest):
    need(sha(H/'release.json')==digest,'Changed release');r=read(H/'release.json');verify(r['pins'])
    out=H/'results';out.mkdir(exist_ok=False);rows=[];pairs=[];wins=[];replays=[]
    old_main=pd.read_csv(MAIN/'scoring/per_origin.csv');old_cu=pd.read_csv(CU/'scoring/per_origin.csv')
    for dataset,origins in r['origins'].items():
        for origin in origins:
            base,key,mapping,location,eligible,p4,state=diag.outer_inputs(dataset,origin)
            if dataset=='main':
                case=next(x for x in r['main_cases'] if x['origin']==origin)
                hurdle=pd.concat([pd.read_parquet(p) for p in case['hurdle']],ignore_index=True).sort_values(key).reset_index(drop=True)
                pd.testing.assert_frame_equal(hurdle[diag.META],base[diag.META])
            else:
                item=next(x for x in r['external_hurdle_predictions'] if x['origin']==origin);hurdle=pd.read_parquet(item['path'])
                np.testing.assert_array_equal(hurdle[key],base[key])
            p=np.column_stack([p4,hurdle.prediction_log.to_numpy(dtype='float64')]);need(np.isfinite(p).all() and (p>=0).all(),'Bad expert predictions')
            y,native,observed,receipt=diag.labels(dataset,origin,base,key,mapping)
            # Restrict to observed outcomes before computing any per-row bounds.
            p=p[observed];y=y[observed];elig=eligible[observed];meta=mapping.loc[observed].reset_index(drop=True)
            need(np.isfinite(y).all(),'Missing observed labels')
            e,se,credit,loss,lo4,hi4,lo5,hi5=quantities(p,y)
            h=meta.horizon_hour.to_numpy();masks={'all':np.ones(len(y),bool),'eligible':elig,'fallback':~elig,'zero':y==0,'positive':y>0,'horizon1_7':h<168,'horizon8_28':(h>=168)&(h<672),'horizon29_62':h>=672}
            masks.update({f'meter{m}':meta.meter.eq(m).to_numpy() for m in sorted(meta.meter.unique())})
            old=old_main if dataset=='main' else old_cu;metric='rmsle' if dataset=='main' else 'rmsle_kw'
            for arm in ['equal4','hurdle','half_hurdle_equal4']:
                expected=float(old[(old.origin==origin)&(old.arm==arm)][metric].iloc[0]);got=float(np.sqrt(loss[arm].mean()))
                np.testing.assert_allclose(got,expected,rtol=1e-11,atol=1e-12);replays.append({'dataset':dataset,'origin':origin,'arm':arm,'rmsle':got})
            for label,mask in masks.items():
                if not mask.any():continue
                n=int(mask.sum());row={'dataset':dataset,'origin':origin,'stratum':label,'n':n}
                for arm,l in loss.items():row[arm+'_sse']=float(l[mask].sum());row[arm+'_rmsle']=float(np.sqrt(l[mask].mean()))
                row.update({'outside4_fraction':float(np.mean((y[mask]<lo4[mask])|(y[mask]>hi4[mask]))),'outside5_fraction':float(np.mean((y[mask]<lo5[mask])|(y[mask]>hi5[mask]))),
                  'all5_under_fraction':float(np.mean(y[mask]>hi5[mask])),'all5_over_fraction':float(np.mean(y[mask]<lo5[mask])),
                  'hurdle_strictly_beats_best4_fraction':float(np.mean(se[mask,4]<se[mask,:4].min(1))),
                  'hurdle_improves_oracle_bound_fraction':float(np.mean(loss['oracle_convex5'][mask]<loss['oracle_convex4'][mask])),
                  'new_target_bracket_fraction':float(np.mean(((y[mask]<lo4[mask])|(y[mask]>hi4[mask]))&(y[mask]>=lo5[mask])&(y[mask]<=hi5[mask]))),
                  'oracle_winner_tie_fraction':float(np.mean((se[mask]==se[mask].min(1)[:,None]).sum(1)>1))})
                rows.append(row)
                for j,expert in enumerate(EXPERTS):wins.append({'dataset':dataset,'origin':origin,'stratum':label,'expert':expert,'n':n,'tie_shared_winner_fraction':float(credit[mask,j].mean()),'rmsle':float(np.sqrt(se[mask,j].mean()))})
                if label in ['all','eligible','fallback','zero','positive']:
                    for j in range(4):
                        a=e[mask,j];b=e[mask,4];den=a.std()*b.std()
                        pairs.append({'dataset':dataset,'origin':origin,'stratum':label,'expert_a':EXPERTS[j],'expert_b':'hurdle','n':n,
                          'error_correlation':float(np.mean((a-a.mean())*(b-b.mean()))/den) if den else None,
                          'opposite_error_sign_fraction':float(np.mean(a*b<0)),'hurdle_lower_error_fraction':float(np.mean(b*b<a*a))})
            print('CAPACITY_AUDITED',dataset,origin,len(y),flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/'per_origin_capacity.csv',index=False)
    pd.DataFrame(wins).to_csv(out/'winner_credits.csv',index=False);pd.DataFrame(pairs).to_csv(out/'hurdle_error_pairs.csv',index=False)
    cols=[c for c in frame if c.endswith(('_rmsle','_fraction'))]
    avg=frame.groupby(['dataset','stratum'])[cols].mean().reset_index();avg.to_csv(out/'equal_origin_capacity.csv',index=False)
    verify(r['pins']);write(out/'completion.json',{'status':'PASS_SEVEN_ORIGIN_FIVE_EXPERT_CAPACITY_DIAGNOSTICS','release_sha256':digest,'control_replays':replays,'new_fits':0,'deployable_predictions_created':0,'oracle_not_deployable':True,'scope':r['scope'],'artifact_pins':{str(p):sha(p) for p in out.iterdir() if p.is_file()}})
    print(avg[avg.stratum=='all'].to_string(index=False),flush=True)
if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1);parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','run']);parser.add_argument('--sha256');args=parser.parse_args()
    if args.action=='freeze':freeze()
    else:main(args.sha256)
