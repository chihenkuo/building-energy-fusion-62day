"""Independent summary arithmetic review; never reads predictions or target stores."""
from pathlib import Path
from datetime import datetime
import json, hashlib
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent
R=H.parent/'learned_hybrid_v3'
S=R/'gate_scoring_v1'
pins={}
def pin(p):
    raw=p.read_bytes();pins[str(p.resolve())]=hashlib.sha256(raw).hexdigest();return raw
def read(p):return json.loads(pin(p))
def csv(p):pin(p);return pd.read_csv(p)
def equal(a,b):np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)

def run():
    assert not (H/'verification.json').exists(), 'Completed review already exists'
    pin(Path(__file__))
    summary=read(S/'summary.json')
    assert summary['status']=='COMPLETE84_NESTED_LEARNED_MIXTURE_COMPARISON'
    assert summary['all84_forecasts_before_new_scoring'] and not summary['final_test_read']
    release=read(R/'gate_release_v1.json')
    assert pins[str((R/'gate_release_v1.json').resolve())]==summary['release_sha256']
    done=read(R/'gate_prediction_completion_v1.json')
    assert done['status']=='COMPLETE84_LEARNED_MIXTURE_FORECASTS' and done['gate_model_fits']==63
    expected={(ds,o,a) for ds,origins in release['origins'].items() for o in origins for a in release['arms']}
    assert len(expected)==84
    assert len(done['predictions'])==84
    assert {(x['dataset'],x['origin'],x['arm']) for x in done['predictions']}==expected
    model_records=[]
    removal={'generic3':{'coverage','phase_coverage','phase_noise','week_drift','zero_fraction'},
             'no_support3':{'coverage','phase_coverage'},'no_stability3':{'phase_noise','week_drift'},
             'no_horizon3':{'horizon'},'no_zero3':{'zero_fraction'}}
    for ds,origins in release['origins'].items():
        for origin in origins:
            root=R/'gate_models'/f'{ds}_{origin}'
            receipt=read(root/'training_receipt.json')
            assert receipt['outer_targets_read'] is False
            assert set(receipt['models'])==set(release['arms'][3:]) and len(receipt['models'])==9
            equal(receipt['weight_sum'],1)
            assert sum(c['samples'] for c in receipt['cases'])==receipt['samples']
            assert len(receipt['cases'])==2
            for case,days in zip(receipt['cases'],[90,62]):
                start=pd.Timestamp(origin)-pd.Timedelta(days=days)
                assert pd.Timestamp(case['inner_origin'])==start
                assert start<=pd.Timestamp(case['calibration_max_time'])<start+pd.Timedelta(hours=1488)<=pd.Timestamp(origin)
                assert 0<case['samples']<=case['available_rows']
            for arm in receipt['models']:
                model=read(root/(arm+'.json'))
                assert model['optimizer_success'] is True and model['samples']==receipt['samples']
                k=4 if arm.endswith('4') else 3
                if arm.startswith('global'):
                    w=np.asarray(model['weights']);assert w.shape==(k,) and np.isfinite(w).all() and w.min()>=-1e-12
                    equal(w.sum(),1)
                    assert np.isfinite(model['train_mse']) and model['train_mse']>=0
                else:
                    names=model['names'];selected=model['selected_indices']
                    expected_names={'mean','std','horizon','coverage','phase_coverage','phase_noise','week_drift','zero_fraction'}|{f'expert{i}' for i in range(k)}
                    assert len(names)==len(expected_names) and set(names)==expected_names
                    assert selected==[i for i,n in enumerate(names) if n not in removal.get(arm,set())]
                    assert model['standardized_clip']==8 and model['regularization']==.001
                    assert model['iterations']<=250 and model['training_objective']<=model['initial_objective']+1e-8
                    for key in ['mean','std','beta','prior']:assert np.isfinite(np.asarray(model[key])).all()
                    assert np.asarray(model['beta']).shape==(len(selected)+1,k-1)
                    assert len(model['mean'])==len(selected)==len(model['std']) and min(model['std'])>=1e-5
                    expected_prior=np.maximum(read(root/f'global{k}.json')['weights'],.001);expected_prior/=expected_prior.sum()
                    equal(model['prior'],expected_prior)
                model_records.append(dict(dataset=ds,origin=origin,arm=arm,iterations=model['iterations'],samples=model['samples']))
    assert len(model_records)==63
    per=csv(S/'per_origin.csv');means=csv(S/'comparison.csv')
    assert len(per)==84 and set(per[['dataset','origin','arm']].itertuples(index=False,name=None))==expected
    assert not per.duplicated(['dataset','origin','arm']).any()
    assert len(means)==24 and not means.duplicated(['dataset','arm']).any()
    assert set(means[['dataset','arm']].itertuples(index=False,name=None))=={(ds,a) for ds,_,a in expected}
    assert per.groupby(['dataset','origin']).rows.nunique().eq(1).all()
    for name in ['rmsle','macro_stream_rmsle']:
        assert np.isfinite(per[name]).all() and per[name].ge(0).all()
        calc=per.groupby(['dataset','arm'])[name].mean().sort_index()
        equal(calc.to_numpy(),means.set_index(['dataset','arm']).sort_index()[name].to_numpy())
    checked=0
    for x in per.loc[per.dataset=='main'].itertuples(index=False):
        g=csv(S/'main'/f'{x.origin}_{x.arm}_groups.csv')
        assert not g.duplicated(['building_id','meter','site_id']).any()
        assert g.n.gt(0).all() and g.sse.ge(0).all() and np.isfinite(g.sse).all()
        assert g.n.sum()==x.rows
        equal(g.sse.sum(),x.sse)
        equal(np.sqrt(g.sse.sum()/g.n.sum()),x.rmsle)
        equal(np.sqrt(g.sse/g.n).mean(),x.macro_stream_rmsle)
        checked+=1
    contrasts=[]
    indexed=means.set_index(['dataset','arm'])
    for arm,refs in summary['comparisons'].items():
        for ref,by_ds in refs.items():
            for ds,result in by_ds.items():
                b=float(indexed.loc[(ds,ref),'rmsle']);p=float(indexed.loc[(ds,arm),'rmsle']);gain=100*(1-p/b)
                keys=('reference_equal_origin_rmsle','candidate_equal_origin_rmsle','pooled_gain_pct') if ds=='main' else ('reference_primary','candidate_primary','relative_improvement_percent')
                equal([b,p,gain],[result[k] for k in keys])
                ci=result['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95'] if ds=='main' else result['relative_improvement_percent_ci95_percentile']
                assert len(ci)==2 and np.isfinite(ci).all() and ci[0]<=ci[1]
                rows=per.loc[(per.dataset==ds)&per.arm.isin([arm,ref])].pivot(index='origin',columns='arm',values='rmsle')
                contrasts.append(dict(dataset=ds,candidate=arm,reference=ref,reference_rmsle=b,candidate_rmsle=p,
                    gain_percent=gain,exploratory_ci_low=ci[0],exploratory_ci_high=ci[1],origins_improved=int((rows[arm]<rows[ref]).sum()),origins=len(rows)))
    result=dict(status='PASS_CORE84_ROSTER_24_MEANS_36_GROUP_ARITHMETIC_AND_CONTRAST_POINTS',
      checked_at=datetime.now().astimezone().isoformat(),per_origin_scores=84,mean_scores=24,main_group_reports=checked,
      contrasts_checked=len(contrasts),source_pins=pins,bootstrap_independently_rerun=False,
      fitted_models_checked=model_records,
      prediction_hashes_independently_rechecked=False,target_payload_read=False,independent_final_validation=False,
      limitations=['Development outcomes; intervals conditional on saved models and unadjusted for adaptive search.',
                  'Three-expert descriptor controls are matched within LGB plus weekly plus Chronos2; generic four-expert controls remain separate.',
                  'This review checks saved summary arithmetic, not a target/prediction replay.'])
    assert checked==36
    H.mkdir(exist_ok=True)
    pd.DataFrame(contrasts).to_csv(H/'checked_contrasts.csv',index=False)
    with (H/'verification.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='source_pins'},ensure_ascii=False))
    print(means[['dataset','arm','rmsle']].to_string(index=False))

if __name__=='__main__':run()
