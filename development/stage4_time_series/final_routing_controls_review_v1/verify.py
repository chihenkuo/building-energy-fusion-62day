"""Review saved development artifacts, without loading any target payload."""
from pathlib import Path
from datetime import datetime
import hashlib,json,os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent; TS=H.parent
pins={}
def pin(p):
    p=Path(p).resolve()
    if str(p) not in pins:
        with p.open('rb') as f:pins[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
    return pins[str(p)]
def read(p):pin(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):pin(p);return pd.read_csv(p)
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)
def contrast_rows(summary,means,per):
    output=[];idx=means.set_index(['dataset','arm'])
    for arm,refs in summary['comparisons'].items():
        if arm=='conditional4_vs_generic4':refs={'generic4':refs};arm='conditional4'
        for ref,by_ds in refs.items():
            for ds,r in by_ds.items():
                b=float(idx.loc[(ds,ref),'rmsle']);v=float(idx.loc[(ds,arm),'rmsle']);gain=100*(1-v/b)
                keys=('reference_equal_origin_rmsle','candidate_equal_origin_rmsle','pooled_gain_pct') if ds=='main' else ('reference_primary','candidate_primary','relative_improvement_percent')
                eq([b,v,gain],[r[k] for k in keys])
                ci=r['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95'] if ds=='main' else r['relative_improvement_percent_ci95_percentile']
                assert len(ci)==2 and np.isfinite(ci).all() and ci[0]<=ci[1]
                po=per[(per.dataset==ds)&per.arm.isin([arm,ref])].pivot(index='origin',columns='arm',values='rmsle')
                output.append(dict(dataset=ds,candidate=arm,reference=ref,candidate_rmsle=v,reference_rmsle=b,gain_percent=gain,exploratory_ci_low=ci[0],exploratory_ci_high=ci[1],origins=len(po),origins_improved=int((po[arm]<po[ref]).sum())))
    return output

def run(name,score_dir,n,nfits):
    root=TS/name;sc=root/score_dir;r=read(root/'release.json');done=read(root/'prediction_completion.json');s=read(sc/'summary.json')
    assert done['release_sha256']==s['release_sha256']==pin(root/'release.json')
    assert s['status'].startswith('COMPLETE') and not s['final_test_read'] and not s['primary_promoted']
    assert not done['outer_targets_read']
    expected={(ds,o,a) for ds,origins in r['origins'].items() for o in origins for a in r['arms']}
    assert len(expected)==len(done['predictions'])==n
    assert {(x['dataset'],x['origin'],x['arm']) for x in done['predictions']}==expected
    for item in done['predictions']:
        p=Path(item['path']);assert pin(p)==done['pins'][str(p.resolve())]
    # Audit training features, budget and temporal calibration for all new fits.
    fits=0
    for ds,origins in r['origins'].items():
        for o in origins:
            folder=root/'models'/f'{ds}_{o}'
            receipt=read(folder/('calibration_receipt.json' if name=='neural_gate_v1' else 'training_receipt.json'))
            assert receipt['outer_targets_read'] is False and len(receipt['cases'])==2
            assert sum(x['samples'] for x in receipt['cases'])==receipt['samples']
            for c,days in zip(receipt['cases'],[90,62]):
                start=pd.Timestamp(o)-pd.Timedelta(days=days)
                assert pd.Timestamp(c['inner_origin'])==start
                assert start<=pd.Timestamp(c['calibration_max_time'])<start+pd.Timedelta(hours=1488)<=pd.Timestamp(o)
            for arm in receipt['models']:
                if name=='neural_gate_v1':
                    model=read(folder/arm/'model.json');reload=read(folder/arm/'reload_check.json');curve=read(folder/arm/'curve.json')
                    assert model['spec']==r['spec'] and model['epochs_completed']==80 and not model['early_stopping']
                    assert model['outer_targets_read'] is False
                    assert [x['epoch'] for x in curve]==list(range(1,81))
                    assert all(np.isfinite(x['stochastic_training_loss']) for x in curve)
                    assert reload['status']=='PASS_EXACT_CPU_RELOAD_PREDICTION_AND_WEIGHTS'
                    removed={'coverage','phase_coverage','phase_noise','week_drift','zero_fraction'} if 'generic' in arm else set()
                    assert model['indices']==[i for i,x in enumerate(model['names']) if x not in removed]
                    pin(folder/arm/'model.pt')
                else:
                    model=read(folder/(arm+'.json'))
                    removed={'generic4':{'coverage','phase_coverage','phase_noise','week_drift','zero_fraction'},'no_support4':{'coverage','phase_coverage'},'no_stability4':{'phase_noise','week_drift'},'no_horizon4':{'horizon'},'no_zero4':{'zero_fraction'}}[arm]
                    assert model['selected_indices']==[i for i,x in enumerate(model['names']) if x not in removed]
                    assert model['experts']==4 and model['optimizer_success']
                    assert model['training_objective']<=model['initial_objective']+1e-8
                    assert model['regularization']==.001 and model['standardized_clip']==8
                    assert pin(receipt['anchor_path'])==receipt['anchor_sha256']
                assert model['samples']==receipt['samples'];fits+=1
    assert fits==nfits
    per=csv(sc/'per_origin.csv');means=csv(sc/'comparison.csv')
    assert len(per)==n and not per.duplicated(['dataset','origin','arm']).any()
    assert set(per[['dataset','origin','arm']].itertuples(index=False,name=None))==expected
    assert per.groupby(['dataset','origin']).rows.nunique().eq(1).all()
    for col in ['rmsle','macro_stream_rmsle']:
        eq(per.groupby(['dataset','arm'])[col].mean().sort_index(),means.set_index(['dataset','arm'])[col].sort_index())
    grouped=0
    for x in per[per.dataset=='main'].itertuples():
        g=csv(sc/'main'/f'{x.origin}_{x.arm}_groups.csv')
        assert not g.duplicated(['building_id','meter','site_id']).any()
        assert g.n.gt(0).all() and g.sse.ge(0).all() and np.isfinite(g.sse).all()
        eq(g.n.sum(),x.rows);eq(g.sse.sum(),x.sse);eq(np.sqrt(g.sse.sum()/g.n.sum()),x.rmsle);eq(np.sqrt(g.sse/g.n).mean(),x.macro_stream_rmsle);grouped+=1
    st=csv(sc/'strata.csv');partitions=0
    for (ds,o,arm),group in st[st.stratum.isin(['zero','positive'])].groupby(['dataset','origin','arm']):
        assert set(group.stratum)=={'zero','positive'}
        p=per[(per.dataset==ds)&(per.origin==o)&(per.arm==arm)].iloc[0]
        eq(group.rows.sum(),p.rows);eq(np.sqrt(group.sse.sum()/group.rows.sum()),p.rmsle);partitions+=1
    contrasts=contrast_rows(s,means,per)
    # Reconcile reused control metrics with the already reviewed parent files.
    old=csv(TS/'learned_hybrid_v3/gate_scoring_v1/per_origin.csv');replayed=0
    for x in per.itertuples():
        if x.arm not in set(old.arm):continue
        p=old[(old.dataset==x.dataset)&(old.origin==x.origin)&(old.arm==x.arm)]
        assert len(p)==1
        eq([x.rmsle,x.macro_stream_rmsle],p.iloc[0][['rmsle','macro_stream_rmsle']].to_numpy(dtype=float));replayed+=1
    pd.DataFrame(contrasts).to_csv(H/(name+'_contrasts.csv'),index=False)
    means.to_csv(H/(name+'_means.csv'),index=False)
    return dict(experiment=name,prediction_hashes_checked=n,model_fits_checked=fits,score_cells=n,group_reports=grouped,stratum_partitions=partitions,parent_control_scores_reconciled=replayed,contrast_points=len(contrasts))

if __name__=='__main__':
    assert not (H/'verification.json').exists()
    pin(__file__)
    reports=[run('neural_gate_v1','scoring',70,28),run('matched_four_expert_v1','gate_scoring_v1',56,35)]
    result=dict(status='PASS126_PREDICTION_HASHES_63_FITS_SCORE_ARITHMETIC_AND_CONTRAST_POINTS',checked_at=datetime.now().astimezone().isoformat(),reports=reports,source_pins=pins,raw_target_prediction_replay=False,bootstrap_independently_rerun=False,final_target_payload_read=False,independent_final_validation=False,limitations=['Development comparisons with overlapping origins and adaptive model search.','Saved confidence intervals checked for identity and finite ordering, not independently resampled.','Neural comparisons use one fixed seed and budget; no convergence or model-family superiority claim.'])
    with (H/'verification.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='source_pins'},ensure_ascii=False))
