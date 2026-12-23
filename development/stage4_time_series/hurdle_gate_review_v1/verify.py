"""Review all completed five-expert score cells and matched contrast arithmetic."""
from pathlib import Path
from datetime import datetime
import json,hashlib
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent;TS=H.parent;R=TS/'hurdle_gate_v1';S=R/'scoring';pins={}
def pin(p):
    b=p.read_bytes();pins[str(p.resolve())]=hashlib.sha256(b).hexdigest();return b
def read(p):return json.loads(pin(p))
def csv(p):pin(p);return pd.read_csv(p)
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)

def run():
    assert not (H/'verification.json').exists();pin(Path(__file__))
    summary=read(S/'summary.json');release=read(R/'release.json');done=read(R/'prediction_completion.json')
    assert summary['status']=='COMPLETE105_FIVE_EXPERT_GATING_AND_CONTROL_SCORES'
    assert summary['all_predictions_before_scoring'] and not summary['final_test_read']
    assert done['fits']==63 and done['status']=='COMPLETE63_HURDLE_GATE_FITS_AND105_FORECASTS'
    assert summary['release_sha256']==done['release_sha256']==pins[str((R/'release.json').resolve())]
    f=csv(S/'per_origin.csv');means=csv(S/'comparison.csv');strata=csv(S/'strata.csv')
    assert len(f)==105 and not f.duplicated(['dataset','origin','arm']).any()
    assert len(means)==30 and not means.duplicated(['dataset','arm']).any()
    arms=set(f.arm);assert len(arms)==15
    expected={(ds,o,a) for ds,origins in release['origins'].items() for o in origins for a in arms}
    assert set(f[['dataset','origin','arm']].itertuples(index=False,name=None))==expected
    assert len(done['predictions'])==105 and {(x['dataset'],x['origin'],x['arm']) for x in done['predictions']}==expected
    assert f.groupby(['dataset','origin']).rows.nunique().eq(1).all()
    for name in ['rmsle','macro_stream_rmsle']:
        assert np.isfinite(f[name]).all() and f[name].ge(0).all()
        eq(f.groupby(['dataset','arm'])[name].mean().sort_index(),means.set_index(['dataset','arm']).sort_index()[name])
    groups_checked=0
    for x in f[f.dataset=='main'].itertuples(index=False):
        g=csv(S/'main'/f'{x.origin}_{x.arm}_groups.csv')
        assert not g.duplicated(['building_id','meter','site_id']).any() and g.n.gt(0).all()
        eq([g.n.sum(),g.sse.sum(),np.sqrt(g.sse.sum()/g.n.sum()),np.sqrt(g.sse/g.n).mean()],[x.rows,x.sse,x.rmsle,x.macro_stream_rmsle])
        q=strata[(strata.dataset=='main')&(strata.origin==x.origin)&(strata.arm==x.arm)].set_index('stratum')
        for labels in [['zero','positive'],['meter0','meter1','meter2','meter3'],['days1_7','days8_28','days29_62']]:
            eq([q.loc[labels,'rows'].sum(),q.loc[labels,'sse'].sum()],[x.rows,x.sse])
        groups_checked+=1
    old=csv(TS/'learned_hybrid_v3/gate_scoring_v1/per_origin.csv')
    controls=f[f.arm.isin(['equal3_chronos','equal4','conditional4'])].merge(old,on=['dataset','origin','arm'],validate='one_to_one',suffixes=('_new','_old'))
    assert len(controls)==21
    for name in ['rmsle','macro_stream_rmsle']:eq(controls[name+'_new'],controls[name+'_old'])
    for ds,root in [('main',TS.parent/'stage3/hurdle_ensemble_v1'),('external',TS.parent/'external_candidates/cu_bems/hurdle_ensemble_v1')]:
        old=csv(root/'scoring/per_origin.csv')
        for x in f[(f.dataset==ds)&f.arm.isin(['hurdle','half_hurdle_equal4'])].itertuples(index=False):
            q=old[(old.origin==x.origin)&(old.arm==x.arm)];assert len(q)==1
            eq([x.rmsle,x.macro_stream_rmsle],q.iloc[0][['rmsle','macro_building_meter_rmsle'] if ds=='main' else ['rmsle_kw','macro_stream_rmsle_kw']].to_numpy(dtype=float))
    indexed=means.set_index(['dataset','arm']);rows=[]
    for arm,refs in summary['comparisons'].items():
        for ref,byds in refs.items():
            for ds,v in byds.items():
                b=float(indexed.loc[(ds,ref),'rmsle']);p=float(indexed.loc[(ds,arm),'rmsle']);gain=100*(1-p/b)
                keys=['reference_equal_origin_rmsle','candidate_equal_origin_rmsle','pooled_gain_pct'] if ds=='main' else ['reference_primary','candidate_primary','relative_improvement_percent']
                eq([b,p,gain],[v[k] for k in keys])
                ci=v['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95'] if ds=='main' else v['relative_improvement_percent_ci95_percentile']
                z=f[(f.dataset==ds)&f.arm.isin([arm,ref])].pivot(index='origin',columns='arm',values='rmsle')
                rows.append(dict(dataset=ds,candidate=arm,reference=ref,gain_percent=gain,ci95_low=ci[0],ci95_high=ci[1],origins_improved=int((z[arm]<z[ref]).sum())))
    c=pd.DataFrame(rows);assert len(c)==118 and not c.duplicated(['dataset','candidate','reference']).any()
    c.to_csv(H/'checked118_contrasts.csv',index=False)
    result=dict(status='PASS105_SCORES_30_MEANS_45_GROUP_PARTITIONS_35_CONTROLS_118_CONTRAST_POINTS',
        checked_at=datetime.now().astimezone().isoformat(),source_pins=pins,bootstrap_independently_rerun=False,
        prediction_values_or_targets_read=False,model_fits_replayed=False,independent_final_test=False,
        limitations=['Matched new five-expert arms use equal5 fallback; older controls may have different fallback.',
                    'Exploratory development intervals do not adjust adaptive search or multiple comparisons.'])
    with (H/'verification.json').open('x',encoding='utf8') as out:json.dump(result,out,ensure_ascii=False,indent=2)
    print(result['status']);print(c[(c.candidate=='conditional5')&c.reference.isin(['generic5','equal5','half_hurdle_equal4','equal3_chronos'])].to_string(index=False))

if __name__=='__main__':run()
