"""Replay completed three-origin hurdle aggregates and paired site intervals."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,hashlib,datetime
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;R=ROOT.parents[1]
NEW=ROOT.parent/'hurdle_replication_v1/scoring_v1';OLD=ROOT.parent/'matched_hurdle/scoring_v1'
HYBRID=R/'stage4_time_series/reliability_hybrid_v1/scoring_v1'
ORIGINS=['2016-06-01','2016-07-01','2016-08-01']
ARMS=['hurdle','reference','half_control','equal3_chronos','equal4']
pins={}
def fetch(p):
    pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text(encoding='utf-8')) if p.suffix=='.json' else pd.read_csv(p)
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-8)
summary=fetch(NEW/'summary.json');assert summary['status']=='COMPLETE_THREE_ORIGIN_HURDLE_DEVELOPMENT_COMPARISON'
old=fetch(OLD/'scoring_receipt.json');previous=fetch(HYBRID/'per_origin.csv')
rows=[];groups={};meter_rows=[]
for origin in ORIGINS:
    for arm in ARMS:
        if arm in ['hurdle','reference']:
            key='full_meter_lgb127_hurdle_aligned67' if arm=='hurdle' else 'full_meter_lgb_standard_clock_context_cap9999'
            path=(OLD/(key+'_pair_errors.csv') if origin=='2016-07-01' else NEW/f'{origin}_{arm}_groups.csv')
            expected=summary['results'][origin]['metrics'][arm]
            target_rmsle=expected['rmsle'];target_macro=expected['macro_building_meter_rmsle'];target_rows=expected['rows']
        else:
            path=HYBRID/'main'/f'{origin}_{arm}_groups.csv'
            e=previous.loc[previous.dataset.eq('main')&previous.origin.eq(origin)&previous.arm.eq(arm)].iloc[0]
            target_rmsle=e.rmsle;target_macro=e.macro_stream_rmsle;target_rows=e.rows
        g=fetch(path).sort_values(['building_id','meter','site_id']).reset_index(drop=True)
        assert not g.duplicated(['building_id','meter','site_id']).any()
        rms=float(np.sqrt(g.sse.sum()/g.n.sum()));macro=float(np.sqrt(g.sse/g.n).mean())
        close(rms,target_rmsle);close(macro,target_macro);assert g.n.sum()==target_rows
        if arm!='hurdle':pd.testing.assert_frame_equal(g[['building_id','meter','site_id','n']],groups[origin,'hurdle'][['building_id','meter','site_id','n']])
        groups[origin,arm]=g
        rows.append({'origin':origin,'arm':arm,'rows':int(g.n.sum()),'rmsle':rms,'macro_stream_rmsle':macro})
        for meter,gg in g.groupby('meter'):
            value=float(np.sqrt(gg.sse.sum()/gg.n.sum()))
            if arm in ['hurdle','reference']:close(value,expected['per_meter_rmsle'][str(meter)])
            meter_rows.append({'origin':origin,'arm':arm,'meter':meter,'rows':int(gg.n.sum()),'rmsle':value})
frame=pd.DataFrame(rows);means=frame.groupby('arm')[['rmsle','macro_stream_rmsle']].mean()
for arm in ['hurdle','reference']:close(means.loc[arm,'rmsle'],summary['equal_origin_rmsle'][arm])
close(100*(1-means.loc['hurdle','rmsle']/means.loc['reference','rmsle']),summary['equal_origin_gain_pct'])
strata=fetch(NEW/'strata.csv');jul=fetch(OLD/'strata.csv')
jul=jul[jul.system.isin(['full_meter_lgb127_hurdle_aligned67','full_meter_lgb_standard_clock_context_cap9999'])].copy()
jul['system']=jul.system.replace({'full_meter_lgb127_hurdle_aligned67':'hurdle','full_meter_lgb_standard_clock_context_cap9999':'reference'});jul['origin']='2016-07-01'
strata=pd.concat([strata,jul],ignore_index=True)
for (origin,arm),block in strata.groupby(['origin','system']):
    z=block.set_index('stratum');g=groups[origin,arm]
    for subset in [['zero','positive'],['meter_0','meter_1','meter_2','meter_3']]:
        close(z.loc[subset,'sse'].sum(),g.sse.sum());assert z.loc[subset,'rows'].sum()==g.n.sum()
    close(np.sqrt(z.sse/z.rows),z.rmsle)
stratum_contrasts=[]
for (origin,label),block in strata.groupby(['origin','stratum']):
    z=block.set_index('system');a=z.loc['reference'];b=z.loc['hurdle']
    assert a.rows==b.rows
    stratum_contrasts.append({'origin':origin,'stratum':label,'rows':int(a.rows),'reference_rmsle':a.rmsle,
                              'hurdle_rmsle':b.rmsle,'gain_percent':100*(1-b.rmsle/a.rmsle),'sse_reduction':a.sse-b.sse})
intervals=[];site_ids=sorted(set().union(*(g.site_id.unique() for g in groups.values())))
rng=np.random.default_rng(20261010);samples=rng.integers(0,len(site_ids),(2000,len(site_ids)))
for reference in ARMS[1:]:
    boot_a=[];boot_b=[]
    for origin in ORIGINS:
        a=groups[origin,reference].groupby('site_id')[['n','sse']].sum().reindex(site_ids,fill_value=0)
        b=groups[origin,'hurdle'].groupby('site_id')[['n','sse']].sum().reindex(site_ids,fill_value=0)
        pd.testing.assert_series_equal(a.n,b.n)
        denominator=a.n.to_numpy()[samples].sum(1);assert (denominator>0).all()
        boot_a.append(np.sqrt(a.sse.to_numpy()[samples].sum(1)/denominator))
        boot_b.append(np.sqrt(b.sse.to_numpy()[samples].sum(1)/denominator))
    gain=100*(1-np.mean(boot_b,axis=0)/np.mean(boot_a,axis=0))
    intervals.append({'reference':reference,'candidate':'hurdle',
        'gain_percent':100*(1-means.loc['hurdle','rmsle']/means.loc[reference,'rmsle']),
        'paired_site_ci_low':float(np.quantile(gain,.025)),'paired_site_ci_high':float(np.quantile(gain,.975)),
        'sites':len(site_ids),'replicates':2000,'same_site_weights_across_origins':True})
for name,df in [('per_origin',frame),('comparison',means.reset_index()),('per_meter',pd.DataFrame(meter_rows)),
                ('stratum_contrasts',pd.DataFrame(stratum_contrasts)),('paired_site_intervals',pd.DataFrame(intervals))]:
    assert not (ROOT/(name+'.csv')).exists();df.to_csv(ROOT/(name+'.csv'),index=False)
report={'status':'PASS_THREE_ORIGIN_HURDLE_AND_FIXED_ENSEMBLE_AGGREGATE_REPLAY',
        'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'equal_origin_metrics':means.reset_index().to_dict('records'),
        'paired_site_intervals':intervals,'aggregate_scores_replayed':15,'new_fits':0,'new_target_reads':0,
        'input_pins':pins,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'novelty_proven':False,'primary_promoted':False,'final_test_evaluated':False,
        'limitations':['Same reused development origins; July reused, not retrained.','Bootstrap conditions on fixed fits; overlapping origins use common site weights.',
                       'No correction for adaptive model search or multiple comparisons.','Two hurdle heads incur extra fitting; compute not equalized with single reference.',
                       'Hurdle mechanism is established prior art.','No fresh per-row prediction-to-label replay in this aggregate review.',
                       'External hurdle validation is still in progress.']}
with (ROOT/'summary.json').open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
print(means.to_string());print(pd.DataFrame(intervals).to_string(index=False))
print(pd.DataFrame(stratum_contrasts).query("stratum in ['zero','positive']").to_string(index=False))
