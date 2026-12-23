from pathlib import Path
import tempfile
import report as r
ROOT=Path(__file__).resolve().parent
def forbidden(*args,**kwargs):raise AssertionError('Unexpected target access during preflight')
r.load_score_targets=forbidden
try:r.preflight()
except ValueError as e:
    assert 'INCOMPLETE_CONDITION_' in str(e),str(e)
else:raise AssertionError('Native study unexpectedly complete; update guard check')
assert not (ROOT/'results').exists()
with tempfile.TemporaryDirectory() as td:
    td=Path(td)
    for j,o in enumerate(r.ORIGINS['main']):
        a=r.pd.DataFrame({'building_id':[1,2,3,4],'meter':[0]*4,'site_id':[1,2,3,4],'n':[10,20,30,40], 'sse':r.np.array([2.,8.,12.,25.])*(j+1)})
        b=a.copy();b['sse']*=.81
        a.to_csv(td/f'{o}_ref_groups.csv',index=False);b.to_csv(td/f'{o}_cand_groups.csv',index=False)
    v,_=r.contrast(td,'ref','cand');base,pred,ci=r.unpack('main',v)
    r.np.testing.assert_allclose([100*(1-pred/base),*ci],[10,10,10],atol=1e-10)
    v,_=r.contrast(td,'ref','ref');base,pred,ci=r.unpack('main',v)
    r.np.testing.assert_allclose([100*(1-pred/base),*ci],[0,0,0],atol=1e-10)
ref={};cand={}
for o in r.ORIGINS['external']:
    ts=r.pd.date_range(o,periods=62*24,freq='h')
    a=r.pd.DataFrame({'row_id':r.np.arange(len(ts)), 'timestamp_source':ts,'stream_id':'s1','floor':1,'load_type':'light',
        'actual_kw':1.,'log_squared_error':1.+r.np.arange(len(ts))%7})
    b=a.copy();b['log_squared_error']*=.81;ref[o]=a;cand[o]=b
v=r.paired_block_bootstrap(ref,cand);base,pred,ci=r.unpack('external',v)
r.np.testing.assert_allclose([100*(1-pred/base),*ci],[10,10,10],atol=1e-10)
bad={**cand};bad[r.ORIGINS['external'][0]]=bad[r.ORIGINS['external'][0]].iloc[1:].copy()
try:r.paired_block_bootstrap(ref,bad)
except ValueError:pass
else:raise AssertionError('Mismatched cohort accepted')
r.write(ROOT/'checks_v2.json',dict(status='PASS_COMPLETION_BARRIER_AND_PAIRED_METRIC_FIXTURES',
    main_scaled_error_gain_pct=10,main_identity_gain_pct=0,external_scaled_error_gain_pct=10,
    mismatched_external_cohort_rejected=True,incomplete_study_blocks_output=True,project_targets_read=False,
    source_pins={str(p):r.sha(p) for p in [ROOT/'report.py',Path(__file__),r.TS/'analyse_fixed_history_blends_v1.py',r.RESEARCH/'external_candidates/cu_bems/paired_block_bootstrap.py']}))
print('PASS_COMPLETION_BARRIER_AND_PAIRED_METRIC_FIXTURES')
