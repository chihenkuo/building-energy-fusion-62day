"""Independent aggregate reconciliation and comparison with the old sample."""
from protocol import *
import numpy as np,pandas as pd
def main():
    results=H/'results';s=read(results/'summary.json');verify(s['pins']);verify(read(H/'release.json')['pins'])
    need(s['status']=='COMPLETE_FULL_62_DAY_FROZEN_CHECKPOINT_DEVELOPMENT_EVALUATION','Incomplete score')
    per=pd.read_csv(results/'per_meter_strata.csv');pool=pd.read_csv(results/'pooled_strata.csv')
    stream=pd.read_csv(results/'stream_errors.csv');site=pd.read_csv(results/'site_errors.csv');overall=pd.read_csv(results/'overall.csv')
    old_path=NF/'tabm_hurdle_review_v1/comparison.csv';old=pd.read_csv(old_path)
    receipt=read(H/'prepared/completion.json');expected_rows=sum(x['rows'] for x in receipt['records'])
    need(expected_rows==s['rows'],'Wrong full cohort size')
    for arm in ARMS:
        original=old[(old.arm==arm)&(old.stratum=='all')].iloc[0]
        recovered=pool[(pool.arm==arm)&(pool.stratum=='old_sample')].iloc[0]
        need(int(recovered.n)==int(original.n)==8192,'Wrong nested sample size')
        np.testing.assert_allclose(recovered.sse,original.sse,rtol=2e-6,atol=1e-6)
        actual=overall[overall.arm==arm].iloc[0];r=stream[stream.arm==arm];q=site[site.arm==arm]
        need(int(r.n.sum())==int(q.n.sum())==expected_rows,'Wrong stream/site totals')
        np.testing.assert_allclose([r.sse.sum(),q.sse.sum()],actual.sse,rtol=1e-12)
        np.testing.assert_allclose(np.sqrt(r.sse/r.n).mean(),actual.macro_stream_rmsle,rtol=1e-12)
    check=per.groupby(['arm','stratum'])[['n','sse']].sum().sort_index();reported=pool.set_index(['arm','stratum']).sort_index()
    np.testing.assert_array_equal(check.n,reported.n);np.testing.assert_allclose(check.sse,reported.sse,rtol=1e-12)
    # Changing from2048 rows per meter to all rows changes the pooled meter mix.
    # Retain a balanced-meter sensitivity alongside the main observation-pooled metric.
    balanced=per[per.stratum=='all'].copy();balanced['mse']=balanced.sse/balanced.n
    balanced=balanced.groupby('arm').mse.mean().pow(.5).rename('equal_meter_root_mean_mse').reset_index()
    ref=float(balanced.loc[balanced.arm=='lgb_all','equal_meter_root_mean_mse'].iloc[0])
    balanced['gain_pct_vs_lgb']=100*(1-balanced.equal_meter_root_mean_mse/ref)
    balanced.to_csv(results/'equal_meter_sensitivity.csv',index=False)
    write(results/'validation.json',{'status':'PASS_ALL_ROWS_AND_NESTED8192_SCORE_RECONCILIATION','rows':expected_rows,'arms':len(ARMS),'old_sample_score_recovered':True,'site_stream_meter_sse_reconciled':True,'old_sample_reference_sha256':sha(old_path),'summary_sha256':sha(results/'summary.json'),'balanced_meter_sha256':sha(results/'equal_meter_sensitivity.csv'),'interpretation':'The8192-row screen was balanced across meter classes; full-row pooled RMSLE has the empirical meter mixture. Do not attribute a change between those pooled scores solely to better or worse generalization. Both matched full-row comparisons and equal-meter sensitivity are reported.','new_target_reads':False,'new_fits':0})
    print('PASS_ALL_ROWS_AND_NESTED8192_SCORE_RECONCILIATION')
if __name__=='__main__':main()
