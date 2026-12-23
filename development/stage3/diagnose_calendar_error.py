"""Post-hoc descriptive calendar diagnostics on completed baselines only."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='2'
import json, hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2);pa.set_io_thread_count(2)
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(8*1024*1024),b''):h.update(c)
    return h.hexdigest()
def main():
    out=ROOT/'stage3/calendar_error_diagnostic_v1';out.mkdir(exist_ok=False)
    base=ROOT/'stage3/full_data_v1/dev_predictions.parquet'
    naive=ROOT/'stage3/naive_baselines/run_v1/predictions_without_targets.parquet'
    sources={str(p):sha(p) for p in [Path(__file__),base,naive]}
    (out/'freeze.json').write_text(json.dumps({'source_sha256':sources,'scope':'Post-hoc descriptive localization; no fit, no candidate-history outcomes, no causal/holiday-effect claim.'},indent=2),encoding='utf-8')
    d=pd.read_parquet(base).sort_values('original_row_id').reset_index(drop=True)
    n=pd.read_parquet(naive).sort_values('original_row_id').reset_index(drop=True)
    meta=['original_row_id','building_id','meter','site_id','timestamp']
    assert len(d)==3460272 and d[meta].equals(n[meta])
    assert d.original_row_id.is_unique and d.timestamp.ge('2016-07-01').all() and d.timestamp.lt('2016-09-01').all()
    names=['full_meter_lgb_native','full_meter_lgb_standard_clock_context','weekly_profile_28d']
    d[names[-1]]=n[names[-1]]
    d['date']=d.timestamp.dt.strftime('%Y-%m-%d')
    d['period']=np.where(d.timestamp.lt('2016-07-08'),'days01_07','days08_62')
    d['zero']=d.target_log.eq(0).astype('int8')
    rows=[];details=[];summary=[]
    for model in names:
        err=d[model].to_numpy(dtype='float64')-d.target_log.to_numpy(dtype='float64')
        tmp=d[['building_id','meter','site_id','date','period','zero']].copy()
        tmp['sse']=err**2;tmp['signed_error_log']=err
        tmp['zero_sse']=np.where(tmp.zero==1,tmp.sse,0.)
        for grouping,collector in [(['date'],rows),(['period','site_id','meter'],details)]:
            g=tmp.groupby(grouping,observed=True).agg(rows=('sse','size'),sse=('sse','sum'),zero_rows=('zero','sum'),zero_sse=('zero_sse','sum'),signed_error_sum=('signed_error_log','sum')).reset_index()
            g['rmsle']=np.sqrt(g.sse/g.rows);g['zero_fraction']=g.zero_rows/g.rows
            g['mean_signed_error_log']=g.signed_error_sum/g.rows;g.insert(0,'model',model)
            assert int(g.rows.sum())==len(d)
            np.testing.assert_allclose(g.sse.sum(),tmp.sse.sum(),rtol=1e-12)
            collector.append(g)
        g=tmp.groupby('period').agg(rows=('sse','size'),sse=('sse','sum'),zero_rows=('zero','sum'),zero_sse=('zero_sse','sum')).reset_index()
        g['rmsle']=np.sqrt(g.sse/g.rows);g['sse_share']=g.sse/g.sse.sum();g['zero_sse_fraction']=g.zero_sse/g.sse
        g.insert(0,'model',model);summary.extend(g.to_dict('records'))
    daily=pd.concat(rows,ignore_index=True);site=pd.concat(details,ignore_index=True)
    daily.to_csv(out/'daily.csv',index=False);site.to_csv(out/'period_site_meter.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'period_summary.csv',index=False)
    top=site.query("model=='full_meter_lgb_standard_clock_context' and period=='days01_07'").sort_values('sse',ascending=False)
    top['share_of_first_week_sse']=top.sse/top.sse.sum()
    top.to_csv(out/'clock_first_week_site_meter_rank.csv',index=False)
    for p,h in sources.items():assert sha(Path(p))==h
    result={'status':'PASS','scope':'Post-hoc development localization; correlations only; firstweek versus later changes both horizon and calendar/cohort conditions.',
        'period_summary':summary,'clock_top_first_week_contributors':top.head(8).to_dict('records'),
        'calendar_dates_not_physical_labels':'A public holiday/date coincidence would not prove a holiday effect, sensor failure or shutdown without controls/independent labels.',
        'no_new_model_fitted':True,'candidate_history_predictions_read':False,'source_sha256':sources}
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'period_summary':summary,'top3':top.head(3).to_dict('records')}))
if __name__=='__main__':main()
