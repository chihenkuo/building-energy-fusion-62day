"""Exploratory error accounting against existing strict-prior history snapshots.

No fitting, routing, new predictions, or sealed-period access. The diagnostic
does not change the already fixed forward-validation primary.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
from pathlib import Path
import hashlib, json, datetime
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = 'full_meter_lgb_standard_clock_context_cap9999'
CANDIDATE = 'fixed_half_lgb_xgb_family_winners'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


def main():
    source = ROOT/'stage3/capacity_search_output_audit/audit_v1'
    ap = source/'audit.json'
    assert sha(ap) == '367355755fc75c4bb11f0648ef1264c3b5e55834aeba892e5a53b3006dc00488'
    audit = json.loads(ap.read_text(encoding='utf8'))
    ip = source/'input_snapshot.json'
    assert sha(ip) == audit['input_snapshot_sha256']
    pins = json.loads(ip.read_text(encoding='utf8'))
    pp = ROOT/'stage3/capacity_search/run_v1/dev_predictions.parquet'
    hp = ROOT/'stage3/cutoff_history_experiment/snapshots_v1/history_snapshots.parquet'
    assert sha(pp) == pins[str(pp.resolve())]
    assert sha(hp) == '39a6f0a19ae70929605ae99267eb0a978535c3ef1d2ec0e4acb890ae55b9b776'
    bound = {str(p):sha(p) for p in (ap,ip,pp,hp,Path(__file__))}
    cols = ['original_row_id','building_id','meter','timestamp','target_log',BASE,CANDIDATE]
    pred = pd.read_parquet(pp, columns=cols)
    assert len(pred)==3460272 and pred.original_row_id.is_unique
    assert pred.timestamp.ge('2016-07-01').all() and pred.timestamp.lt('2016-09-01').all()
    history = pd.read_parquet(hp, filters=[('origin_index','==',6)])
    assert history.origin_timestamp.eq(pd.Timestamp('2016-07-01')).all()
    assert not history.duplicated(['building_id','meter']).any()
    joined = pred.merge(history,on=['building_id','meter'],how='left',validate='many_to_one',indicator=True,sort=False)
    assert joined._merge.eq('both').all()
    np.testing.assert_array_equal(joined.original_row_id,pred.original_row_id)
    missing = joined.history_missing.eq(1).to_numpy()
    age = joined.history_age_hours.to_numpy()
    latest_zero = joined.history_latest_zero.to_numpy()
    assert np.isnan(age[missing]).all() and np.isnan(latest_zero[missing]).all()
    assert (age[~missing]>=1).all() and np.isin(latest_zero[~missing],[0,1]).all()
    duration = np.rint(np.expm1(joined.history_log1p_spell_hours.to_numpy()))
    censored = joined.history_spell_left_censored.eq(1).to_numpy()
    fresh = (~missing)&(age==1)
    state = np.full(len(joined),'unassigned',dtype=object)
    state[missing]='no_eligible_clean_history'
    state[(~missing)&(age>1)]='prior_observation_over_1h_old'
    state[fresh&(latest_zero==0)]='previous_hour_positive'
    z = fresh&(latest_zero==1)
    state[z&censored]='previous_hour_zero_left_censored_run'
    state[z&~censored&(duration<=24)]='previous_hour_zero_run_1_to_24h'
    state[z&~censored&(duration>24)&(duration<=168)]='previous_hour_zero_run_25_to_168h'
    state[z&~censored&(duration>168)]='previous_hour_zero_run_over_168h'
    assert not (state=='unassigned').any()
    y = joined.target_log.to_numpy(dtype=np.float64)
    zero = y==0
    hours = (joined.timestamp-pd.Timestamp('2016-07-01')).dt.total_seconds().to_numpy()/3600
    data = joined[['building_id','meter']].copy()
    data['pair']=data.building_id.astype('int64')*4+data.meter.astype('int64')
    data['prior_state']=state
    data['actual_state']=np.where(zero,'recorded_zero','recorded_positive')
    data['horizon']=np.where(hours<168,'days_01_07',np.where(hours<720,'days_08_30','days_31_62'))
    for label,name in [('baseline',BASE),('candidate',CANDIDATE)]:
        p=joined[name].to_numpy(dtype=np.float64)
        assert np.isfinite(p).all() and (p>=0).all()
        data[label+'_sse']=(p-y)**2
    rows=[]
    for grouping in [('prior_state','actual_state'),('prior_state','actual_state','horizon'),('prior_state','actual_state','meter')]:
        for keys,g in data.groupby(list(grouping),sort=True,observed=True):
            b=float(g.baseline_sse.sum());c=float(g.candidate_sse.sum());n=len(g)
            row=dict(zip(grouping,keys));row.update(partition='by_'+'_'.join(grouping),n=n,pairs=int(g.pair.nunique()),
                baseline_sse=b,candidate_sse=c,baseline_rmsle=float(np.sqrt(b/n)),candidate_rmsle=float(np.sqrt(c/n)),
                signed_sse_reduction=b-c)
            rows.append(row)
    summary=pd.DataFrame(rows)
    for _,g in summary.groupby('partition'):
        assert int(g.n.sum())==len(pred)
        for name in ('baseline','candidate'):
            assert np.isclose(g[name+'_sse'].sum(),data[name+'_sse'].sum(),rtol=1e-12)
    totals={k:float(data.loc[zero,k+'_sse'].sum()) for k in ('baseline','candidate')}
    summary['fraction_of_candidate_zero_sse']=np.where(summary.actual_state.eq('recorded_zero'),summary.candidate_sse/totals['candidate'],np.nan)
    pair=data.loc[zero].groupby(['building_id','meter','prior_state'],observed=True).agg(zero_rows=('pair','size'),baseline_sse=('baseline_sse','sum'),candidate_sse=('candidate_sse','sum')).reset_index()
    pair=pair.sort_values('candidate_sse',ascending=False)
    pair['fraction_of_candidate_zero_sse']=pair.candidate_sse/totals['candidate']
    assert zero.sum()==263106 and np.isclose(totals['candidate'],1838734.4459246572,rtol=1e-12)
    overall=summary.loc[summary.partition.eq('by_prior_state_actual_state')&summary.actual_state.eq('recorded_zero')].copy()
    result={'status':'PASS_EXPLORATORY_AUDITED_DEVELOPMENT_ZERO_HISTORY_ACCOUNTING',
        'created_at':datetime.datetime.now().astimezone().isoformat(),'source_sha256':bound,'rows':len(pred),'zero_rows':int(zero.sum()),
        'candidate_zero_sse':totals['candidate'],'zero_error_by_prior_state':overall.dropna(axis=1).to_dict('records'),
        'top10_pairs_fraction_of_zero_sse':float(pair.head(10).candidate_sse.sum()/totals['candidate']),
        'group_definition':'Strict July1 clean-history snapshots; previous-hour observations separated from stale/unknown. Zero-run bins use observed contiguous hours; left-censored runs separated, not treated as known complete durations.',
        'limitations':['Exploratory exposed-development analysis, not an independent hypothesis test.',
                       'Recorded zero is not a verified failure, shutdown or causal equipment state.',
                       'Previous-hour positive does not imply the first lifetime zero occurs in development.',
                       'No fitting, model routing, oracle correction, primary change or sealed-period reads.'],
        'model_fits':0,'predictions_modified':False,'frozen_forward_primary_changed':False}
    for path,h in bound.items():assert sha(path)==h
    out=ROOT/'stage3/zero_history_diagnostic_v1';out.mkdir(exist_ok=False)
    summary.to_csv(out/'strata.csv',index=False)
    pair.to_csv(out/'zero_error_by_pair.csv',index=False)
    (out/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','limitations')},ensure_ascii=False))


if __name__=='__main__':main()
