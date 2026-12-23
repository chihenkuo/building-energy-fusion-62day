"""Exploratory prior-zero-rate follow-up; no predictor changes or fitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyse_zero_history import ROOT, CANDIDATE, sha


def main():
    out=ROOT/'stage3/zero_history_diagnostic_v1'
    original=json.loads((out/'analysis.json').read_text(encoding='utf8'))
    for path,h in original['source_sha256'].items():assert sha(path)==h
    pp=ROOT/'stage3/capacity_search/run_v1/dev_predictions.parquet'
    hp=ROOT/'stage3/cutoff_history_experiment/snapshots_v1/history_snapshots.parquet'
    h=pd.read_parquet(hp,filters=[('origin_index','==',6)])
    assert h.origin_timestamp.eq(pd.Timestamp('2016-07-01')).all()
    h=h.loc[h.history_missing.eq(0)&h.history_age_hours.eq(1)&h.history_latest_zero.eq(0)]
    p=pd.read_parquet(pp,columns=['building_id','meter','target_log',CANDIDATE])
    x=p.merge(h,on=['building_id','meter'],how='inner',validate='many_to_one')
    y=x.target_log.to_numpy(dtype=np.float64);zero=y==0
    sse=(x[CANDIDATE].to_numpy(dtype=np.float64)-y)**2
    assert int(zero.sum())==94324 and np.isclose(sse[zero].sum(),1686878.2961037974,rtol=1e-12)
    rows=[]
    for days in (7,30,90):
        fraction=x[f'history_zero_fraction_{days}d'].to_numpy()
        count=np.rint(np.expm1(x[f'history_log1p_count_{days}d'].to_numpy()))
        assert (count>0).all() and np.isfinite(fraction).all() and ((fraction>=0)&(fraction<=1)).all()
        bins=np.select([fraction==0,(fraction>0)&(fraction<=.1),(fraction>.1)&(fraction<=.5),fraction>.5],
                       ['no_observed_zero','above_0_to_10pct','above_10_to_50pct','above_50pct'],default='invalid')
        assert not (bins=='invalid').any()
        for label in sorted(set(bins)):
            take=bins==label;z=take&zero
            rows.append({'history_days':days,'prior_zero_rate':label,'all_eval_rows':int(take.sum()),
                         'pairs':len(x.loc[take,['building_id','meter']].drop_duplicates()),
                         'zero_rows':int(z.sum()),'observed_zero_fraction':float(z.sum()/take.sum()),
                         'candidate_zero_sse':float(sse[z].sum()),'candidate_all_sse':float(sse[take].sum()),
                         'fraction_of_all_candidate_zero_sse':float(sse[z].sum()/original['candidate_zero_sse']),
                         'fraction_of_positive_boundary_zero_sse':float(sse[z].sum()/sse[zero].sum())})
    frame=pd.DataFrame(rows)
    for _,g in frame.groupby('history_days'):
        assert g.all_eval_rows.sum()==len(x) and g.zero_rows.sum()==94324
        assert np.isclose(g.candidate_zero_sse.sum(),sse[zero].sum(),rtol=1e-12)
    result={'status':'PASS_EXPLORATORY_PRIOR_ZERO_RATE_ACCOUNTING','source_analysis_sha256':sha(out/'analysis.json'),
            'source_script_sha256':sha(Path(__file__)),'positive_boundary_eval_rows':len(x),'tables':rows,
            'limitations':['No observed prior zero is conditional on available clean historical observations, not proof of absence during missing hours.',
                           'Prior zero frequency is descriptive; schedule, weather and fault causes are not identified.',
                           'Follow-up was motivated by the exposed development diagnostic; not a prespecified independent test.',
                           'No model fits, performance routing or change to frozen forward candidates.']}
    for path,h in original['source_sha256'].items():assert sha(path)==h
    frame.to_csv(out/'prior_zero_rate.csv',index=False)
    with (out/'prior_zero_rate.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result))


if __name__=='__main__':main()
