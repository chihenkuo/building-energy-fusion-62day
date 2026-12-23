"""Independent scalar spot audit against original January-June projection."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='2'
import hashlib,json
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2);pa.set_io_thread_count(2)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=HERE/'run_v1'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()

def main():
    out=HERE/'independent_small_audit.json'
    assert not out.exists()
    s=pd.read_parquet(RUN/'cutoff_snapshots.parquet')
    p=pd.read_parquet(RUN/'pair_horizon_outcomes.parquet')
    selections=[]
    for cutoff,g in s.groupby('cutoff'):
        for state in ['zero','positive','unknown']:
            for reason in ['no_prior_observation','gap','observed_transition','unknown']:
                selections.append(g.loc[g.prior_state.eq(state)&g.left_censor_reason.eq(reason)].head(2))
        selections.append(g.loc[g.age_hours.gt(168)].head(2))
    selected=pd.concat(selections).drop_duplicates(['cutoff','building_id','meter']).reset_index(drop=True)
    ids=np.load(ROOT/'stage3/preparation/full_clean_train_row_ids.npy',allow_pickle=False)
    cache=ROOT/'data_cache/train_month01_06.parquet'
    raw=pd.read_parquet(cache,columns=['original_row_id','building_id','meter','timestamp','meter_reading'],
        filters=[('building_id','in',sorted(selected.building_id.unique().tolist()))])
    raw['clean']=raw.original_row_id.isin(ids)
    checked=0;outcome_checks=0
    for row in selected.itertuples(index=False):
        pair=raw.loc[raw.building_id.eq(row.building_id)&raw.meter.eq(row.meter)].sort_values('timestamp')
        history=pair.loc[pair.clean&pair.timestamp.lt(row.cutoff)]
        observed=list(history[['timestamp','meter_reading']].itertuples(index=False,name=None))
        assert len(observed)==row.history_n
        if not observed:
            assert row.prior_state=='unknown' and pd.isna(row.age_hours) and pd.isna(row.historical_zero_fraction)
        else:
            zero=sum(v==0 for t,v in observed)
            assert row.history_zero_count==zero and abs(row.historical_zero_fraction-zero/len(observed))<1e-15
            last_t,last_y=observed[-1]
            assert row.last_timestamp==last_t
            assert row.prior_state==('zero' if last_y==0 else 'positive')
            assert row.age_hours==(row.cutoff-last_t).total_seconds()/3600
            assert row.trailing_missing_hours==row.age_hours-1
            run=[observed[-1]]
            for old in reversed(observed[:-1]):
                current=run[-1]
                if current[0]-old[0]!=pd.Timedelta(hours=1) or (current[1]==0)!=(old[1]==0): break
                run.append(old)
            assert row.observed_run_hours==len(run)
            preceding=len(observed)-len(run)-1
            reason=('no_prior_observation' if preceding<0 else
                ('gap' if run[-1][0]-observed[preceding][0]!=pd.Timedelta(hours=1) else 'observed_transition'))
            assert row.left_censor_reason==reason
            assert row.left_censored_no_prior_observation==(reason=='no_prior_observation')
            assert row.left_censored_gap==(reason=='gap')
            assert row.right_censored_at_cutoff==(row.age_hours==1)
            assert row.right_censored_trailing_gap==(row.age_hours>1)
        for h,lo,hi in [('days_01_07',0,7),('days_08_30',7,30),('days_31_62',30,62)]:
            future=pair.loc[pair.timestamp.ge(row.cutoff+pd.Timedelta(days=lo))&pair.timestamp.lt(row.cutoff+pd.Timedelta(days=hi))]
            for view in ['clean','raw']:
                f=future.loc[future.clean] if view=='clean' else future
                saved=p.loc[p.cutoff.eq(row.cutoff)&p.building_id.eq(row.building_id)&p.meter.eq(row.meter)&p.horizon.eq(h)&p.outcome_view.eq(view)]
                assert len(saved)==1
                q=saved.iloc[0]
                assert q.future_n==len(f) and q.future_zero_n==int(f.meter_reading.eq(0).sum())
                assert (pd.isna(q.future_zero_fraction) if not len(f) else abs(q.future_zero_fraction-f.meter_reading.eq(0).mean())<1e-15)
                outcome_checks+=1
        checked+=1
    result=dict(status='passed',snapshot_scalar_checks=checked,pair_horizon_scope_scalar_checks=outcome_checks,
        raw_projected_rows_read=len(raw),source_cache=str(cache),forbidden_periods_read=False,
        checked_censor_states=sorted(selected.left_censor_reason.unique().tolist()),
        checked_prior_states=sorted(selected.prior_state.unique().tolist()),
        selected_keys=json.loads(selected[['cutoff','building_id','meter']].to_json(orient='records',date_format='iso')),
        source_sha256={str(x.relative_to(ROOT)):sha(x) for x in [Path(__file__),cache,RUN/'manifest.json',RUN/'cutoff_snapshots.parquet',RUN/'pair_horizon_outcomes.parquet',ROOT/'stage3/preparation/full_clean_train_row_ids.npy']})
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','snapshot_scalar_checks','pair_horizon_scope_scalar_checks','raw_projected_rows_read']}))

if __name__=='__main__':main()
