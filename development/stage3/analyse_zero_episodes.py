"""Retrospective development zero-episode accounting, never prediction features."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
from datetime import datetime
import hashlib,json
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2);pa.set_io_thread_count(2)

ROOT=Path(__file__).resolve().parents[1]
BASE='full_meter_lgb_standard_clock_context_cap9999'
CANDIDATE='fixed_half_lgb_xgb_family_winners'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def label_episodes(frame):
    q=frame.sort_values(['building_id','meter','timestamp']).reset_index(drop=True).copy()
    assert not q.duplicated(['building_id','meter','timestamp']).any()
    z=q.target_log.eq(0).to_numpy()
    pair=(q.building_id.astype('int64')*4+q.meter.astype('int64')).to_numpy()
    hour=q.timestamp.to_numpy(dtype='datetime64[h]').astype('int64')
    assert np.array_equal(q.timestamp.to_numpy(dtype='datetime64[ns]'),q.timestamp.to_numpy(dtype='datetime64[h]').astype('datetime64[ns]'))
    previous=np.zeros(len(q),bool)
    previous[1:]=(pair[1:]==pair[:-1])&(hour[1:]-hour[:-1]==1)
    following=np.zeros(len(q),bool);following[:-1]=previous[1:]
    oldzero=np.r_[False,z[:-1]];nextzero=np.r_[z[1:],False]
    starts=z&(~previous|~oldzero)
    ends=z&(~following|~nextzero)
    group=np.cumsum(starts)
    q['zero_episode_id']=group
    q['episode_start']=starts;q['episode_end']=ends
    q['left_censored']=starts&~previous
    q['right_censored']=ends&~following
    return q.loc[z].copy()

def boundary_check():
    # A two-hour complete spell; a gap breaks two censored spells; a new pair
    # cannot establish either endpoint of a prior pair's zero spell.
    q=pd.DataFrame({'building_id':[0]*8+[1]*2,'meter':[0]*10,
        'timestamp':pd.to_datetime(['2016-07-01 00:00','2016-07-01 01:00','2016-07-01 02:00','2016-07-01 03:00','2016-07-01 05:00','2016-07-01 07:00','2016-07-01 08:00','2016-07-01 09:00','2016-07-01 08:00','2016-07-01 09:00']),
        'target_log':[1,0,0,1,0,0,0,1,0,0]})
    z=label_episodes(q.sample(frac=1,random_state=4))
    observed=[]
    for _,g in z.groupby('zero_episode_id'):
        observed.append((len(g),bool(g.left_censored.any()),bool(g.right_censored.any())))
    assert observed==[(2,False,False),(1,True,True),(2,True,False),(2,True,True)],observed

def main():
    boundary_check()
    audit_dir=ROOT/'stage3/capacity_search_output_audit/audit_v1'
    ap=audit_dir/'audit.json';ip=audit_dir/'input_snapshot.json'
    assert sha(ap)=='367355755fc75c4bb11f0648ef1264c3b5e55834aeba892e5a53b3006dc00488'
    audit=json.loads(ap.read_text(encoding='utf8'));assert sha(ip)==audit['input_snapshot_sha256']
    pins=json.loads(ip.read_text(encoding='utf8'))
    pp=ROOT/'stage3/capacity_search/run_v1/dev_predictions.parquet'
    assert sha(pp)==pins[str(pp.resolve())]
    paths=[ap,ip,pp,Path(__file__)];bound={str(p):sha(p) for p in paths}
    q=pd.read_parquet(pp,columns=['original_row_id','building_id','meter','timestamp','target_log',BASE,CANDIDATE])
    assert len(q)==3460272 and q.original_row_id.is_unique
    assert q.timestamp.ge('2016-07-01').all() and q.timestamp.lt('2016-09-01').all()
    zero=label_episodes(q)
    assert len(zero)==263106
    for tag,column in [('baseline',BASE),('candidate',CANDIDATE)]:
        p=zero[column].to_numpy(dtype='float64');assert np.isfinite(p).all() and (p>=0).all()
        zero[tag+'_sse']=p*p
    episodes=zero.groupby('zero_episode_id',sort=True).agg(
        building_id=('building_id','first'),meter=('meter','first'),
        first_observed_zero=('timestamp','min'),last_observed_zero=('timestamp','max'),
        observed_hours=('timestamp','size'),left_censored=('left_censored','max'),right_censored=('right_censored','max'),
        start_markers=('episode_start','sum'),end_markers=('episode_end','sum'),
        baseline_sse=('baseline_sse','sum'),candidate_sse=('candidate_sse','sum')).reset_index()
    assert episodes.start_markers.eq(1).all() and episodes.end_markers.eq(1).all()
    np.testing.assert_array_equal((episodes.last_observed_zero-episodes.first_observed_zero).dt.total_seconds()/3600+1,episodes.observed_hours)
    episodes['length_bin']=pd.cut(episodes.observed_hours,bins=[0,6,24,168,720,np.inf],labels=['1_to_6h','7_to_24h','25_to_168h','169_to_720h','over_720h'])
    episodes['endpoints']=np.select([episodes.left_censored&episodes.right_censored,episodes.left_censored,episodes.right_censored],['both_censored','left_censored','right_censored'],default='both_bounded_by_positive')
    episodes['signed_sse_reduction']=episodes.baseline_sse-episodes.candidate_sse
    total=float(episodes.candidate_sse.sum())
    assert np.isclose(total,1838734.4459246572,rtol=1e-12)
    rows=[]
    for keys in [('length_bin',),('endpoints',),('length_bin','endpoints'),('meter','length_bin')]:
        for vals,g in episodes.groupby(list(keys),observed=True,sort=True):
            if not isinstance(vals,tuple):vals=(vals,)
            b=float(g.baseline_sse.sum());c=float(g.candidate_sse.sum());n=int(g.observed_hours.sum())
            rows.append(dict(partition='by_'+'_'.join(keys),**dict(zip(keys,vals)),episodes=len(g),zero_rows=n,
                baseline_sse=b,candidate_sse=c,baseline_rmsle=float(np.sqrt(b/n)),candidate_rmsle=float(np.sqrt(c/n)),
                candidate_zero_sse_fraction=c/total,signed_sse_reduction=b-c))
    summary=pd.DataFrame(rows)
    for _,g in summary.groupby('partition'):
        assert g.zero_rows.sum()==263106 and g.episodes.sum()==len(episodes)
        assert np.isclose(g.candidate_sse.sum(),total,rtol=1e-12)
    result={'status':'PASS_RETROSPECTIVE_DEVELOPMENT_ZERO_EPISODE_ACCOUNTING','created_at':datetime.now().astimezone().isoformat(),
        'source_sha256':bound,'synthetic_boundary_check_passed':True,'development_rows':len(q),'zero_rows':len(zero),
        'observed_zero_episodes':len(episodes),'candidate_zero_sse':total,
        'duration_summary':summary.loc[summary.partition.eq('by_length_bin')].dropna(axis=1).to_dict('records'),
        'endpoint_summary':summary.loc[summary.partition.eq('by_endpoints')].dropna(axis=1).to_dict('records'),
        'complete_episode_count':int(episodes.endpoints.eq('both_bounded_by_positive').sum()),
        'top10_episodes_fraction_of_zero_sse':float(episodes.nlargest(10,'candidate_sse').candidate_sse.sum()/total),
        'definition':'Consecutive hourly observed zeros within each building-meter and the exposed July-August block. Only immediately adjacent observed positive readings bound an endpoint. A gap, pair boundary, or block boundary censors that endpoint. Length bins always describe observed length, not necessarily complete duration.',
        'limitations':['Retrospective stratification uses evaluation labels and cannot be a prediction-time routing or feature rule.',
        'Censored durations are lower bounds and should not be interpreted as complete shutdown lengths.',
        'Contiguous zeros do not establish a physical cause, equipment failure or irreducible error.',
        'Repeatedly inspected development data; no independent significance or causal claims.',
        'No training, new predictions, forecast-primary modification, or sealed November-December/2017 reads.'],
        'model_fits':0,'predictions_modified':False}
    for p,h in bound.items():assert sha(p)==h
    out=ROOT/'stage3/zero_episode_diagnostic_v1';out.mkdir(exist_ok=False)
    episodes.to_csv(out/'episodes.csv',index=False);summary.to_csv(out/'strata.csv',index=False)
    (out/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','limitations','definition')},ensure_ascii=False))

if __name__=='__main__':main()
