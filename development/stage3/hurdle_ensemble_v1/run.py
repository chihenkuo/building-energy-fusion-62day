"""Two fixed, untuned combinations of completed hurdle and four-expert predictions."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'hurdle_factorial_v1'))
import run as base
import numpy as np
import pandas as pd
import pyarrow as pa
from datetime import datetime,timezone
read,write,sha,need,verify=base.read,base.write,base.sha,base.need,base.verify
HYBRID=base.RESEARCH/'stage4_time_series/reliability_hybrid_v1'
PARENT=HERE.parent/'hurdle_factorial_v1/release.json'
def freeze():
    need(sha(PARENT)=='7420e34259a5c1f83f23eede9a3a20de125226e403394f3e73eec18ccca31956','Changed parent')
    parent=read(PARENT);done=read(HYBRID/'prediction_completion.json');pins={**parent['pins'],str(PARENT):sha(PARENT),str(Path(__file__)):sha(__file__)}
    pins[str(HYBRID/'prediction_completion.json')]=sha(HYBRID/'prediction_completion.json')
    scorepath=HYBRID/'scoring_v1/per_origin.csv';pins[str(scorepath)]=sha(scorepath);cases=[]
    for c in parent['cases']:
        item=next(x for x in done['predictions'] if x['dataset']=='main' and x['origin']==c['origin'] and x['arm']=='equal4')
        pins[item['path']]=done['pins'][item['path']];cases.append({**c,'equal4':item['path']})
    verify(pins)
    write(HERE/'release.json',{'status':'FROZEN_TWO_UNTUNED_DEVELOPMENT_COMBINATIONS','created_at':datetime.now(timezone.utc).isoformat(),'pins':pins,'target_pins':parent['target_pins'],'cases':cases,
      'arms':{'half_hurdle_equal4':'0.5*hurdle + 0.5*equal4','replace_direct_quarter':'max(equal4 + 0.25*(hurdle-direct),0)'},
      'interpretation':'Replacement changes the direct expert only; the other three experts retain their existing direct-LGB fallback for ineligible histories. Half blend deliberately also changes fallback rows.',
      'new_fits':0,'new_predictions':6,'weight_search':False,'limits':parent['limits']+['Fixed averaging and expert replacement are controls, not novel methods.','Recipe selected adaptively after previous development scores; no untouched-test claim.']})
    print('FROZEN',sha(HERE/'release.json'),flush=True)
def load(c):
    meta,b,p,mu,h=base.load_case(c);four=pd.read_parquet(c['equal4']).sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(four.original_row_id,meta.original_row_id);q=four.prediction_log.to_numpy(dtype='float64')
    need(np.isfinite(q).all() and (q>=0).all(),'Invalid four-expert predictions')
    # Recover sum of other three expert outputs; a negative value would disprove the replacement interpretation.
    need(np.min(4*q-b)>-1e-12,'Four-expert sum inconsistent with nonnegative direct expert')
    return meta,b,p,h,q
def predict(packet,digest):
    out=HERE/'predictions';out.mkdir(exist_ok=False);pins={}
    for c in packet['cases']:
        meta,b,p,h,q=load(c)
        for arm,v in [('half_hurdle_equal4',.5*h+.5*q),('replace_direct_quarter',np.maximum(q+.25*(h-b),0))]:
            need(np.isfinite(v).all() and (v>=0).all(),'Invalid hybrid');f=meta.copy();f['prediction_log']=v
            path=out/f"{c['origin']}_{arm}.parquet";f.to_parquet(path,index=False);pins[str(path)]=sha(path)
        print('PREDICTED',c['origin'],flush=True)
    verify(packet['pins']);write(HERE/'prediction_completion.json',{'status':'COMPLETE_SIX_FIXED_HYBRID_PREDICTIONS','release_sha256':digest,'pins':pins,'outer_targets_decoded':False})
def score(packet,digest):
    done=read(HERE/'prediction_completion.json');need(done['release_sha256']==digest and len(done['pins'])==6,'Incomplete predictions');verify(done['pins']);verify(packet['target_pins'])
    out=HERE/'scoring';out.mkdir(exist_ok=False);old=pd.read_csv(HYBRID/'scoring_v1/per_origin.csv');oldh=read(base.STAGE/'hurdle_replication_v1/scoring_v1/summary.json')['results']
    ranges={'train_month01_06.parquet':('2016-01-01','2016-07-01'),'dev_month07_08.parquet':('2016-07-01','2016-09-01'),'select_month09_10.parquet':('2016-09-01','2016-11-01')};rows=[];strata=[];groups={}
    for c in packet['cases']:
        origin=c['origin'];meta,b,p,h,q=load(c);systems={'hurdle':h,'equal4':q}
        for arm in packet['arms']:
            f=pd.read_parquet(HERE/'predictions'/f'{origin}_{arm}.parquet');pd.testing.assert_frame_equal(f[base.META],meta);systems[arm]=f.prediction_log.to_numpy(dtype='float64')
        start=pd.Timestamp(origin);end=meta.timestamp.max()+pd.Timedelta(hours=1);need(end<=pd.Timestamp('2016-11-01'),'Invalid bounds');pieces=[]
        for path in packet['target_pins']:
            lo,hi=ranges[Path(path).name]
            if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
            pieces.append(pd.read_parquet(path,columns=base.META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
        truth=pd.concat(pieces,ignore_index=True).sort_values('original_row_id').reset_index(drop=True);pd.testing.assert_frame_equal(truth[base.META],meta)
        metrics,gg,ss,occ=base.scorer.summarize(meta,truth.meter_reading.to_numpy(),systems,p)
        ref=old[(old.dataset=='main')&(old.origin==origin)&(old.arm=='equal4')];need(len(ref)==1,'Wrong old score')
        need(abs(metrics['equal4']['rmsle']-ref.iloc[0].rmsle)<1e-12,'Equal4 replay mismatch');need(abs(metrics['hurdle']['rmsle']-oldh[origin]['metrics']['hurdle']['rmsle'])<1e-12,'Hurdle replay mismatch')
        for arm,g in gg.items():
            groups[origin,arm]=g;g.to_csv(out/f'{origin}_{arm}_groups.csv',index=False);rows.append({'origin':origin,'arm':arm,**metrics[arm]})
        strata.extend({'origin':origin,**x} for x in ss);print('SCORED',origin,{a:m['rmsle'] for a,m in metrics.items()},flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'per_origin.csv',index=False);pd.DataFrame(strata).to_csv(out/'strata.csv',index=False);means=df.groupby('arm').rmsle.mean().to_dict()
    sites=sorted(set.union(*[set(g.site_id) for g in groups.values()]));rng=np.random.default_rng(20261010);w=rng.multinomial(len(sites),np.ones(len(sites))/len(sites),size=2000);boots={}
    for arm in means:
        vals=[]
        for origin in base.ORIGINS:
            s=groups[origin,arm].groupby('site_id')[['n','sse']].sum().reindex(sites,fill_value=0);vals.append(np.sqrt((w@s.sse.to_numpy())/(w@s.n.to_numpy())))
        boots[arm]=np.mean(vals,axis=0)
    comparisons=[]
    for arm in packet['arms']:
        for control in ['equal4','hurdle']:
            lo,hi=np.percentile(100*(1-boots[arm]/boots[control]),[2.5,97.5]);comparisons.append({'arm':arm,'baseline':control,'gain_pct':100*(1-means[arm]/means[control]),'low95':float(lo),'high95':float(hi)})
    pd.DataFrame(comparisons).to_csv(out/'paired_site_intervals.csv',index=False);verify(packet['pins']);verify(done['pins'])
    write(out/'summary.json',{'status':'PASS_TWELVE_SCORE_FIXED_HURDLE_ENSEMBLE_SCREEN','release_sha256':digest,'control_replays':6,'equal_origin_rmsle':means,'comparisons':comparisons,'limits':packet['limits'],'new_fits':0})
    print('COMPLETE',means,flush=True)
if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1);p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','predict','score']);p.add_argument('--sha256');a=p.parse_args()
    if a.mode=='freeze':freeze()
    else:
        need(sha(HERE/'release.json')==a.sha256,'Changed release');packet=read(HERE/'release.json');verify(packet['pins']);(predict if a.mode=='predict' else score)(packet,a.sha256)
