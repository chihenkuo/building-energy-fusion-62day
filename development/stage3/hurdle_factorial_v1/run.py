"""Frozen post-hoc development factorial; prediction and scoring are separate invocations."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import sys, json, hashlib, argparse
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pyarrow as pa
HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
STAGE=HERE.parent
sys.path.insert(0,str(STAGE/'matched_hurdle'))
import score_control as scorer
META=scorer.metric.META
ORIGINS=['2016-06-01','2016-07-01','2016-08-01']
ARMS=['direct','occurrence_direct','positive_only','hurdle']
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def write(p,x):
    with Path(p).open('x',encoding='utf8') as f: json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def need(x,m):
    if not x: raise RuntimeError(m)
def verify(pins):
    for p,h in pins.items(): need(sha(p)==h,'Changed input: '+p)
def freeze():
    rep_path=STAGE/'hurdle_replication_v1/release_v2.json'
    need(sha(rep_path)=='8f23833fae5fa9ef235bdccc3a78c5d23c50e86d9515d7b686801ee8fad3a4e6','Changed parent release')
    rep=read(rep_path); july=read(STAGE/'matched_hurdle/scoring_v1/scoring_receipt.json')
    pins={str(rep_path):sha(rep_path),str(Path(__file__)):sha(__file__)}
    for p in [Path(scorer.__file__),Path(scorer.metric.__file__),STAGE/'hurdle_replication_v1/scoring_v1/summary.json',STAGE/'matched_hurdle/scoring_v1/scoring_receipt.json']:
        pins[str(p)]=sha(p)
    cases=[]
    for origin in ORIGINS:
        root=STAGE/('matched_hurdle/runs/run_v1' if origin=='2016-07-01' else 'hurdle_replication_v1/runs/run_v1/'+origin)
        c=read(root/'completion.json');pins[str(root/'completion.json')]=sha(root/'completion.json')
        known=({str((root/x['path']).resolve()):x['sha256'] for x in c['artifacts']} if origin=='2016-07-01' else c['artifact_pins'])
        preds=[root/f'meter{m}_predictions.parquet' for m in range(4)]
        comps=[root/f'meter{m}_components.parquet' for m in range(4)]
        for p in preds+comps: pins[str(p)]=known[str(p.resolve())]
        if origin=='2016-07-01':
            refs=[Path(p) for p in july['source_sha256'] if p.endswith('predictions.parquet') and 'full_meter_lgb_standard_clock_context_cap9999' in p]
            for p in refs: pins[str(p)]=july['source_sha256'][str(p)]
        else:
            refs=[Path(x['path']) for x in rep['references'] if x['origin']==origin]
            for x in rep['references']:
                if x['origin']==origin: pins[x['path']]=x['sha256']
        need(len(refs)==4,'Wrong reference roster')
        cases.append({'origin':origin,'hurdle':[str(p) for p in preds],'components':[str(p) for p in comps],'direct':[str(p) for p in refs]})
    targets={p:h for p,h in rep['score_input_pins'].items() if Path(p).parent.name=='data_cache'}
    need(len(targets)==3,'Wrong target allowlist')
    verify(pins); verify(targets)
    write(HERE/'release.json',{'created_at':datetime.now(timezone.utc).isoformat(),'status':'FROZEN_ADAPTIVE_DEVELOPMENT_FACTORIAL','pins':pins,'target_pins':targets,'cases':cases,
      'arms':{'direct':'b','occurrence_direct':'float32(max(p*b,0))','positive_only':'float32(max(mu,0))','hurdle':'float32(max(p*mu,0))'},
      'new_fits':0,'new_prediction_sets':6,'reused_control_sets':6,'bootstrap':{'unit':'site','replicates':2000,'seed':20261010,'same_resampled_sites_across_origins':True},
      'limits':['Adaptive previously inspected development data.','Ordinary hurdle is not novel.','Overlapping origins are not independent replicates.','Training sample and selected iteration differences accompany positive-only training.','No multiple-testing or model-search correction.','Sealed targets excluded.']})
    print('FROZEN',sha(HERE/'release.json'),flush=True)
def load_case(case):
    def cat(key): return pd.concat([pd.read_parquet(p) for p in case[key]],ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    h=cat('hurdle');b=cat('direct');meta=h[META]
    need(h.original_row_id.is_unique,'Duplicate IDs');pd.testing.assert_frame_equal(b[META],meta)
    p,mu=scorer.align_components(meta,cat('components'),h.prediction_log.to_numpy(dtype='float64'))
    return meta,b.prediction_log.to_numpy(dtype='float64'),p,mu,h.prediction_log.to_numpy(dtype='float64')
def predict(packet,digest):
    out=HERE/'predictions';out.mkdir(exist_ok=False);artifacts={}
    for case in packet['cases']:
        meta,b,p,mu,h=load_case(case)
        for arm,v in [('occurrence_direct',p*b),('positive_only',mu)]:
            f=meta.copy();f['prediction_log']=np.maximum(v,0).astype('float32');need(np.isfinite(f.prediction_log).all(),'Nonfinite prediction')
            path=out/(case['origin']+'_'+arm+'.parquet');f.to_parquet(path,index=False);artifacts[str(path)]=sha(path)
        print('PREDICTED',case['origin'],flush=True)
    verify(packet['pins'])
    write(HERE/'prediction_completion.json',{'status':'COMPLETE_SIX_NEW_PREDICTION_SETS','release_sha256':digest,'artifacts':artifacts,'outer_target_values_decoded':False,'new_fits':0})
def score(packet,digest):
    done=read(HERE/'prediction_completion.json');need(done['release_sha256']==digest and len(done['artifacts'])==6,'Incomplete predictions');verify(done['artifacts'])
    verify(packet['target_pins']);out=HERE/'scoring';out.mkdir(exist_ok=False)
    old=read(STAGE/'hurdle_replication_v1/scoring_v1/summary.json')['results']
    rows=[];strata=[];groups={};replays=0
    ranges={'train_month01_06.parquet':('2016-01-01','2016-07-01'),'dev_month07_08.parquet':('2016-07-01','2016-09-01'),'select_month09_10.parquet':('2016-09-01','2016-11-01')}
    for case in packet['cases']:
        origin=case['origin'];meta,b,p,mu,h=load_case(case);systems={'direct':b,'hurdle':h}
        for arm in ['occurrence_direct','positive_only']:
            f=pd.read_parquet(HERE/'predictions'/f'{origin}_{arm}.parquet');pd.testing.assert_frame_equal(f[META],meta);systems[arm]=f.prediction_log.to_numpy(dtype='float64')
        start=pd.Timestamp(origin);end=meta.timestamp.max()+pd.Timedelta(hours=1)
        need(meta.timestamp.min()==start and end<=pd.Timestamp('2016-11-01'),'Invalid development bounds')
        pieces=[]
        for path in packet['target_pins']:
            lo,hi=ranges[Path(path).name]
            if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo): continue
            pieces.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
        truth=pd.concat(pieces,ignore_index=True).sort_values('original_row_id').reset_index(drop=True);pd.testing.assert_frame_equal(truth[META],meta)
        metrics,gg,ss,occ=scorer.summarize(meta,truth.meter_reading.to_numpy(),systems,p)
        for arm,oldarm in [('direct','reference'),('hurdle','hurdle')]:
            need(abs(metrics[arm]['rmsle']-old[origin]['metrics'][oldarm]['rmsle'])<1e-12,'Control replay mismatch');replays+=1
        for arm in ARMS:
            rows.append({'origin':origin,'arm':arm,**metrics[arm]});groups[origin,arm]=gg[arm];gg[arm].to_csv(out/f'{origin}_{arm}_groups.csv',index=False)
        strata.extend({'origin':origin,**x} for x in ss);print('SCORED',origin,[(a,metrics[a]['rmsle']) for a in ARMS],flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'per_origin.csv',index=False);pd.DataFrame(strata).to_csv(out/'strata.csv',index=False)
    means=df.groupby('arm').rmsle.mean().to_dict()
    sites=sorted(set.union(*[set(g.site_id) for g in groups.values()]));rng=np.random.default_rng(20261010);weights=rng.multinomial(len(sites),np.ones(len(sites))/len(sites),size=2000)
    boots={a:[] for a in ARMS};effects=[]
    for origin in ORIGINS:
        mse={}
        for arm in ARMS:
            g=groups[origin,arm];s=g.groupby('site_id')[['n','sse']].sum().reindex(sites,fill_value=0)
            boots[arm].append(np.sqrt((weights@s.sse.to_numpy())/(weights@s.n.to_numpy())));mse[arm]=float(g.sse.sum()/g.n.sum())
        effects.append({'origin':origin,'occurrence_delta_mse_direct':mse['occurrence_direct']-mse['direct'],'positive_training_delta_mse_ungated':mse['positive_only']-mse['direct'],
          'occurrence_delta_mse_positive':mse['hurdle']-mse['positive_only'],'interaction_delta_mse':mse['hurdle']-mse['positive_only']-mse['occurrence_direct']+mse['direct']})
    boots={a:np.mean(v,axis=0) for a,v in boots.items()};intervals=[]
    for arm,base in [('occurrence_direct','direct'),('positive_only','direct'),('hurdle','direct'),('hurdle','positive_only'),('hurdle','occurrence_direct')]:
        vals=100*(1-boots[arm]/boots[base]);lo,hi=np.percentile(vals,[2.5,97.5]);intervals.append({'arm':arm,'baseline':base,'gain_pct':100*(1-means[arm]/means[base]),'low95':float(lo),'high95':float(hi)})
    pd.DataFrame(effects).to_csv(out/'factorial_mse_contrasts.csv',index=False);pd.DataFrame(intervals).to_csv(out/'paired_site_intervals.csv',index=False)
    verify(packet['pins']);verify(done['artifacts'])
    write(out/'summary.json',{'status':'PASS_TWELVE_SET_THREE_ORIGIN_DEVELOPMENT_FACTORIAL','release_sha256':digest,'control_replays':replays,'equal_origin_rmsle':means,'paired_site_intervals':intervals,'site_clusters':len(sites),'new_fits':0,'new_predictions':6,'limits':packet['limits']})
    print('COMPLETE',means,flush=True)
if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['freeze','predict','score']);parser.add_argument('--sha256');a=parser.parse_args()
    if a.mode=='freeze': freeze()
    else:
        need(sha(HERE/'release.json')==a.sha256,'Changed release');packet=read(HERE/'release.json');verify(packet['pins'])
        (predict if a.mode=='predict' else score)(packet,a.sha256)
