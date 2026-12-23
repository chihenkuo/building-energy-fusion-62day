import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import argparse
import numpy as np
import pandas as pd
import pyarrow as pa
from common import *
import score_control as oldscore

def score(release,digest,run,output):
    need(sha(release)==digest,'Changed release');packet=read(release);verify(packet['source_pins']);verify(packet['score_input_pins'])
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    verified={}
    for origin in ORIGINS:
        root=run/origin;c=read(root/'completion.json')
        need(c['status']=='COMPLETE_UNCHANGED_HURDLE_ORIGIN' and c['origin']==origin and c['release_sha256']==digest and not c['outer_targets_read'],'Incomplete or mismatched origin')
        verify(c['artifact_pins'])
        roster={(m,h,p) for m in range(4) for h in ['occurrence','positive_log'] for p in ['selector','refit']}
        need(len(c['fits'])==16 and {(f['meter'],f['head'],f['phase']) for f in c['fits']}==roster,'Fit roster mismatch')
        choices={(r['meter'],r['head']):r['rounds'] for r in c['round_choices']}
        for fit in c['fits']:
            need(sha(fit['receipt_path'])==fit['receipt_sha256'],'Changed head receipt');r=read(fit['receipt_path'])
            need(r['status']=='COMPLETED_HURDLE_HEAD' and r['restored_model_replay_passed'] and not r['outer_labels_received'] and r['rounds']==choices[fit['meter'],fit['head']],'Invalid fit receipt')
        entry=next(x for x in packet['prepared'] if x['origin']==origin);manifest=read(entry['path']);item=manifest['roles']['score_raw']['metadata']
        path=Path(entry['path']).parent/item['path'];need(sha(path)==item['sha256'],'Changed metadata')
        meta=pd.read_parquet(path).sort_values('original_row_id').reset_index(drop=True)
        pred=pd.concat([pd.read_parquet(root/f'meter{m}_predictions.parquet') for m in range(4)],ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(pred[META],meta[META]);need(pred.original_row_id.is_unique,'Duplicate prediction keys')
        components=pd.concat([pd.read_parquet(root/f'meter{m}_components.parquet') for m in range(4)],ignore_index=True)
        probability,_=oldscore.align_components(meta[META],components,pred.prediction_log.to_numpy(dtype='float64'))
        refs=[pd.read_parquet(x['path']) for x in packet['references'] if x['origin']==origin]
        reference=pd.concat(refs,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(reference[META],meta[META])
        verified[origin]=(meta,pred.prediction_log.to_numpy(dtype='float64'),reference.prediction_log.to_numpy(dtype='float64'),probability)
    # Outer values are decoded only after all32fits and both-origin prediction identities pass.
    output.mkdir(parents=True,exist_ok=False);results={};strata=[]
    ranges={'train_month01_06.parquet':('2016-01-01','2016-07-01'),'dev_month07_08.parquet':('2016-07-01','2016-09-01'),'select_month09_10.parquet':('2016-09-01','2016-11-01')}
    for origin,(meta,p,b,prob) in verified.items():
        start=meta.timestamp.min();end=meta.timestamp.max()+pd.Timedelta(hours=1)
        need(start==pd.Timestamp(origin) and end<=pd.Timestamp('2016-11-01'),'Wrong outer target boundary')
        pieces=[]
        for name,(lo,hi) in ranges.items():
            if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
            path=RESEARCH/'data_cache'/name;need(str(path.resolve()) in packet['score_input_pins'],'Unpinned target cache')
            pieces.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
        truth=pd.concat(pieces,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(truth[META],meta[META])
        metrics,groups,rows,occurrence=oldscore.summarize(meta,truth.meter_reading.to_numpy(),{'hurdle':p,'reference':b},prob)
        results[origin]={'metrics':metrics,'occurrence':occurrence,'relative_rmsle_gain_pct':100*(1-metrics['hurdle']['rmsle']/metrics['reference']['rmsle'])}
        for name,g in groups.items():g.to_csv(output/f'{origin}_{name}_groups.csv',index=False)
        strata.extend({'origin':origin,**r} for r in rows)
    july=read(OLD/'scoring_v1/scoring_receipt.json')
    results['2016-07-01']={'metrics':{'hurdle':july['metrics']['full_meter_lgb127_hurdle_aligned67'],'reference':july['metrics']['full_meter_lgb_standard_clock_context_cap9999']},'source':'Existing verified July result; no repeated fits.'}
    averages={name:float(np.mean([r['metrics'][name]['rmsle'] for r in results.values()])) for name in ['hurdle','reference']}
    pd.DataFrame(strata).to_csv(output/'strata.csv',index=False)
    write(output/'summary.json',{'status':'COMPLETE_THREE_ORIGIN_HURDLE_DEVELOPMENT_COMPARISON','results':results,'equal_origin_rmsle':averages,
       'equal_origin_gain_pct':100*(1-averages['hurdle']/averages['reference']),'release_sha256':digest,'final_test_read':False,
       'novelty_claim':False,'primary_promoted':False,'limitations':['Reused development origins, not final test.','Two heads require additional compute.','Ordinary hurdle is established prior art.','External replication remains separate.']})
    print('COMPLETE_THREE_ORIGIN_HURDLE_DEVELOPMENT_COMPARISON',averages,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True);a.add_argument('--run',type=Path,required=True);a.add_argument('--output',type=Path,required=True);x=a.parse_args();score(x.release,x.sha256,x.run,x.output)
