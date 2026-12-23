"""Independent scoring only after all 77 candidate forecasts exist."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,argparse
from pathlib import Path
DEST=Path(__file__).resolve().parent
sys.path.insert(0,str(DEST.parent))
from panel import *
from fixed_history_blends_v1 import packet,reference,metadata_grid,load_score_targets,score_observations,daily_rows,summarize_daily,paired_block_bootstrap
from score_sequence_family import summarize,CACHE_RANGES
from analyse_fixed_history_blends_v1 import contrast
from mechanism import ARMS
import pyarrow as pa

def run(digest):
    need(sha(DEST/'release_v1.json')==digest,'Changed release');r=read(DEST/'release_v1.json');verify(r['pins'])
    done=read(DEST/'prediction_completion.json');need(len(done['predictions'])==77 and done['release_sha256']==digest,'Incomplete predictions');verify(done['pins'])
    out=DEST/'scoring_v1';out.mkdir(exist_ok=False);records=[];daily=[];external_errors={a:{} for a in ARMS};main_cis={};access={}
    for dataset,origins in r['origins'].items():
        root=out/dataset;root.mkdir();_,_,binding,_=packet(dataset)
        for origin in origins:
            base=reference(binding,origin,dataset);key='original_row_id' if dataset=='main' else 'row_id'
            predictions={}
            for arm in ARMS:
                item=next(i for i in done['predictions'] if (i['dataset'],i['origin'],i['arm'])==(dataset,origin,arm))
                f=pd.read_parquet(item['path']);np.testing.assert_array_equal(f[key],base[key]);predictions[arm]=f.prediction_log.to_numpy()
            if dataset=='main':
                start=pd.Timestamp(origin);end=start+pd.Timedelta(hours=HORIZON);parts=[]
                for cache,(lo,hi) in CACHE_RANGES.items():
                    if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
                    path=RESEARCH/'data_cache'/cache;need(sha(path)==binding['input_sha256'][str(path.resolve())],'Changed cache')
                    parts.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
                raw=pd.concat(parts).sort_values(key).reset_index(drop=True);pd.testing.assert_frame_equal(raw[META],base[META])
                need(raw.timestamp.max()<pd.Timestamp('2016-11-01'),'Sealed boundary')
                y=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
                for arm,p in predictions.items():
                    report,groups=summarize(raw,y,p);groups.to_csv(root/f'{origin}_{arm}_groups.csv',index=False)
                    records.append({'dataset':dataset,'origin':origin,'arm':arm,**report})
                old=read(HERE/'fixed_history_blends_v1/main_scoring_v1/summary.json')
                expected=next(i['rmsle'] for i in old['per_origin'] if i['origin']==origin and i['arm']=='half_weekly_mean28d')
                actual=next(i['rmsle'] for i in records if i['dataset']==dataset and i['origin']==origin and i['arm']=='half_control')
            else:
                contract=read(binding['contract']);meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
                np.testing.assert_array_equal(meta.row_id,base[key]);targets,access[origin]=load_score_targets(binding['stores'],contract,origin=origin)
                for arm,p in predictions.items():
                    report,scored=score_observations(meta,targets,pd.DataFrame({'row_id':base[key],'prediction_log':p}));external_errors[arm][origin]=scored
                    records.append({'dataset':dataset,'origin':origin,'arm':arm,'rows':report['n'],'rmsle':report['rmsle_kw'],'macro_stream_rmsle':report['macro_stream_rmsle_kw'],'mae_kw':report['mae_kw'],'rmse_kw':report['rmse_kw']})
                    d,coverage=daily_rows(scored);daily.append({'origin':origin,'arm':arm,**coverage,**summarize_daily(d)})
                old=read(HERE/'fixed_history_blends_v1/external_scoring_v1/per_origin_metrics.json')
                expected=next(i['rmsle_kw'] for i in old['half_weekly_mean28d'] if i['origin']==origin)
                actual=next(i['rmsle'] for i in records if i['dataset']==dataset and i['origin']==origin and i['arm']=='half_control')
            np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
            print('SCORED',dataset,origin,flush=True)
    frame=pd.DataFrame(records);frame.to_csv(out/'per_origin.csv',index=False);pd.DataFrame(daily).to_csv(out/'external_daily.csv',index=False)
    means=frame.groupby(['dataset','arm'])[['rmsle','macro_stream_rmsle','mae_kw','rmse_kw']].mean().reset_index()
    means.to_csv(out/'comparison.csv',index=False)
    contrasts={}
    for arm in ARMS[1:]:
        main,_=contrast(out/'main','half_control',arm)
        external=paired_block_bootstrap(external_errors['half_control'],external_errors[arm])
        contrasts[arm]={'main':main,'external':external}
    write(out/'summary.json',{'status':'COMPLETE77HYBRID_DEVELOPMENT_SCORES','contrasts_vs_half_control':contrasts,
        'all77_predictions_before_scoring':True,'control_metrics_replayed':True,'release_sha256':digest,'new_expert_fits':0,
        'limitations':['Heuristic reliability weights; no learned gate or calibrated uncertainty.',
        'Previously explored development datasets; 10 new candidates. Bootstrap intervals are unadjusted for adaptive search or multiplicity.',
        'CU-BEMS is one physical building; temporal blocks do not establish across-building generalization.',
        'Foundation pretraining independence unproven; parent weather information differs. No final-test or SOTA claim.'],
        'final_test_read':False,'novelty_proven':False})
    write(out/'target_access_receipts.json',access)
    print(means[['dataset','arm','rmsle','macro_stream_rmsle']].to_string(index=False),flush=True)

if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    p=argparse.ArgumentParser();p.add_argument('--sha256',required=True);a=p.parse_args();run(a.sha256)
