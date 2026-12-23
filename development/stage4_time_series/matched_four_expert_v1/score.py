"""Score35 matched four-expert controls and21 reused controls after all predictions finish."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
from experiment import ARMS,NEW,CONTROLS
from fixed_history_blends_v1 import packet,reference,metadata_grid,load_score_targets,score_observations,daily_rows,summarize_daily,paired_block_bootstrap
from score_sequence_family import summarize,CACHE_RANGES
from analyse_fixed_history_blends_v1 import contrast
import pyarrow as pa

def score(digest):
    release=ROOT/'release.json';need(sha(release)==digest,'Changed gate release');r=read(release);verify(r['pins'])
    done=read(ROOT/'prediction_completion.json');need(done['status']=='COMPLETE56_MATCHED_FOUR_EXPERT_FORECASTS_35_FITS' and len(done['predictions'])==56 and done['release_sha256']==digest,'Incomplete forecasts')
    verify(done['pins']);verify(done['historical_expert_pins'])
    expected={(ds,o,a) for ds,origins in r['origins'].items() for o in origins for a in ARMS}
    actual=[(i['dataset'],i['origin'],i['arm']) for i in done['predictions']]
    need(len(set(actual))==56 and set(actual)==expected,'Wrong forecast roster')
    out=ROOT/'gate_scoring_v1';out.mkdir(exist_ok=False);records=[];daily=[];access={};external_errors={arm:{} for arm in ARMS};strata=[]
    replay=pd.read_csv(ROOT/'control_replay.csv')
    for dataset,origins in r['origins'].items():
        dest=out/dataset;dest.mkdir();_,_,binding,_=packet(dataset)
        for origin in origins:
            base=reference(binding,origin,dataset);key='original_row_id' if dataset=='main' else 'row_id';predictions={}
            for arm in ARMS:
                item=next(i for i in done['predictions'] if (i['dataset'],i['origin'],i['arm'])==(dataset,origin,arm))
                f=pd.read_parquet(item['path']);np.testing.assert_array_equal(f[key],base[key]);predictions[arm]=f.prediction_log.to_numpy()
            if dataset=='main':
                start=pd.Timestamp(origin);end=start+pd.Timedelta(hours=1488);parts=[]
                for cache,(lo,hi) in CACHE_RANGES.items():
                    if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
                    path=RESEARCH/'data_cache'/cache;need(sha(path)==binding['input_sha256'][str(path.resolve())],'Changed label cache')
                    parts.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
                raw=pd.concat(parts).sort_values(key).reset_index(drop=True);pd.testing.assert_frame_equal(raw[META],base[META]);need(raw.timestamp.max()<pd.Timestamp('2016-11-01'),'Sealed boundary')
                y=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
                h=((raw.timestamp-start)/pd.Timedelta(hours=1)).to_numpy()
                masks={**{f'meter{m}':raw.meter.eq(m).to_numpy() for m in range(4)},'zero':raw.meter_reading.eq(0).to_numpy(),'positive':raw.meter_reading.gt(0).to_numpy(),
                  'days1_7':h<168,'days8_28':(h>=168)&(h<672),'days29_62':h>=672}
                for arm,p in predictions.items():
                    report,groups=summarize(raw,y,p);records.append({'dataset':dataset,'origin':origin,'arm':arm,**report});groups.to_csv(dest/f'{origin}_{arm}_groups.csv',index=False)
                    for name,take in masks.items():
                        s,_=summarize(raw,y,p,take);strata.append({'dataset':dataset,'origin':origin,'arm':arm,'stratum':name,**s})
            else:
                contract=read(binding['contract']);meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=1488));np.testing.assert_array_equal(meta.row_id,base[key])
                target,access[origin]=load_score_targets(binding['stores'],contract,origin=origin)
                for arm,p in predictions.items():
                    report,scored=score_observations(meta,target,pd.DataFrame({'row_id':base[key],'prediction_log':p}));external_errors[arm][origin]=scored
                    records.append({'dataset':dataset,'origin':origin,'arm':arm,'rows':report['n'],'rmsle':report['rmsle_kw'],'macro_stream_rmsle':report['macro_stream_rmsle_kw'],'mae_kw':report['mae_kw'],'rmse_kw':report['rmse_kw']})
                    d,coverage=daily_rows(scored);daily.append({'origin':origin,'arm':arm,**coverage,**summarize_daily(d)})
            for arm in CONTROLS:
                old=replay.loc[(replay.dataset==dataset)&(replay.origin==origin)&(replay.arm==arm)].iloc[0]
                current=next(x for x in records if (x['dataset'],x['origin'],x['arm'])==(dataset,origin,arm))
                for k in ['rmsle','macro_stream_rmsle']:np.testing.assert_allclose(current[k],old[k],rtol=1e-12,atol=1e-12)
            print('SCORED',dataset,origin,flush=True)
    frame=pd.DataFrame(records);frame.to_csv(out/'per_origin.csv',index=False);pd.DataFrame(strata).to_csv(out/'strata.csv',index=False);pd.DataFrame(daily).to_csv(out/'daily_metrics.csv',index=False)
    means=frame.groupby(['dataset','arm'])[['rmsle','macro_stream_rmsle','mae_kw','rmse_kw']].mean().reset_index();means.to_csv(out/'comparison.csv',index=False)
    comparisons={}
    for arm in NEW:
        refs=CONTROLS
        comparisons[arm]={}
        for ref in refs:
            main,_=contrast(out/'main',ref,arm)
            comparisons[arm][ref]={'main':main,'external':paired_block_bootstrap(external_errors[ref],external_errors[arm])}
    main,_=contrast(out/'main','generic4','conditional4')
    comparisons['conditional4_vs_generic4']={'main':main,'external':paired_block_bootstrap(external_errors['generic4'],external_errors['conditional4'])}
    write(out/'summary.json',{'status':'COMPLETE56_MATCHED_FOUR_EXPERT_COMPARISONS','release_sha256':digest,
      'comparisons':comparisons,'fixed_control_replays':True,'all35_new_forecasts_before_scoring':True,'unchanged_control_forecasts':21,'gate_fits':35,
      'final_test_read':False,'primary_promoted':False,'novelty_proven':False,
      'limitations':r['limitations']+['Intervals do not correct repeated model search or multiple comparisons. Historical folds overlap; later outer origins may legitimately train on observations within earlier scored windows, always before their own origin.']})
    write(out/'target_access_receipts.json',access);print(means.to_string(index=False),flush=True)

if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    p=argparse.ArgumentParser();p.add_argument('--sha256',required=True);a=p.parse_args();score(a.sha256)
