"""Independent paired energy scoring after all weather-scenario forecasts exist."""
from energy_sensitivity_v2 import *
from score_sequence_family import CACHE_RANGES,summarize
from analyse_fixed_history_blends_v1 import contrast
sys.path.insert(0,str(SOURCE))
from monthly_target_store import metadata_grid
from score_external import load_score_targets
from external_metrics import score_observations,equal_origin_primary
from paired_block_bootstrap import paired_block_bootstrap
from energy_application_diagnostics import daily_rows,summarize_daily,daily_intervals
PAIRS=[('reference_observed','reference_climatology'),('blend_observed','blend_climatology'),('reference_climatology','blend_climatology'),('reference_observed','blend_observed')]

def score_main(done,dest):
    binding=read(RESEARCH/'stage3/local_calendar_temperature/release_v1.json')
    prior=read(HERE/'fixed_history_blends_v1/main_scoring_v1/summary.json');rows=[];strata=[]
    for item in [x for x in done['predictions'] if x['dataset']=='main']:
        origin=item['origin'];start=pd.Timestamp(origin);end=start+pd.Timedelta(hours=HORIZON)
        p=pd.read_parquet(item['path']);need(p.original_row_id.is_unique,'Duplicate scenario keys')
        truth=[]
        for cache,(lo,hi) in CACHE_RANGES.items():
            if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
            path=RESEARCH/'data_cache'/cache;need(sha(path)==binding['input_sha256'][str(path)],'Changed target cache')
            truth.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
        raw=pd.concat(truth,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        np.testing.assert_array_equal(raw.original_row_id,p.original_row_id)
        need(raw.timestamp.max()<pd.Timestamp('2016-11-01'),'Sealed main energy boundary')
        y=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
        lead=((raw.timestamp-start)/pd.Timedelta(hours=1)).to_numpy()
        masks={'all':np.ones(len(y),bool),'zero':raw.meter_reading.eq(0).to_numpy(),'positive':raw.meter_reading.gt(0).to_numpy(),
            **{f'meter{m}':raw.meter.eq(m).to_numpy() for m in range(4)},
            'days1_7':lead<168,'days8_28':(lead>=168)&(lead<672),'days29_62':lead>=672}
        for arm in ARMS:
            metrics,groups=summarize(raw,y,p[arm].to_numpy());rows.append({'origin':origin,'arm':arm,**metrics})
            groups.to_csv(dest/f'{origin}_{arm}_groups.csv',index=False)
            if arm.endswith('_observed'):
                old_arm='reference' if arm.startswith('reference') else 'half_weekly_mean28d'
                old=next(x for x in prior['per_origin'] if x['origin']==origin and x['arm']==old_arm)
                for key in ['rows','rmsle','macro_stream_rmsle','sse']:np.testing.assert_allclose(metrics[key],old[key],rtol=1e-12,atol=1e-12)
            for label,mask in masks.items():
                s,_=summarize(raw,y,p[arm].to_numpy(),mask);strata.append({'origin':origin,'arm':arm,'stratum':label,**s})
        print('SCORED_WEATHER_MAIN',origin,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(dest/'per_origin_metrics.csv',index=False);pd.DataFrame(strata).to_csv(dest/'strata.csv',index=False)
    intervals={b+'_to_'+p:contrast(dest,b,p)[0] for b,p in PAIRS}
    write(dest/'summary.json',{'status':'COMPLETE_MAIN_FIXED_CHECKPOINT_WEATHER_SENSITIVITY',
        'equal_origin_metrics':frame.groupby('arm')[['rmsle','macro_stream_rmsle']].mean().reset_index().to_dict('records'),
        'paired_cluster_intervals':intervals,'original_observed_weather_scores_replayed':True,'per_origin':rows})

def score_external(done,dest):
    binding=read(SOURCE/'local_calendar_temperature_v1/release_v1.json');contract=read(binding['contract'])
    prior=read(HERE/'fixed_history_blends_v1/external_scoring_v1/per_origin_metrics.json')
    reports={k:[] for k in ARMS};errors={k:{} for k in ARMS};daily={};dayrows=[];access={}
    for item in [x for x in done['predictions'] if x['dataset']=='external']:
        origin=item['origin'];p=pd.read_parquet(item['path'])
        meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
        np.testing.assert_array_equal(p.row_id,meta.row_id)
        target,access[origin]=load_score_targets(binding['stores'],contract,origin=origin)
        for arm in ARMS:
            forecast=pd.DataFrame({'row_id':p.row_id,'prediction_log':p[arm]})
            report,scored=score_observations(meta,target,forecast);report['origin']=origin;reports[arm].append(report);errors[arm][origin]=scored
            if arm.endswith('_observed'):
                old_arm='reference' if arm.startswith('reference') else 'half_weekly_mean28d'
                old=next(x for x in prior[old_arm] if x['origin']==origin)
                for key in ['n','rmsle_kw','mae_kw','rmse_kw','macro_stream_rmsle_kw']:np.testing.assert_allclose(report[key],old[key],rtol=1e-11,atol=1e-11)
            day,coverage=daily_rows(scored);daily[origin,arm]=day;dayrows.append({'origin':origin,'arm':arm,**coverage,**summarize_daily(day)})
        print('SCORED_WEATHER_EXTERNAL',origin,flush=True)
    intervals={b+'_to_'+p:paired_block_bootstrap(errors[b],errors[p]) for b,p in PAIRS}
    daily_comparisons={b+'_to_'+p:daily_intervals(daily,b,p) for b,p in PAIRS}
    means={arm:{'rmsle_kw':equal_origin_primary(v),'macro_stream_rmsle_kw':float(np.mean([x['macro_stream_rmsle_kw'] for x in v])),
        'mae_kw':float(np.mean([x['mae_kw'] for x in v])),'rmse_kw':float(np.mean([x['rmse_kw'] for x in v]))} for arm,v in reports.items()}
    frame=pd.DataFrame(dayrows);frame.to_csv(dest/'daily_metrics_by_origin.csv',index=False)
    write(dest/'per_origin_metrics.json',reports);write(dest/'target_access_receipts.json',access)
    write(dest/'summary.json',{'status':'COMPLETE_EXTERNAL_FIXED_CHECKPOINT_WEATHER_SENSITIVITY','equal_origin_metrics':means,
        'paired_weekly_intervals':intervals,'paired_daily_intervals':daily_comparisons,
        'equal_origin_daily_metrics':frame.groupby('arm')[['daily_energy_mae_kwh','daily_peak_mae_kw']].mean().reset_index().to_dict('records'),
        'original_observed_weather_scores_replayed':True,'physical_buildings':1})

def main(digest):
    check_release(digest);done=read(ROOT/'energy_prediction_completion_v2.json')
    need(done['status']=='COMPLETE_SEVEN_PAIRED_WEATHER_SCENARIO_FORECASTS' and len(done['predictions'])==7 and done['release_sha256']==digest,'Incomplete or unbound forecasts')
    verify(done['prediction_pins'])
    for dataset,fn in [('main',score_main),('external',score_external)]:
        dest=ROOT/(dataset+'_energy_scoring_v2');dest.mkdir(exist_ok=False);fn(done,dest)
    write(ROOT/'energy_completion_v2.json',{'status':'COMPLETE_TWO_DATASET_FIXED_CHECKPOINT_WEATHER_SENSITIVITY',
        'release_sha256':digest,'all_seven_forecasts_preceded_energy_scores':True,'new_model_fits':0,
        'final_test_read':False,'novelty_claim':False,'primary_promoted':False,
        'interpretation':'Counterfactual inference input sensitivity of fixed observed-weather-trained models. Diurnal climatology is not a calibrated weather forecast; results do not establish an optimized operational forecasting system.',
        'score_pins':{str(ROOT/(d+'_energy_scoring_v2/summary.json')):sha(ROOT/(d+'_energy_scoring_v2/summary.json')) for d in ['main','external']}})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sha256',required=True);a=p.parse_args();main(a.sha256)
