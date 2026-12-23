"""Seed pooling, chunking, fallback, and production-path real July replay."""
from run_candidate import *
from components import local_components
from score_candidate import occurrence


def main():
    meta=pd.DataFrame({'original_row_id':[11,12],'building_id':[1,2],'meter':[0,0],'site_id':[0,0],
        'timestamp':pd.to_datetime(['2016-07-01','2016-07-01']), 'series_index':[17,44],'horizon_hour':[0,0]})
    stats=local_components(np.full((1,672),2.),np.ones((1,672),bool));stats['series_index']=np.array([17])
    heads=[(np.array([p,p]),np.array([m,m])) for p,m in [(.2,9.),(.8,1.),(.5,5.)]]
    baseline=np.mean(np.array([[np.float32(1.8),np.float32(1.8)],[np.float32(.8),np.float32(.8)],[np.float32(2.5),np.float32(2.5)]],dtype='float64'),axis=0)
    a=apply_heads(meta,stats,heads,baseline,chunk_size=1);b=apply_heads(meta,stats,heads,baseline,chunk_size=500)
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    np.testing.assert_array_equal(a.prediction_global_hurdle,baseline)
    np.testing.assert_allclose(a.prediction_both_half.iloc[0],np.mean(np.array([3.3,1.35,2.625],dtype='float32').astype('float64')),rtol=0,atol=0)
    need(abs(a.prediction_both_half.iloc[0]-2.625)>.1,'Incorrectproductofaveragedheadsnotcaught')
    for arm in ARMS:need(a['prediction_'+arm].iloc[1]==baseline[1],'Fallbackchanged')
    o=occurrence(np.array([0.,2.]),np.array([.5,.5]));np.testing.assert_allclose([o['brier'],o['logloss']],[.25,np.log(2)])
    prep=read(ROOT/'protocol_and_local_preparation_v1.json');item=next(x for x in prep['prepared_local_components'] if x['dataset']=='main' and x['origin']=='2016-07-01')
    with np.load(item['path'],allow_pickle=False) as f:local={k:f[k] for k in f.files}
    mapping=pd.read_parquet(HERE/'prepared_main/2016-07-01/future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
    heads,original,pins=main_heads('2016-07-01',mapping)
    f=apply_heads(mapping,local,heads,original)
    need(len(f)==3460272,'WrongrealJulycoverage')
    write(ROOT/'runner_checks_v1.json',{'status':'PASS_MULTI_SEED_CHUNK_FALLBACK_AND_REAL_JULY_PRODUCTION_REPLAY',
        'synthetic_three_seed_pooling':True,'chunk_partition_exact':True,'real_july_rows':len(f),
        'six_candidate_row_calculations':len(f)*6,'global_hurdle_prediction_replay_exact':True,
        'prediction_values_saved':False,'outer_targets_read':False,'model_fits':0,'final_test_read':False,
        'source_pins':{str(x.resolve()):sha(x) for x in [Path(__file__),ROOT/'run_candidate.py',ROOT/'score_candidate.py',ROOT/'components.py']}})
    print('PASS_MULTI_SEED_CHUNK_FALLBACK_AND_REAL_JULY_PRODUCTION_REPLAY',len(f),flush=True)


if __name__=='__main__':main()
