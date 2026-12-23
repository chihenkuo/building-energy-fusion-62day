"""Independent scorer for the complete frozen five-expert inventory."""
from pipeline import *
from score_sequence_family import summarize,CACHE_RANGES
from analyse_fixed_history_blends_v1 import contrast
from fixed_history_blends_v1 import packet,reference,metadata_grid,load_score_targets,score_observations,daily_rows,summarize_daily,paired_block_bootstrap
def score(r,digest):
    done=read(HERE/'prediction_completion.json');need(done['status']=='COMPLETE63_HURDLE_GATE_FITS_AND105_FORECASTS' and done['release_sha256']==digest and done['fits']==63 and len(done['predictions'])==105,'Incomplete neural results')
    expected={(ds,o,a) for ds,origins in r['origins'].items() for o in origins for a in ARMS};actual=[(i['dataset'],i['origin'],i['arm']) for i in done['predictions']];need(len(set(actual))==105 and set(actual)==expected,'Wrong forecast roster');verify(done['pins']);authenticate(r)
    need(sha(PARENT/'gate_prediction_completion_v1.json')==done['parent_completion_sha256'],'Parent changed');need(read(PARENT/'gate_scoring_v1/summary.json')['status']=='COMPLETE84_NESTED_LEARNED_MIXTURE_COMPARISON','Parent score incomplete')
    old=pd.read_csv(PARENT/'gate_scoring_v1/per_origin.csv');strong={ds:pd.read_csv(strong_root(ds)/'scoring/per_origin.csv') for ds in r['origins']};verified={}
    for ds,origins in r['origins'].items():
        _,_,binding,_=packet(ds)
        for origin in origins:
            b=reference(binding,origin,ds);key='original_row_id' if ds=='main' else 'row_id';frames={}
            for arm in ARMS:
                item=next(i for i in done['predictions'] if (i['dataset'],i['origin'],i['arm'])==(ds,origin,arm));f=pd.read_parquet(item['path']);expected_columns=[key,'prediction_log'];need(list(f)==expected_columns and f[key].is_unique,'Bad forecast schema');np.testing.assert_array_equal(f[key],b[key]);need(np.isfinite(f.prediction_log).all() and (f.prediction_log>=0).all(),'Invalid forecast');frames[arm]=f.prediction_log.to_numpy(dtype='float64')
            verified[ds,origin]=(b,frames,binding)
    out=HERE/'scoring';out.mkdir(exist_ok=False);records=[];strata=[];daily=[];access={};errors={a:{} for a in ARMS};replays=0
    for (ds,origin),(b,frames,binding) in verified.items():
        folder=out/ds;folder.mkdir(exist_ok=True);start=pd.Timestamp(origin);end=start+pd.Timedelta(hours=1488)
        if ds=='main':
            parts=[]
            for name,(lo,hi) in CACHE_RANGES.items():
                if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
                path=R/'data_cache'/name;need(sha(path)==binding['input_sha256'][str(path.resolve())],'Changed target cache');parts.append(pd.read_parquet(path,columns=parent.META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
            raw=pd.concat(parts).sort_values('original_row_id').reset_index(drop=True);pd.testing.assert_frame_equal(raw[parent.META],b[parent.META]);need(raw.timestamp.max()<pd.Timestamp('2016-11-01'),'Reserved target boundary');y=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64');h=((raw.timestamp-start)/pd.Timedelta(hours=1)).to_numpy()
            masks={'zero':raw.meter_reading.eq(0).to_numpy(),'positive':raw.meter_reading.gt(0).to_numpy(),**{f'meter{m}':raw.meter.eq(m).to_numpy() for m in range(4)},'days1_7':h<168,'days8_28':(h>=168)&(h<672),'days29_62':h>=672}
            for arm,pred in frames.items():
                report,g=summarize(raw,y,pred);records.append({'dataset':ds,'origin':origin,'arm':arm,**report});g.to_csv(folder/f'{origin}_{arm}_groups.csv',index=False)
                for label,take in masks.items():
                    ss,_=summarize(raw,y,pred,take);strata.append({'dataset':ds,'origin':origin,'arm':arm,'stratum':label,**ss})
        else:
            contract=read(binding['contract']);meta=metadata_grid(contract,start=origin,end_exclusive=end);np.testing.assert_array_equal(meta.row_id,b.row_id);targets,access[origin]=load_score_targets(binding['stores'],contract,origin=origin)
            for arm,pred in frames.items():
                report,scored=score_observations(meta,targets,pd.DataFrame({'row_id':b.row_id,'prediction_log':pred}));errors[arm][origin]=scored;records.append({'dataset':ds,'origin':origin,'arm':arm,'rows':report['n'],'rmsle':report['rmsle_kw'],'macro_stream_rmsle':report['macro_stream_rmsle_kw'],'mae_kw':report['mae_kw'],'rmse_kw':report['rmse_kw']})
                dd,coverage=daily_rows(scored);daily.append({'origin':origin,'arm':arm,**coverage,**summarize_daily(dd)})
                for label,take in {'zero':scored.actual_kw.eq(0),'positive':scored.actual_kw.gt(0),**{f'load_{v}':scored.load_type.eq(v) for v in ['AC','Light','Plug']}}.items():
                    g=scored.loc[take];strata.append({'dataset':ds,'origin':origin,'arm':arm,'stratum':label,'rows':len(g),'sse':float(g.log_squared_error.sum()),'rmsle':float(np.sqrt(g.log_squared_error.mean())) if len(g) else None})
        for arm in CONTROLS:
            current=next(x for x in records if (x['dataset'],x['origin'],x['arm'])==(ds,origin,arm))
            if arm in ['hurdle','half_hurdle_equal4']:
                frame=strong[ds];v=frame[(frame.origin==origin)&(frame.arm==arm)];need(len(v)==1,'Missing strong control');v=v.iloc[0];expected={'rmsle':v['rmsle' if ds=='main' else 'rmsle_kw'],'macro_stream_rmsle':v['macro_building_meter_rmsle' if ds=='main' else 'macro_stream_rmsle_kw']}
            else:
                v=old[(old.dataset==ds)&(old.origin==origin)&(old.arm==arm)];need(len(v)==1,'Missing parent control');expected=v.iloc[0]
            for k in ['rmsle','macro_stream_rmsle']:np.testing.assert_allclose(current[k],expected[k],rtol=1e-11,atol=1e-11)
            replays+=1
        print('SCORED_FIVE_EXPERT_GATE',ds,origin,flush=True)
    df=pd.DataFrame(records);df.to_csv(out/'per_origin.csv',index=False);pd.DataFrame(strata).to_csv(out/'strata.csv',index=False);pd.DataFrame(daily).to_csv(out/'daily_metrics.csv',index=False);df.groupby(['dataset','arm'])[['rmsle','macro_stream_rmsle','mae_kw','rmse_kw']].mean().to_csv(out/'comparison.csv');write(out/'target_access.json',access)
    comparisons={}
    for arm in NEW:
        refs=['equal3_chronos','equal4','half_hurdle_equal4','hurdle']
        if arm!='equal5':refs+=['equal5']
        if arm=='conditional5':refs+=['global5','generic5','conditional4']
        if arm.startswith('no_'):refs+=['conditional5']
        if arm=='head_conditional5':refs+=['conditional5','head_generic5']
        if arm=='head_generic5':refs+=['generic5']
        comparisons[arm]={}
        for ref in refs:comparisons[arm][ref]={'main':contrast(out/'main',ref,arm)[0],'external':paired_block_bootstrap(errors[ref],errors[arm])}
    need(replays==35,'Incomplete control replay');verify(done['pins']);verify(r['pins'])
    write(out/'summary.json',{'status':'COMPLETE105_FIVE_EXPERT_GATING_AND_CONTROL_SCORES','release_sha256':digest,'new_model_fits':63,'replayed_control_scores':replays,'comparisons':comparisons,'all_predictions_before_scoring':True,'limits':r['limits'],'final_test_read':False,'primary_promoted':False})
    print('COMPLETE105_FIVE_EXPERT_GATING_AND_CONTROL_SCORES',flush=True)
if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1);a=argparse.ArgumentParser();a.add_argument('--sha256',required=True);x=a.parse_args();score(load_release(x.sha256),x.sha256)
