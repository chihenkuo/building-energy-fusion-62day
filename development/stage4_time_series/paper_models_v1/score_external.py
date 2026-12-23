import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,datetime
from pathlib import Path
EXT=Path(__file__).resolve().parent
sys.path.insert(0,str(EXT.parent))
from panel import *
SOURCE=RESEARCH/'external_candidates/cu_bems'
sys.path.insert(0,str(SOURCE))
from monthly_target_store import metadata_grid
from external_metrics import score_observations,equal_origin_primary
from score_external import load_score_targets
from paired_block_bootstrap import paired_block_bootstrap

def main():
    release=read(EXT/'release_v1.json');need(release['pins'][str(Path(__file__).resolve())]==sha(__file__),'Scorer changed after freeze')
    verify(release['pins']);completed=read(EXT/'predictions_summary_v1.json');need(completed['completed_jobs']==completed['planned_jobs']==96,'Incomplete TSLib expansion predictions')
    binding=SOURCE/'local_calendar_temperature_v1/release_v1.json';need(sha(binding)=='d11bc179eccacbd50e74fb4baa3d1a39703b9aa4c7ff232ad23de97ab4ef3d3c','Changed references')
    r=read(binding)
    for f in ['external_metrics.py','score_external.py','monthly_target_store.py','paired_block_bootstrap.py']:
        p=SOURCE/f;need(sha(p)==r['source_sha256'][str(p.resolve())],'Changed independent scorer')
    contract=read(r['contract']);origins=['2019-01-01','2019-04-01','2019-07-01','2019-10-01']
    families=['ConvTimeNet','TimeMAE_scratch','TimeMAE_SSL','TimeMAE_scratch400'];old=read(r['original_per_origin_metrics'])
    dest=EXT/'external_scoring_v1';dest.mkdir(exist_ok=False);reports={k:[] for k in ['reference','seasonal']+families};errors={k:{} for k in reports};access={}
    for origin in origins:
        meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON));predictions={}
        for method in ['reference','seasonal']:
            item=next(x for x in r['references'] if x['origin']==origin and x['method']==method);need(sha(item['path'])==item['sha256'],'Changed baseline')
            predictions[method]=pd.read_csv(item['path'],float_precision='round_trip');np.testing.assert_array_equal(predictions[method].row_id,meta.row_id)
        for family in families:
            frames=[]
            for meter in range(3):
                out=EXT/'runs/run_v1/external'/f'{origin}_{family}_meter{meter}';receipt=read(out/'result.json');need(receipt['details']['checkpoint_reload_prediction_verified'],'Unverified checkpoint');verify(receipt['artifact_pins'])
                need(not receipt['outer_target_values_read'] and receipt['family']==family and receipt['meter']==meter,'Wrong model boundary')
                frames.append(pd.read_parquet(out/'predictions_with_fallback_required.parquet'))
            p=pd.concat(frames,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
            np.testing.assert_array_equal(p.original_row_id,meta.row_id);eligible=p.sequence_eligible.to_numpy()
            need(p.loc[eligible,'prediction_log'].notna().all() and p.loc[~eligible,'prediction_log'].isna().all(),'Wrong fallback pattern')
            values=np.where(eligible,p.prediction_log,predictions['reference'].prediction_log)
            need(np.isfinite(values).all(),'Invalid full-grid prediction')
            predictions[family]=pd.DataFrame({'row_id':meta.row_id,'prediction_log':values})
        # All96prediction jobs completed and all six systems for this origin now have aligned predictions.
        target,access[origin]=load_score_targets(r['stores'],contract,origin=origin)
        for method,p in predictions.items():
            report,rows=score_observations(meta,target,p);report['origin']=origin;reports[method].append(report);errors[method][origin]=rows
            if method in ['reference','seasonal']:
                previous=next(v for v in old[method] if v['origin']==origin)
                for k in ['n','rmsle_kw','macro_stream_rmsle_kw','mae_kw','rmse_kw','missing_target_rows']:np.testing.assert_allclose(report[k],previous[k],rtol=1e-11,atol=1e-11)
        print('SCORED_EXTERNAL_ORIGIN',origin,flush=True)
    summary={k:{'equal_origin_rmsle_kw':equal_origin_primary(v),'equal_origin_macro_stream_rmsle_kw':float(np.mean([z['macro_stream_rmsle_kw'] for z in v])),
        'equal_origin_mae_kw':float(np.mean([z['mae_kw'] for z in v])),'equal_origin_rmse_kw':float(np.mean([z['rmse_kw'] for z in v]))} for k,v in reports.items()}
    comparisons={}
    for f in families:
        comparisons[f]={k:paired_block_bootstrap(errors[k],errors[f]) for k in ['reference','seasonal']}
    write(dest/'per_origin_metrics.json',reports);write(dest/'target_access_receipts.json',access)
    write(dest/'summary.json',{'status':'COMPLETE_EXTERNAL_PAPER_MODEL_REPLICATION','equal_origin_metrics':summary,'comparisons':comparisons,
        'all96prediction_jobs_preceded_target_scoring':True,'existing_reference_scores_replayed':True,'physical_buildings':1,
        'scope':'Same fixed methods refitted to external history, not unchanged-weight transfer. External observations were previously inspected in earlier project stages.',
        'pretraining_provenance':'Inspect companion review; independence of checkpoint pretraining data is not guaranteed.','novelty_claim':False,'primary_promoted':False,'final_test_read':False})
    pd.DataFrame([{'method':k,**v} for k,v in summary.items()]).to_csv(dest/'comparison.csv',index=False)
    print('COMPLETE_EXTERNAL_SEQUENCE_SCORING',flush=True)

if __name__=='__main__':main()
