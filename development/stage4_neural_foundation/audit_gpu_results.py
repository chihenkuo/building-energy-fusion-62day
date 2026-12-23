"""Recalculate GPU screen metrics from saved predictions and fixed cohort labels."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import datetime
from common import *

def main():
    root=HERE/'gpu_v1';summary=read(root/'summary.json');need(summary['jobs_completed']==44,'GPU screen incomplete')
    manifest=read(HERE/'prepared_v1/manifest.json');verify(manifest['artifact_pins']);records=[]
    for job in summary['results']:
        out=Path(job['path']);need(sha(out/'result.json')==job['result_sha256'],'Changed result')
        result=read(out/'result.json');need(result['GPU_used'] and not result['outer_targets_read'],'Wrong execution scope')
        need(sha(out/'predictions.parquet')==result['predictions_sha256'],'Changed predictions')
        base=HERE/'prepared_v1'/f"meter{job['meter']}";meta=pd.read_parquet(base/'eval_metadata.parquet');train=pd.read_parquet(base/'train_metadata.parquet').iloc[:job['size']]
        p=pd.read_parquet(out/'predictions.parquet');y=np.load(base/'eval_target.npy',allow_pickle=False)
        pd.testing.assert_frame_equal(meta,p[meta.columns]);pred=np.maximum(p.prediction_log.to_numpy(dtype='float64'),0)
        se=(pred-y.astype('float64'))**2;rmsle=float(np.sqrt(np.mean(se)))
        need(abs(rmsle-result['metrics']['rmsle'])<1e-12,'RMSLE replay mismatch')
        keys=list(zip(meta.building_id,meta.meter));macro=float(pd.DataFrame({'key':keys,'se':se}).groupby('key').se.mean().pow(.5).mean())
        need(abs(macro-result['metrics']['macro_stream_rmsle'])<1e-12,'Macro RMSLE replay mismatch')
        if (out/'training_curve.json').exists():
            curve=read(out/'training_curve.json');details=result['details']
            need(len(curve)==details['epochs_run'] and details['checkpoint_roundtrip_exact'],'Epoch/checkpoint audit failed')
            best=min(curve,key=lambda v:v['early_rmsle']);need(best['epoch']==details['best_epoch'],'Wrong early-stopping epoch')
        records.append({'family':job['family'],'train_rows':job['size'],'meter':job['meter'],'evaluation_rows':len(y),'squared_error_sum':float(se.sum()),'rmsle':rmsle,'macro_stream_rmsle':macro,'wall_seconds':result['wall_seconds']})
    frame=pd.DataFrame(records);dest=root/'independent_review_v1';dest.mkdir(exist_ok=False);frame.to_csv(dest/'per_meter.csv',index=False)
    grouped=[]
    for (family,size),g in frame.groupby(['family','train_rows']):
        need(set(g.meter)=={0,1,2,3},'Incomplete four-meter aggregation')
        grouped.append({'family':family,'train_rows_per_meter':int(size),'equal_meter_pooled_rmsle':float(np.sqrt(g.squared_error_sum.sum()/g.evaluation_rows.sum())),
            'unweighted_meter_mean_macro_stream_rmsle':float(g.macro_stream_rmsle.mean()),'wall_seconds_sum':float(g.wall_seconds.sum())})
    pd.DataFrame(grouped).sort_values(['train_rows_per_meter','equal_meter_pooled_rmsle']).to_csv(dest/'sampled_comparison.csv',index=False)
    write(dest/'review.json',{'status':'PASS_44_GPU_SAVED_PREDICTION_AND_CHECKPOINT_RECEIPT_REPLAY','created_at':datetime.datetime.now().astimezone().isoformat(),
        'jobs':len(records),'summary_sha256':sha(root/'summary.json'),'comparisons':grouped,
        'limitations':['Same reused pre-July development sample, not independent final validation.','Do not compare512foundation directly with4096neural as equal-data ranking.','Matched trees16jobs remain queued.','One seed and compact fixed architectures; no exhaustive or SOTA claim.'],
        'final_test_read':False,'primary_promoted':False})
    print(pd.DataFrame(grouped).sort_values(['train_rows_per_meter','equal_meter_pooled_rmsle']).to_string(index=False))

if __name__=='__main__':main()
