"""Replay all completed nested sample-size screens. No fits or new target periods."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from common import *
import datetime

def main():
    sources=[('gpu_v1/summary.json','prepared_v1',44),
             ('cpu_recovery_v2/matched_summary.json','prepared_v1',16),
             ('scaling_v1/summary.json','scaling_v1/prepared_v1',40),
             ('cpu_recovery_v2/scaling_summary.json','scaling_v1/prepared_v1',8)]
    dest=HERE/'scaling_complete_review_v1';dest.mkdir(exist_ok=False)
    pins={};records=[];strata=[];predictions={};targets={};metas={}
    for rel in ['prepared_v1','scaling_v1/prepared_v1']:
        p=HERE/rel/'manifest.json';m=read(p);verify(m['artifact_pins']);pins[str(p)]=sha(p)
    for meter in range(4):
        old=HERE/'prepared_v1'/f'meter{meter}';big=HERE/'scaling_v1/prepared_v1'/f'meter{meter}'
        for role in ['train','early','eval']:
            a=pd.read_parquet(old/(role+'_metadata.parquet'));b=pd.read_parquet(big/(role+'_metadata.parquet'))
            pd.testing.assert_frame_equal(a,b.iloc[:len(a)].reset_index(drop=True))
            np.testing.assert_array_equal(np.load(old/(role+'_target.npy')),np.load(big/(role+'_target.npy'))[:len(a)])
        targets[meter]=np.load(old/'eval_target.npy').astype('float64');metas[meter]=pd.read_parquet(old/'eval_metadata.parquet')
    for rel,prepared,expected in sources:
        summary=read(HERE/rel);pins[str(HERE/rel)]=sha(HERE/rel);need(len(summary['results'])==expected,'Wrong job inventory')
        for job in summary['results']:
            need(job['status']=='COMPLETE','Incomplete source job');out=Path(job['path']);result_path=out/'result.json'
            need(sha(result_path)==job['result_sha256'],'Changed result receipt');r=read(result_path)
            need(sha(out/'predictions.parquet')==r['predictions_sha256'],'Changed saved prediction')
            family=job['family'];size=int(job['size']);meter=int(job['meter']);key=(family,size,meter)
            need(key not in predictions,'Duplicate job key');p=pd.read_parquet(out/'predictions.parquet')
            meta=metas[meter];pd.testing.assert_frame_equal(p[meta.columns],meta)
            y=targets[meter];pred=np.maximum(p.prediction_log.to_numpy(dtype='float64'),0);se=(y-pred)**2
            train=pd.read_parquet(HERE/prepared/f'meter{meter}/train_metadata.parquet').iloc[:size]
            actual=metrics(y,pred,meta,train)
            for name in ['rmsle','macro_stream_rmsle']:np.testing.assert_allclose(actual[name],r['metrics'][name],rtol=1e-12,atol=1e-12)
            for name in ['seen_stream','unseen_stream','zero','positive']:
                need(actual[name]['n']==r['metrics'][name]['n'],'Stratum count mismatch')
                if actual[name]['n']:
                    np.testing.assert_allclose(actual[name]['rmsle'],r['metrics'][name]['rmsle'],rtol=1e-12,atol=1e-12)
                    strata.append({'family':family,'train_rows_per_meter':size,'meter':meter,'stratum':name,'n':actual[name]['n'],'sse':actual[name]['rmsle']**2*actual[name]['n']})
            details=r['details'];cap=details.get('cap_binding')
            if (out/'training_curve.json').exists():
                curve=read(out/'training_curve.json');need(len(curve)==details['epochs_run'],'Epoch receipt mismatch')
                need(min(curve,key=lambda x:x['early_rmsle'])['epoch']==details['best_epoch'],'Wrong selected epoch')
                need(details['checkpoint_roundtrip_exact'],'Checkpoint parity failed')
            records.append({'family':family,'train_rows_per_meter':size,'meter':meter,'evaluation_rows':len(y),'sse':float(se.sum()),'rmsle':actual['rmsle'],'macro_stream_rmsle':actual['macro_stream_rmsle'],'worker_wall_seconds':r['wall_seconds'],'model_artifact_bytes':r['model_artifact_bytes'],'cap_binding':cap,'GPU_used':r['GPU_used'],'result_path':str(result_path)})
            predictions[key]=pred
    f=pd.DataFrame(records);f.to_csv(dest/'per_meter.csv',index=False);ss=pd.DataFrame(strata);ss.to_csv(dest/'per_meter_strata.csv',index=False)
    pooled=[]
    for (family,size),g in f.groupby(['family','train_rows_per_meter']):
        need(set(g.meter)=={0,1,2,3} and g.evaluation_rows.eq(2048).all(),'Not balanced four-meter sample')
        pooled.append({'family':family,'train_rows_per_meter':int(size),'evaluation_rows':int(g.evaluation_rows.sum()),'equal_meter_pooled_rmsle':float(np.sqrt(g.sse.sum()/g.evaluation_rows.sum())),'mean_meter_macro_stream_rmsle':float(g.macro_stream_rmsle.mean()),'worker_wall_seconds_sum':float(g.worker_wall_seconds.sum()),'model_artifact_mib_sum':float(g.model_artifact_bytes.sum()/1024**2),'cap_binding_jobs':int(g.cap_binding.eq(True).sum())})
    comparison=pd.DataFrame(pooled).sort_values(['train_rows_per_meter','equal_meter_pooled_rmsle']);comparison.to_csv(dest/'comparison.csv',index=False)
    sg=ss.groupby(['family','train_rows_per_meter','stratum'])[['n','sse']].sum().reset_index();sg['rmsle']=np.sqrt(sg.sse/sg.n);sg.to_csv(dest/'pooled_strata.csv',index=False)
    changes=[]
    for family,g in comparison.groupby('family'):
        g=g.sort_values('train_rows_per_meter');small=g.iloc[0]
        for row in g.iloc[1:].itertuples():
            changes.append({'family':family,'from_rows':int(small.train_rows_per_meter),'to_rows':row.train_rows_per_meter,'relative_rmsle_reduction_pct':100*(1-row.equal_meter_pooled_rmsle/small.equal_meter_pooled_rmsle)})
    pd.DataFrame(changes).to_csv(dest/'scaling_changes.csv',index=False)
    # Descriptive error complementarity only: no weights fitted or new ensembles selected.
    pairs=[]
    for size in [512,4096,65536]:
        families=sorted(set(f.loc[f.train_rows_per_meter.eq(size),'family']))
        errors={a:np.concatenate([predictions[a,size,m]-targets[m] for m in range(4)]) for a in families}
        for i,a in enumerate(families):
            for b in families[i+1:]:
                pairs.append({'train_rows_per_meter':size,'family_a':a,'family_b':b,'error_correlation':float(np.corrcoef(errors[a],errors[b])[0,1]),'opposite_error_sign_fraction':float(np.mean(errors[a]*errors[b]<0))})
    pd.DataFrame(pairs).to_csv(dest/'error_complementarity.csv',index=False)
    need(len(f)==108 and len(comparison)==27,'Wrong final inventory')
    write(dest/'summary.json',{'status':'PASS108_COMPLETED_SCREEN_PREDICTION_METRIC_AND_NESTED_COHORT_REPLAY','created_at':datetime.datetime.now().astimezone().isoformat(),'jobs':len(f),'complete_model_size_configurations':len(comparison),'pins':pins,'script_sha256':sha(Path(__file__)),'new_fits':0,'evaluation_period':'2016-06-03 through2016-06-30; reused pre-July development sample','independent_final_test':False,'primary_promoted':False,'limitations':['2048 evaluation rows per meter; pooled score weights four meters equally, not original prevalence.','Single seed; descriptive scaling changes do not quantify training randomness.','Foundation context size max4096; neural/tree max65536; compare equal sizes for controlled model ranking.','Worker time mixes hardware and loading; not a normalized speed benchmark.','Training seen/unseen categories change with training size.','Model and pretrained-data overlap remain protocol-dependent.','No full-data or cross-dataset superiority demonstrated by these screens.']})
    print(comparison.to_string(index=False),flush=True)
if __name__=='__main__':main()
