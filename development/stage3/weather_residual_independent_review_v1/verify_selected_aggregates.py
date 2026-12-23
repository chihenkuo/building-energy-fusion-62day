"""Independent selected recomputation of completed, authorized dev predictions."""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='2'
import sys
sys.dont_write_bytecode=True
import json
import hashlib
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(2);pa.set_io_thread_count(2)
HERE=Path(__file__).resolve().parent
STAGE3=HERE.parent
ROOT_RESULT=STAGE3/'weather_residual_diagnostic_v1'
RANK=STAGE3/'rank1_comparator/run_v1'
BASE=STAGE3/'full_data_v1'
MASK=STAGE3/'weather_support_diagnostic_v1/row_masks_v1'
META=['original_row_id','building_id','meter','site_id','timestamp']
MODELS=['rank1_lgb_meter_static_gte_native_eval','full_meter_lgb_native','full_meter_lgb_standard_clock_context']
FOCUS='air_temperature_mean_lag73'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def stat(e,pairs):
    if len(e)==0:return dict(n=0,building_meter_pairs=0,SSE_log=0.,RMSLE=np.nan,bias_log=np.nan,MAE_log=np.nan,
                            negative_error_n=0,positive_error_n=0,exact_error_n=0,negative_error_sum=0.,positive_error_sum=0.)
    square=float(np.dot(e,e))
    return dict(n=len(e),building_meter_pairs=len(set(int(x) for x in pairs)),SSE_log=square,
        RMSLE=float(np.sqrt(square/len(e))),bias_log=float(np.sum(e,dtype='float64')/len(e)),
        MAE_log=float(np.sum(np.abs(e),dtype='float64')/len(e)),
        negative_error_n=int((e<0).sum()),positive_error_n=int((e>0).sum()),exact_error_n=int((e==0).sum()),
        negative_error_sum=float(np.sum(e[e<0],dtype='float64')),positive_error_sum=float(np.sum(e[e>0],dtype='float64')))


def main():
    assert not (HERE/'checks.json').exists(),'Preserve previous independent review'
    audit_path=STAGE3/'rank1_output_audit/audit_v1/audit.json'
    assert read(audit_path)['status']=='PASS_COMPLETED_OUTPUT_AUDIT'
    assert read(RANK/'manifest.json')['completed_meters']==[0,1,2,3]
    for p in [RANK/'manifest.json',BASE/'manifest.json',MASK/'manifest.json',ROOT_RESULT/'manifest.json']:
        assert read(p)['status']=='completed'
    roots=read(ROOT_RESULT/'manifest.json')
    for name,h in roots['artifacts_sha256'].items():assert sha(ROOT_RESULT/name)==h
    for path,h in roots['source_sha256'].items():assert sha(Path(path))==h
    sources=[Path(__file__),ROOT_RESULT/'manifest.json',ROOT_RESULT/'fixed_strata.csv',ROOT_RESULT/'overall_metrics.json',
             STAGE3/'weather_residual_protocol_v1.json',audit_path,RANK/'dev_predictions.parquet',BASE/'dev_predictions.parquet',
             MASK/'dev_weather_support_masks.parquet',STAGE3/'literature_addendum_0814.json']
    frozen={str(p.resolve()):sha(p) for p in sources}
    dump(HERE/'input_hashes_before.json',frozen)
    table=pd.read_csv(ROOT_RESULT/'fixed_strata.csv')
    overall=read(ROOT_RESULT/'overall_metrics.json')
    assert len(table)==900
    keys=['model','feature','support_status','domain','actual_descriptor']
    assert not table.duplicated(keys).any()
    lookup=table.set_index(keys)
    for _,r in table.iterrows():
        if r.n:
            assert np.isclose(r.RMSLE*r.RMSLE*r.n,r.SSE_log,rtol=1e-12,atol=1e-7)
        else:
            assert r.SSE_log==0 and pd.isna(r.RMSLE) and pd.isna(r.bias_log) and pd.isna(r.MAE_log)
    # Disjoint zero/positive and meter partitions must conserve count, SSE and
    # signed/absolute error. Pair counts do not add across outcome partitions.
    for dims,g in table.groupby(['model','feature','support_status','domain']):
        allrow=g.loc[g.actual_descriptor.eq('all')].iloc[0]
        parts=g.loc[~g.actual_descriptor.eq('all')]
        assert parts.n.sum()==allrow.n
        assert np.isclose(parts.SSE_log.sum(),allrow.SSE_log,rtol=1e-12,atol=1e-7)
        for col in ['bias_log','MAE_log']:
            assert np.isclose((parts[col].fillna(0)*parts.n).sum(),0 if allrow.n==0 else allrow[col]*allrow.n,rtol=1e-12,atol=1e-7)
    for dims,g in table.groupby(['model','feature','support_status','actual_descriptor']):
        allrow=g.loc[g.domain.eq('all')].iloc[0];parts=g.loc[~g.domain.eq('all')]
        assert parts.n.sum()==allrow.n
        assert np.isclose(parts.SSE_log.sum(),allrow.SSE_log,rtol=1e-12,atol=1e-7)
    for (model,feature),g in table.loc[table.domain.eq('all')&table.actual_descriptor.eq('all')].groupby(['model','feature']):
        assert g.n.sum()==3460272
        assert np.isclose(g.SSE_log.sum(),overall[model]['SSE_log'],rtol=1e-12,atol=1e-7)
    assert stat(np.array([-2.,1.,0.]),np.array([7,7,8]))['bias_log']==-1/3
    # Project only completed, explicitly authorized July-August saved outputs.
    readlog=[]
    def project(path,columns):
        t=pq.read_table(path,columns=columns,use_threads=False)
        assert t.column_names==columns
        readlog.append(dict(path=str(path),columns=columns,rows=t.num_rows))
        return t.to_pandas(use_threads=False)
    r=project(RANK/'dev_predictions.parquet',META+['target_log',MODELS[0]])
    b=project(BASE/'dev_predictions.parquet',META+['target_log']+MODELS[1:])
    pd.testing.assert_frame_equal(r[META+['target_log']],b[META+['target_log']],check_exact=True)
    assert len(r)==3460272 and r.original_row_id.is_unique
    assert r.timestamp.ge(pd.Timestamp('2016-07-01')).all() and r.timestamp.lt(pd.Timestamp('2016-09-01')).all()
    m=project(MASK/'dev_weather_support_masks.parquet',['original_row_id',FOCUS+'_support_status'])
    assert len(m)==len(r) and m.original_row_id.is_unique
    ix=pd.Index(m.original_row_id).get_indexer(r.original_row_id);assert (ix>=0).all()
    np.testing.assert_array_equal(m.original_row_id.to_numpy()[ix],r.original_row_id)
    supports=m[FOCUS+'_support_status'].to_numpy()[ix]
    y=r.target_log.to_numpy(dtype='float64');assert np.isfinite(y).all() and (y>=0).all()
    meter=r.meter.to_numpy();pairs=r.building_id.to_numpy(dtype='int64')*4+meter
    actual={'all':np.ones(len(y),bool),'recorded_zero':y==0,'recorded_positive':y>0}
    domains={'all':np.ones(len(y),bool),**{f'meter{k}':meter==k for k in range(4)}}
    records=[]
    for name in MODELS:
        prediction=(r if name==MODELS[0] else b)[name].to_numpy(dtype='float64')
        assert np.isfinite(prediction).all() and (prediction>=0).all()
        error=prediction-y
        for support in ['within_minmax','above_max']:
            for domain,dm in domains.items():
                for descriptor,am in actual.items():
                    chosen=(supports==support)&dm&am
                    result=stat(error[chosen],pairs[chosen])
                    ref=lookup.loc[(name,FOCUS,support,domain,descriptor)]
                    for col in ['n','building_meter_pairs']:assert result[col]==ref[col]
                    for col in ['SSE_log','RMSLE','bias_log','MAE_log']:
                        assert np.isclose(result[col],ref[col],rtol=1e-12,atol=1e-8,equal_nan=True),(name,support,domain,descriptor,col)
                    assert result['negative_error_n']+result['positive_error_n']+result['exact_error_n']==result['n']
                    records.append(dict(model=name,feature=FOCUS,support_status=support,domain=domain,
                        actual_descriptor=descriptor,**result))
    results=pd.DataFrame(records);results.to_csv(HERE/'recomputed_lag73_strata.csv',index=False)
    decomposition=[]
    for (name,status,domain),g in results.groupby(['model','support_status','domain'],sort=False):
        a=g.loc[g.actual_descriptor.eq('all')].iloc[0]
        z=g.loc[g.actual_descriptor.eq('recorded_zero')].iloc[0]
        p=g.loc[g.actual_descriptor.eq('recorded_positive')].iloc[0]
        zero_bias=float(z.n*z.bias_log/a.n) if a.n else np.nan
        positive_bias=float(p.n*p.bias_log/a.n) if a.n else np.nan
        assert np.isclose(zero_bias+positive_bias,a.bias_log,rtol=1e-12,atol=1e-12,equal_nan=True)
        decomposition.append(dict(model=name,support_status=status,domain=domain,n_all=int(a.n),n_zero=int(z.n),n_positive=int(p.n),
            zero_fraction=z.n/a.n,zero_SSE=z.SSE_log,positive_SSE=p.SSE_log,all_SSE=a.SSE_log,
            zero_SSE_share=z.SSE_log/a.SSE_log,positive_SSE_share=p.SSE_log/a.SSE_log,
            RMSLE_all=a.RMSLE,RMSLE_zero=z.RMSLE,RMSLE_positive=p.RMSLE,
            bias_all=a.bias_log,bias_zero=z.bias_log,bias_positive=p.bias_log,
            zero_contribution_to_all_bias=zero_bias,positive_contribution_to_all_bias=positive_bias))
    dec=pd.DataFrame(decomposition);dec.to_csv(HERE/'zero_sse_bias_decomposition.csv',index=False)
    dump(HERE/'projection_read_log.json',readlog)
    for path,h in frozen.items():assert sha(path)==h,path
    checks=dict(status='PASS_INDEPENDENT_WEATHER_RESIDUAL_REVIEW',
        rows=3460272,all_900_strata_arithmetic_and_disjoint_conservation_checked=True,
        strata_recomputed_from_completed_predictions=len(records),models=MODELS,
        exact_ID_metadata_target_alignment=True,lag73_mask_exact_ID_reorder=True,
        float64_native_log_errors=True,zero_positive_SSE_and_bias_identity=True,
        signed_error_definition='prediction_log minus target_log; positive means overprediction',
        input_hashes_unchanged=True,authorized_targets_read='Saved July-August target_log from completed audited predictions only',
        original_energy_caches_opened=False,sealed_labels_read=False,model_fits=0,predictions_changed=False,
        oracle_routing=False,novelty_or_SOTA_claim=False,thread_ceiling=2)
    dump(HERE/'checks.json',checks)
    print(json.dumps(checks),flush=True)
    print(dec.loc[dec.domain.eq('all')].to_string(index=False),flush=True)


if __name__=='__main__':main()
