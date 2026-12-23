"""No fits: fixed weather-support strata on complete, independently audited outputs."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2)
pa.set_io_thread_count(2)
HERE=Path(__file__).resolve().parent
OUT=HERE/'weather_residual_diagnostic_v1'
AUDIT=HERE/'rank1_output_audit/audit_v1/audit.json'
RANK=HERE/'rank1_comparator/run_v1'
BASE=HERE/'full_data_v1'
MASKS=HERE/'weather_support_diagnostic_v1/row_masks_v1'
PROTO=HERE/'weather_residual_protocol_v1.json'
MODEL='rank1_lgb_meter_static_gte_native_eval'
BASE_MODELS=['full_meter_lgb_native','full_meter_lgb_standard_clock_context']
META=['original_row_id','building_id','meter','site_id','timestamp']
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def stats(error,pairs):
    if len(error)==0:return dict(n=0,building_meter_pairs=0,SSE_log=0.0,RMSLE=None,bias_log=None,MAE_log=None)
    sq=np.square(error)
    return dict(n=len(error),building_meter_pairs=int(len(np.unique(pairs))),SSE_log=float(sq.sum()),
                RMSLE=float(np.sqrt(sq.mean())),bias_log=float(error.mean()),MAE_log=float(np.abs(error).mean()))
# An independent tiny arithmetic oracle for aggregation and sign convention.
toy=stats(np.array([-2.,1.,0.]),np.array([1,1,2]))
assert toy['SSE_log']==5 and toy['bias_log']==-1/3 and toy['MAE_log']==1 and toy['building_meter_pairs']==2
assert stats(np.array([]),np.array([]))['RMSLE'] is None
audit=read(AUDIT)
assert audit['status']=='PASS_COMPLETED_OUTPUT_AUDIT'
protocol=read(PROTO)
rm,bm,mm=read(RANK/'manifest.json'),read(BASE/'manifest.json'),read(MASKS/'manifest.json')
assert rm['status']=='completed' and rm['completed_meters']==[0,1,2,3]
assert bm['status']=='completed' and mm['status']=='completed'
assert read(MASKS/'checks.json')['status']=='PASS_COVARIATE_ONLY_ROW_MASKS'
assert sha(RANK/'dev_predictions.parquet')==rm['predictions_sha256']
assert sha(BASE/'dev_predictions.parquet')==bm['predictions_sha256']
maskpath=MASKS/'dev_weather_support_masks.parquet'
assert sha(maskpath)==mm['artifacts_sha256'][maskpath.name]
for p in (RANK/'dev_predictions.parquet',BASE/'dev_predictions.parquet'):
    assert sha(p)==audit['source_sha256'][str(p)]
paths=[Path(__file__),PROTO,AUDIT,RANK/'manifest.json',RANK/'dev_predictions.parquet',
       BASE/'manifest.json',BASE/'dev_predictions.parquet',MASKS/'manifest.json',MASKS/'checks.json',maskpath]
frozen={str(p):sha(p) for p in paths}
OUT.mkdir(exist_ok=False)
dump(OUT/'input_hashes_before.json',frozen)
r=pd.read_parquet(RANK/'dev_predictions.parquet',columns=META+['target_log',MODEL])
b=pd.read_parquet(BASE/'dev_predictions.parquet',columns=META+['target_log']+BASE_MODELS)
pd.testing.assert_frame_equal(r[META+['target_log']],b[META+['target_log']],check_exact=True)
assert len(r)==3460272 and r.original_row_id.is_unique
assert r.timestamp.ge(pd.Timestamp('2016-07-01')).all() and r.timestamp.lt(pd.Timestamp('2016-09-01')).all()
m=pd.read_parquet(maskpath)
assert len(m)==len(r) and m.original_row_id.is_unique
ix=pd.Index(m.original_row_id).get_indexer(r.original_row_id)
assert (ix>=0).all()
m=m.iloc[ix].reset_index(drop=True)
np.testing.assert_array_equal(m.original_row_id,r.original_row_id)
target=r.target_log.to_numpy(dtype='float64')
preds={MODEL:r[MODEL].to_numpy(dtype='float64'),**{name:b[name].to_numpy(dtype='float64') for name in BASE_MODELS}}
errors={name:v-target for name,v in preds.items()}
meters=r.meter.to_numpy()
pairs=r.building_id.to_numpy(dtype='int64')*4+meters
zero=target==0
domains={'all':np.ones(len(r),dtype=bool),**{f'meter{k}':meters==k for k in range(4)}}
actuals={'all':np.ones(len(r),dtype=bool),'recorded_zero':zero,'recorded_positive':~zero}
records=[]
overall={name:stats(e,pairs) for name,e in errors.items()}
for var in protocol['features']:
    col=m[var+'_support_status']
    assert col.notna().all() and set(col.unique())<=set(protocol['support'])
    partition=np.zeros(len(r),dtype='int8')
    for status in protocol['support']:
        support=col.eq(status).to_numpy()
        partition+=support
        for domain,dm in domains.items():
            for actual,am in actuals.items():
                select=support&dm&am
                for name,e in errors.items():
                    rec={'model':name,'feature':var,'support_status':status,'domain':domain,'actual_descriptor':actual}
                    rec.update(stats(e[select],pairs[select]))
                    records.append(rec)
    assert (partition==1).all()
frame=pd.DataFrame(records)
for name,e in errors.items():
    for var in protocol['features']:
        part=frame.loc[frame.model.eq(name)&frame.feature.eq(var)&frame.domain.eq('all')&frame.actual_descriptor.eq('all')]
        assert part.n.sum()==len(r)
        assert np.isclose(part.SSE_log.sum(),overall[name]['SSE_log'],rtol=1e-12,atol=1e-7)
        assert np.isclose((part.bias_log.fillna(0)*part.n).sum()/len(r),overall[name]['bias_log'],rtol=1e-12,atol=1e-10)
frame.to_csv(OUT/'fixed_strata.csv',index=False)
dump(OUT/'overall_metrics.json',overall)
# Focused lookup retains all methods/meters/outcome descriptors, no selected signs.
frame.loc[frame.feature.eq('air_temperature_mean_lag73')].to_csv(OUT/'lag73_all_strata.csv',index=False)
for path,digest in frozen.items():assert sha(Path(path))==digest,path
dump(OUT/'checks.json',dict(status='PASS_DESCRIPTIVE_WEATHER_RESIDUAL_DIAGNOSTIC',
     rows=len(r),fixed_rows_in_table=len(frame),all_raw_ids_retained=True,
     exact_model_metadata_targets=True,mask_id_reorder_verified=True,
     all_five_status_partition_conservation=True,SSE_and_signed_error_conservation=True,
     source_hashes_unchanged=True,fits=0,predictions_changed=False,sealed_labels_read=False,
     uncertainty='No subgroup inference; exploratory reused development, not a causal diagnosis.'))
dump(OUT/'manifest.json',dict(status='completed',source_sha256=frozen,
     artifacts_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}))
print(json.dumps({'status':'PASS_DESCRIPTIVE_WEATHER_RESIDUAL_DIAGNOSTIC','rows':len(r),'strata_records':len(frame)}))
