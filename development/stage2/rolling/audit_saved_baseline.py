"""Independent saved rolling predictions versus original projected score targets."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import hashlib,json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
pa.set_cpu_count(2);pa.set_io_thread_count(2)
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parents[1]
RUN=HERE/'baseline_v1';OUT=HERE/'baseline_independent_audit_v1'
NAME='meter_lgb_forward_baseline'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    if OUT.exists():raise RuntimeError('Refusing overwrite')
    manifest=json.loads((RUN/'manifest.json').read_text(encoding='utf-8'));assert manifest['status']=='completed'
    definitions=json.loads((HERE/'origins_v1/protocol.json').read_text(encoding='utf-8'))['origin_definitions']
    legacy=json.loads((HERE/'baseline_legacy_strata_v1/legacy_strata.json').read_text(encoding='utf-8'))
    records=[]
    for definition in definitions:
        name=definition['name'];folder=RUN/name
        local=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        assert sha(folder/'manifest.json')==manifest['origin_manifest_sha256'][name]
        for filename,digest in local['artifacts_sha256'].items():assert sha(folder/filename)==digest
        ids=np.load(HERE/'origins_v1'/name/'score_row_ids.npy',allow_pickle=False)
        raw=ds.dataset(RESEARCH/'data_cache/train_month01_06.parquet').to_table(
            columns=['original_row_id','building_id','meter','site_id','timestamp','meter_reading'],
            filter=ds.field('original_row_id').isin(ids)).to_pandas().sort_values('original_row_id').reset_index(drop=True)
        saved=pd.read_parquet(folder/'score_predictions.parquet')
        np.testing.assert_array_equal(raw.original_row_id.to_numpy(),ids)
        for col in ['original_row_id','building_id','meter','site_id','timestamp']:
            np.testing.assert_array_equal(raw[col].to_numpy(),saved[col].to_numpy())
        assert set(raw.timestamp.dt.month.unique())=={definition['score_month']}
        y32=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
        y64=np.log1p(raw.meter_reading.to_numpy(dtype='float64'))
        np.testing.assert_array_equal(y32,saved.target_log.to_numpy(dtype='float64'))
        p=saved[NAME].to_numpy(dtype='float64');assert np.isfinite(p).all() and (p>=0).all()
        sq=(y32-p)**2;value=float(np.sqrt(sq.mean()))
        recorded=json.loads((folder/'results.json').read_text(encoding='utf-8'))[0]
        assert abs(value-recorded['rmsle'])<1e-12
        parts=legacy['origins'][name]['legacy_strata']
        masks={'building_1099':raw.building_id.eq(1099).to_numpy(),
            'early_meter0_building_le104':(raw.building_id.le(104)&raw.meter.eq(0)&raw.timestamp.lt(pd.Timestamp('2016-05-20'))).to_numpy()}
        masks['remainder']=~(masks['building_1099']|masks['early_meter0_building_le104'])
        for group,mask in masks.items():
            assert int(mask.sum())==parts[group]['n']
            assert np.isclose(sq[mask].sum(),parts[group]['sse'],rtol=1e-12,atol=1e-6)
        assert sum(int(m.sum()) for m in masks.values())==len(raw)
        assert np.isclose(sum(sq[m].sum() for m in masks.values()),sq.sum(),rtol=1e-12)
        meters=raw.meter.to_numpy()
        for meter in range(4):assert abs(float(np.sqrt(sq[meters==meter].mean()))-recorded['by_meter'][str(meter)])<1e-12
        records.append({'origin':name,'rows':len(raw),'rmsle_recomputed_float64_errors':value,
            'rmsle_with_float64_log_of_cached_reading':float(np.sqrt(np.mean((y64-p)**2))),
            'max_abs_log_precision_difference':float(np.max(np.abs(y64-y32))),
            'prediction_sha256':sha(folder/'score_predictions.parquet'),
            'all_origin_artifact_hashes_valid':True,'raw_target_and_all_identity_fields_exact':True,
            'score_month_exact':True,'legacy_group_counts_and_sse_reconciled':True})
    OUT.mkdir()
    result={'status':'passed','run_manifest_sha256':sha(RUN/'manifest.json'),'script_sha256':sha(Path(__file__)),
        'registry_sha256':sha(HERE/'baseline_registry_v1.json'),'models_refitted':0,
        'target_scope':'Only exact April/May/June score IDs, projected from January-June cache. No July or later cache read.',
        'origins':records}
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
