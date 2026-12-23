"""Post-hoc diagnostic: reuse exact frozen deltas on sampled and full native bases."""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='2'
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


if __name__=='__main__':
    dest=HERE/'density_diagnostic_v1'
    if dest.exists():raise RuntimeError('Refusing overwrite')
    fixed_path=HERE/'applied_native_v1/predictions_without_targets.parquet'
    fixed=pd.read_parquet(fixed_path,columns=['original_row_id','correction_C1','correction_C2','correction_C3'])
    sample_path=RESEARCH/'experiments/meter_models_v1/dev_predictions.parquet'
    sample=pd.read_parquet(sample_path,columns=['original_row_id','target_log','meter_lgb_clean'])
    np.testing.assert_array_equal(fixed.original_row_id,sample.original_row_id)
    raw=pd.read_parquet(RESEARCH/'data_cache/dev_month07_08.parquet',columns=['original_row_id','meter_reading','meter','timestamp'])
    np.testing.assert_array_equal(fixed.original_row_id,raw.original_row_id)
    target=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    np.testing.assert_array_equal(target,sample.target_log)
    base=sample.meter_lgb_clean.to_numpy(dtype='float64')
    score=lambda p:float(np.sqrt(np.mean((p-target)**2)))
    baseline=score(base)
    full=json.loads((HERE/'audit_native_v1/audit.json').read_text(encoding='utf-8'))
    records=[]
    for name in ('C1','C2','C3'):
        pred=np.maximum(base+fixed['correction_'+name].to_numpy(dtype='float64'),0.)
        rmsle=score(pred)
        full_rec=next(r for r in full['models'] if r['model']==name)
        records.append({'correction':name,'sample_baseline_rmsle':baseline,'sample_corrected_rmsle':rmsle,
            'sample_relative_improvement_pct':100*(1-rmsle/baseline),'full_baseline_rmsle':full['baseline_rmsle'],
            'full_corrected_rmsle':full_rec['rmsle'],'full_relative_improvement_pct':full_rec['relative_improvement_pct'],
            'full_minus_sample_correction_mse_effect':float((full_rec['rmsle']**2-full['baseline_rmsle']**2)-(rmsle**2-baseline**2))})
    all_worse=all(r['sample_relative_improvement_pct']<0 for r in records)
    result={'status':'PASS','scope':'Post-hoc development diagnostic chosen after full-fit calibration failure; no fit, no tuning, no new promotion.',
        'question':'Is a change in base training density necessary for the observed calibration failure at the same July cutoff?',
        'method':'Apply the EXACT already-saved target-independent July corrections unchanged to the immutable sampled native baseline. No unregistered column was passed into the validated production application wrapper.',
        'models':records,'sampled_base_all_three_also_worse':all_worse,
        'interpretation':'Failure also occurs for the sampled base, so training-density change alone cannot account for the result. This does not isolate season, fit-history length, or other temporal changes.' if all_worse else 'At least one sampled-base correction behaves differently; this post-hoc comparison does not establish the cause of transfer failure.',
        'input_sha256':{str(fixed_path):sha(fixed_path),str(sample_path):sha(sample_path)},
        'script_sha256':sha(Path(__file__)),'no_calibration_parameters_changed':True,'sealed_targets_accessed':False}
    dest.mkdir(parents=True)
    (dest/'diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(records).to_csv(dest/'comparison.csv',index=False)
    print(json.dumps(result,ensure_ascii=False,indent=2))
