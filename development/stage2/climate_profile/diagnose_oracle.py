"""Optimistic descriptive convex oracle on reused development; NOT a fitted energy model."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import hashlib,json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parents[1]
BASE=RESEARCH/'experiments/meter_models_v1/dev_predictions.parquet'
PROFILE=HERE/'run_v1/dev_profiles.parquet'
DEST=HERE/'diagnostics/oracle_v1'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def oracle(y,b,c):
    error=b-y;delta=c-b
    denominator=float(delta@delta)
    raw=-float(error@delta)/denominator if denominator else 0.
    w=float(np.clip(raw,0,1));p=b+w*delta
    score=lambda pred:float(np.sqrt(np.mean(np.square(pred-y))))
    out={'n':len(y),'unconstrained_climate_weight':raw,'clipped_climate_weight':w,
         'baseline_rmsle':score(b),'pure_climate_rmsle':score(c),'optimistic_oracle_rmsle':score(p),
         'relative_gain_pct':100*(1-score(p)/score(b)),
         'sse_gradient_half_at_zero':float(error@delta),'squared_prediction_difference_sum':denominator}
    assert out['optimistic_oracle_rmsle']<=min(out['baseline_rmsle'],out['pure_climate_rmsle'])+1e-12
    if 0<w<1:assert abs(float((p-y)@delta))<=1e-7*max(1,denominator)
    return out

def main():
    if DEST.exists():raise RuntimeError('Refusing to overwrite oracle snapshot')
    base=pd.read_parquet(BASE,columns=['original_row_id','target_log','meter_lgb_clean'])
    profile=pd.read_parquet(PROFILE)
    assert np.array_equal(base.original_row_id.to_numpy(),profile.original_row_id.to_numpy())
    assert np.array_equal(base.target_log.to_numpy(),profile.target_log.to_numpy())
    assert profile.timestamp.min()>=pd.Timestamp('2016-07-01') and profile.timestamp.max()<pd.Timestamp('2016-09-01')
    y=base.target_log.to_numpy(dtype='float64');b=base.meter_lgb_clean.to_numpy(dtype='float64');c=profile.climate_profile_clean.to_numpy(dtype='float64')
    overall=oracle(y,b,c);weight=overall['clipped_climate_weight']
    combined=b+weight*(c-b)
    def describe(mask):
        yy=y[mask];eb=b[mask]-yy;ec=c[mask]-yy
        cov=float(np.mean((eb-eb.mean())*(ec-ec.mean())))
        vb=float(np.var(eb));vc=float(np.var(ec))
        return {'n':int(mask.sum()),'baseline_error_mean':float(eb.mean()),'climate_error_mean':float(ec.mean()),
            'baseline_error_variance_ddof0':vb,'climate_error_variance_ddof0':vc,
            'error_covariance_ddof0':cov,'error_correlation':cov/np.sqrt(vb*vc) if vb*vc>0 else None,
            'uncentered_error_cross_moment':float(np.mean(eb*ec)),
            'global_oracle_weight_applied_rmsle':float(np.sqrt(np.mean((combined[mask]-yy)**2))),
            'local_optimistic_oracle_NOT_model':oracle(yy,b[mask],c[mask])}
    strata={'zero':y==0,'positive':y>0}
    for month in (7,8):strata[f'month_{month:02}']=profile.timestamp.dt.month.to_numpy()==month
    for meter in range(4):
        m=profile.meter.to_numpy()==meter;strata[f'meter_{meter}']=m
        strata[f'meter_{meter}_zero']=m&(y==0);strata[f'meter_{meter}_positive']=m&(y>0)
    result={'status':'descriptive_optimistic_oracle_not_model_or_admission',
        'scope':'All reused July-August labels both choose and score each oracle weight. This is optimistic headroom, not valid held-out improvement.',
        'baseline':'Fixed stage1 meter_lgb_clean','expert':'Pure climate_profile_clean fitted only on authorized clean Jan-Jun sample',
        'formula':'p=(1-w)*baseline+w*climate, w=clip(-sum((baseline-y)*(climate-baseline))/sum((climate-baseline)^2),0,1)',
        'log_space':True,'overall':overall,'strata':{key:describe(mask) for key,mask in strata.items()},
        'sources_sha256':{str(p.relative_to(RESEARCH)):sha(p) for p in (BASE,PROFILE,Path(__file__))},
        'new_energy_models_fitted':False,'future_labels_accessed':False,
        'admission_requirement':'An eventual gate or blending weight must be learned from honest forward out-of-fold predictions and evaluated later; this full-development oracle cannot supply such evidence.'}
    DEST.mkdir(parents=True)
    (DEST/'oracle.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Optimistic development oracle: fixed tree + pure climate profile','',
        '**Descriptive headroom only.** The same development labels select and evaluate the convex weight. No new energy model was trained, and this is not admission evidence.','',
        f"Global climate weight: {weight:.8f}. RMSLE: baseline {overall['baseline_rmsle']:.9f}, pure climate {overall['pure_climate_rmsle']:.9f}, optimistic oracle {overall['optimistic_oracle_rmsle']:.9f} ({overall['relative_gain_pct']:.4f}% apparent gain).",'',
        '| Stratum | Rows | Error correlation | Local optimistic climate weight | Local optimistic gain % |','|---|---:|---:|---:|---:|']
    for key,row in result['strata'].items():
        local=row['local_optimistic_oracle_NOT_model'];lines.append(f"| {key} | {row['n']:,} | {row['error_correlation']:.6f} | {local['clipped_climate_weight']:.6f} | {local['relative_gain_pct']:.4f} |")
    lines.extend(['','Per-stratum weights are additional optimistic descriptive calculations, not a deployable gating rule. Differences in covariance do not identify a cause. Any proposed expert combination needs weights learned only on earlier, honest forward predictions and separately evaluated later.',''])
    (DEST/'oracle.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(overall,indent=2))
if __name__=='__main__':main()
