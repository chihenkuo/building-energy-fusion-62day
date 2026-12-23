"""Meaningful synthetic fixtures for the unlaunched independent scorer."""
from pathlib import Path
from datetime import datetime
import json,hashlib
import numpy as np
import pandas as pd
import score_kernel_v2 as s

ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def fixture(dataset,origin):
    n=3*1488;ids=(1<<48)+np.arange(n,dtype='int64')*7+29
    meta=pd.DataFrame({'original_row_id':ids,'building_id':np.repeat([0,1,2],1488),
                      'meter':0,'site_id':np.repeat([0,0,1],1488),
                      'timestamp':np.tile(pd.date_range(origin,periods=1488,freq='h'),3)})[s.META]
    native=np.repeat(np.array([0.,3.,8.]),1488)
    pred=meta.copy();pred['prediction_log']=np.log1p(native.astype('float32')).astype('float64')+.5
    native[::11]=np.nan
    truth=meta.copy();truth['target_native']=native
    return meta,pred,truth

def main():
    cases=[];rejections=[]
    def reject(label,fn):
        try:fn()
        except (ValueError,AssertionError):rejections.append(label)
        else:raise AssertionError('Invalid fixture accepted: '+label)
    for dataset,origin in [('bdg2017','2017-01-01'),('cofactor2021','2021-01-01')]:
        meta,pred,truth=fixture(dataset,origin)
        def run(m=meta,p=pred,t=truth,unit=s.UNITS[dataset]):
            return s.score(m,p,t,dataset=dataset,origin=origin,target_unit=unit)
        metric,groups=run(meta.sample(frac=1,random_state=3),pred.sample(frac=1,random_state=4),truth.sample(frac=1,random_state=5))
        observed=int(truth.target_native.notna().sum());missing=len(meta)-observed
        np.testing.assert_allclose([metric['rmsle'],metric['macro_stream_rmsle'],metric['sse']],
                                   [.5,.5,.25*observed],rtol=0,atol=1e-12)
        assert metric['missing_target_rows']==missing and metric['metadata_rows']==len(meta)
        assert metric['strata']['zero']['n']==int((truth.target_native==0).sum())
        assert metric['strata']['zero']['n']+metric['strata']['positive']['n']==observed
        np.testing.assert_allclose(sum(v['sse'] for k,v in metric['strata'].items() if k.startswith('horizon')),metric['sse'],atol=1e-12)
        np.testing.assert_allclose(groups.sse.sum(),metric['sse'],atol=1e-12)
        cases.append(dict(dataset=dataset,synthetic_rows=len(meta),observed=observed,missing=missing,
                          expected_and_observed_rmsle=metric['rmsle']))
        reject(dataset+':missing_prediction_even_on_missing_truth',lambda:run(p=pred.iloc[1:]))
        bad=pred.copy();bad.loc[0,'prediction_log']=np.nan
        reject(dataset+':nonfinite_prediction_on_missing_truth',lambda:run(p=bad))
        reject(dataset+':missing_metadata_row',lambda:run(m=meta.iloc[1:],p=pred.iloc[1:],t=truth.iloc[1:]))
        reject(dataset+':duplicate_prediction',lambda:run(p=pd.concat([pred.iloc[:-1],pred.iloc[:1]],ignore_index=True)))
        for value,label in [(-1.,'negative_target'),(np.inf,'infinite_target')]:
            bad=truth.copy();bad.loc[1,'target_native']=value
            reject(dataset+':'+label,lambda:run(t=bad))
        bad=truth.copy();bad.loc[1,'building_id']=9
        reject(dataset+':metadata_mismatch',lambda:run(t=bad))
        bad=meta.copy();bad.loc[0,'timestamp']=pd.Timestamp(origin)+pd.Timedelta(hours=1488)
        reject(dataset+':right_boundary',lambda:run(m=bad))
        bad=truth.copy();bad.target_native=np.nan
        reject(dataset+':all_missing_targets',lambda:run(t=bad))
        reject(dataset+':unit_mismatch',lambda:run(unit='unconverted_Wh'))
        # Equal-origin primary must not silently become a pooled-row metric.
        later=dict(metric,origin=origin[:5]+'04-01',rmsle=1.5,observed_rows=999999)
        score=s.equal_origin_mean([metric,later],dataset=dataset,expected_origins=[origin,later['origin']])
        assert score==1.
        reject(dataset+':incomplete_origin_roster',lambda:s.equal_origin_mean([metric],dataset=dataset,expected_origins=[origin,later['origin']]))
        reject(dataset+':duplicate_origin_roster',lambda:s.equal_origin_mean([metric,metric],dataset=dataset,expected_origins=[origin,later['origin']]))
    # Fractional kWh exposes the COFACTOR log-rounding mismatch that integer-only
    # fixtures cannot detect. Expressions reproduce each original scorer exactly.
    fractional=np.array([0.,0.001,0.1,1.001,499./24,19.1234567,1000000.0009])
    old_bdg=np.log1p(fractional.astype('float32')).astype('float64')
    old_cof=np.log1p(fractional).astype('float32').astype('float64')
    assert np.any(old_bdg!=old_cof)
    np.testing.assert_array_equal(s.primary_transform(fractional,'bdg2017'),old_bdg)
    np.testing.assert_array_equal(s.primary_transform(fractional,'cofactor2021'),old_cof)
    for dataset,origin in [('bdg2017','2017-01-01'),('cofactor2021','2021-01-01')]:
        meta,pred,truth=fixture(dataset,origin)
        native=np.resize(fractional,len(meta));truth.target_native=native
        target=(np.log1p(native.astype('float32')).astype('float64') if dataset=='bdg2017'
                else np.log1p(native).astype('float32').astype('float64'))
        pred.prediction_log=target
        result,_=s.score(meta,pred,truth,dataset=dataset,origin=origin,target_unit=s.UNITS[dataset])
        assert result['rmsle']==0.0
    report=dict(status='PASS_SYNTHETIC_SCORING_AND_DATASET_SPECIFIC_LEGACY_PRECISION',
        checked_at=datetime.now().astimezone().isoformat(),fixtures=cases,invalid_cases_rejected=rejections,
        exact_known_rmsle_verified=True,legacy_rounding_verified=True,
        fractional_fixture_distinguishes_rounding_orders=True,
        max_log_rounding_difference=float(np.max(np.abs(old_bdg-old_cof))),equal_origin_mean_not_pooled_verified=True,
        all_predictions_required_before_missing_target_exclusion=True,
        missing_targets_distinct_from_observed_zeros=True,
        real_data_files_opened=False,real_targets_scored=False,model_fits=0,
        final_release_frozen=False,final_reader_or_orchestrator_implemented=False,
        source_pins={str(p):sha(p) for p in [Path(__file__),ROOT/'score_kernel_v2.py',ROOT/'calendar_policy.py']},
        limitations=['Synthetic tests validate arithmetic and identity rules, not a completed independent experiment.',
                     'Unit labels alone do not verify source conversion; the future reader must bind source provenance.',
                     'No bootstrap, significance or final model-selection claims are produced.'])
    with (ROOT/'score_kernel_checks_v2.json').open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
