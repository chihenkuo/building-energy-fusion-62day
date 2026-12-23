"""Independent synthetic arithmetic, missing-day, units and identity checks."""
from pathlib import Path
from copy import deepcopy
import hashlib,json
import numpy as np
import pandas as pd
import postscore_energy_diagnostics_v1 as diagnostics
from score_kernel_v2 import UNITS, META
H=Path(__file__).resolve().parent


def fixture(dataset, meter=0):
    year=2017 if dataset=='bdg2017' else 2021
    times=pd.date_range(f'{year}-01-01',periods=1488,freq='h')
    ledger=pd.concat([pd.DataFrame(dict(original_row_id=7*np.arange(1488)+20000*i,
        building_id=i,meter=meter,site_id=i,timestamp=times)) for i in range(3)],ignore_index=True)
    target=np.tile(np.arange(24,dtype='float64'),186)
    # Second stream: zero daily denominator; third: completely missing.
    target[1488:2976]=0.;target[2976:]=np.nan
    # Two partial days in stream0: one missing hour and23missing hours.
    target[24]=np.nan;target[48:71]=np.nan
    predicted=np.where(np.isnan(target),2.,target)+1.
    truth=ledger.assign(target_native=target)
    predictions=ledger.assign(prediction_log=np.log1p(predicted))
    return ledger,predictions,truth,predicted


def reject(fn):
    try:fn()
    except (ValueError,AssertionError,TypeError):return 1
    raise AssertionError('Invalid case accepted')


def main():
    checked=[];bad=0
    for ds in UNITS:
        ledger,predictions,truth,expected_prediction=fixture(ds)
        origin=f'{2017 if ds=="bdg2017" else 2021}-01-01'
        def run(p=predictions,t=truth,l=ledger,unit=UNITS[ds]):
            return diagnostics.analyze(l,p,t,dataset=ds,origin=origin,target_unit=unit)
        report,streams,daily=run()
        stat=report['by_meter'][0]
        assert stat['metadata_hours']==4464 and stat['observed_hours']==2952
        assert stat['metadata_days']==186 and stat['complete_observed_days']==122
        assert stat['excluded_incomplete_days']==64
        # Hand arithmetic: every observed hourly prediction=true+1;
        # each complete daily total is high by24and the daily max high by1.
        for field,expected in [('hourly_native',1.),('daily_total',24.),('daily_max_hour_interval',1.)]:
            for metric in ['mae','rmse','mean_signed_error']:
                np.testing.assert_allclose(stat[field][metric],expected,rtol=0,atol=1e-12)
        np.testing.assert_allclose(stat['daily_total']['aggregate_bias_pct'],
            100*(122*24)/(60*276),rtol=0,atol=1e-12)
        zero=streams.loc[streams.building_id.eq(1)].iloc[0]
        missing=streams.loc[streams.building_id.eq(2)].iloc[0]
        assert zero.daily_total['aggregate_bias_pct'] is None
        assert missing.daily_total['n']==0 and missing.hourly_native['mae'] is None
        assert missing.missing_hours==1488 and missing.excluded_incomplete_days==62
        assert daily.loc[daily.observed_hours.ne(24),'target_total'].isna().all()
        assert daily.loc[daily.observed_hours.ne(24),'target_max'].isna().all()
        assert not report['cross_meter_native_aggregation_performed']
        if ds=='cofactor2021':assert stat['units']['daily_total']=='kWh_per_day'
        else:assert all('kWh' not in u for u in stat['units'].values())
        # Shuffled predictions and truth must align by identity, not position.
        other=run(predictions.sample(frac=1,random_state=1),truth.sample(frac=1,random_state=2))
        assert report==other[0];pd.testing.assert_frame_equal(streams,other[1]);pd.testing.assert_frame_equal(daily,other[2])
        for value in [-1.,np.inf]:
            t=truth.copy();t.loc[0,'target_native']=value;bad+=reject(lambda:run(t=t))
        for value in [-1.,np.nan,np.inf,800.]:
            p=predictions.copy();p.loc[0,'prediction_log']=value;bad+=reject(lambda:run(p=p))
        p=predictions.copy();p.loc[0,'original_row_id']=p.loc[1,'original_row_id'];bad+=reject(lambda:run(p=p))
        p=predictions.copy();p.loc[0,'building_id']=99;bad+=reject(lambda:run(p=p))
        bad+=reject(lambda:run(l=ledger.iloc[:-1]))
        bad+=reject(lambda:run(unit='kWh'))
        bad+=reject(lambda:run(t=truth.assign(target_native=np.nan)))
        checked.append(dict(dataset=ds,rows=len(ledger),complete_days=122,excluded_days=64,
            hand_arithmetic=True,permuted_identity_alignment=True,all_missing_stream_retained=True))
    # Mixed meters must stay separate, with independent daily populations.
    a,p,t,_=fixture('bdg2017');b,q,u,_=fixture('bdg2017',meter=3)
    b.original_row_id+=100000;q.original_row_id+=100000;u.original_row_id+=100000
    report,streams,daily=diagnostics.analyze(pd.concat([a,b]),pd.concat([p,q]),pd.concat([t,u]),
        dataset='bdg2017',origin='2017-01-01',target_unit=UNITS['bdg2017'])
    assert [m['meter'] for m in report['by_meter']]==[0,3]
    assert len(streams)==6 and len(daily)==372
    a,p,t,_=fixture('cofactor2021',meter=1)
    bad+=reject(lambda:diagnostics.analyze(a,p,t,dataset='cofactor2021',origin='2021-01-01',target_unit=UNITS['cofactor2021']))
    # Squared errors can overflow even if inverse-transform values are finite.
    bad+=reject(lambda:diagnostics.error_summary([0.],[1e200]))
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    result=dict(status='PASS_SYNTHETIC_NATIVE_DAILY_PEAK_ARITHMETIC_MISSINGNESS_IDENTITY_AND_UNITS',
        cases=checked,negative_cases_rejected=bad,mixed_meters_separated=True,
        synthetic_rows=17856,real_reserved_targets_read=False,model_fits=0,real_accuracy_computed=False,
        pins={str(H/n):sha(H/n) for n in ['postscore_energy_diagnostics_v1.py',
            'check_postscore_energy_diagnostics_v1.py','score_kernel_v2.py','calendar_policy.py']})
    (H/'postscore_energy_diagnostics_checks_v1.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result['status'],bad,flush=True)


if __name__=='__main__':main()
