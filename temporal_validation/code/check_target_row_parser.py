"""Synthetic byte poisoning and parser-to-score checks; no actual data readers."""
from pathlib import Path
from datetime import datetime
import json,hashlib,math
import numpy as np
import pandas as pd
import target_row_parser as p
import score_kernel as s

ROOT=Path(__file__).resolve().parent

def main():
    rejected=[];skipped=[]
    def reject(label,fn):
        try:fn()
        except (ValueError,UnicodeError):rejected.append(label)
        else:raise AssertionError('Invalid fixture accepted: '+label)
    for role,origin,timestamp in [
        ('history','2017-01-01','2017-01-01 00:00:00'),
        ('history','2017-04-01','2017-04-01 00:00:00'),
        ('forecast_truth','2017-04-01','2017-03-31 23:00:00'),
        ('forecast_truth','2017-04-01','2017-06-02 00:00:00')]:
        raw=f'1,1,0,{timestamp},'.encode()+b'\xff\xfeINVALID_NUMBER'
        assert p.bdg2017(raw,origin=origin,role=role) is None
        skipped.append('bdg:'+role+':'+timestamp)
    for role,origin,timestamp in [
        ('history','2021-01-01','2021-01-01T00:00:00+0100'),
        ('history','2021-04-01','2021-04-01T00:00:00+0100'),
        ('forecast_truth','2021-04-01','2021-03-31T23:00:00+0100'),
        ('forecast_truth','2021-04-01','2021-06-02T00:00:00+0100')]:
        raw=timestamp.encode()+b';\xff\xfeINVALID_NUMBER'
        assert p.cofactor(raw,origin=origin,role=role,target_index=1,column_count=2,source_unit='Wh') is None
        skipped.append('cofactor:'+role+':'+timestamp)
    bdg=lambda token:p.bdg2017(b'1,1,0,2017-01-01 00:00:00,'+token,origin='2017-01-01',role='forecast_truth')
    for token in (b'\xff',b'inf',b'-1',b'not_numeric'):
        reject('bdg_invalid_selected_'+repr(token),lambda:bdg(token))
    assert bdg(b'0')['target_observed'] and bdg(b'0')['target_native']==0
    for token in (b'',b'NaN',b'nan'):
        r=bdg(token);assert not r['target_observed'] and math.isnan(r['target_native'])
    cf=lambda raw,unit='Wh':p.cofactor(raw,origin='2021-01-01',role='forecast_truth',target_index=2,column_count=4,source_unit=unit)
    r=cf(b'2021-01-01T00:00:00+0100;\xffWEATHER;3000;\xfeOTHER')
    assert r['target_native']==3. and r['target_observed']
    reject('wrong_source_unit',lambda:cf(b'2021-01-01T00:00:00+0100;x;3000;y',unit='kWh'))
    reject('wrong_timezone',lambda:cf(b'2021-01-01T00:00:00+0000;x;3000;y'))
    reject('selected_width_mismatch',lambda:cf(b'2021-01-01T00:00:00+0100;x;3000'))
    reject('unsupported_target_role',lambda:p.bdg2017(b'1,1,0,2017-01-01 00:00:00,0',origin='2017-01-01',role='all'))
    positive_history=p.bdg2017(b'1,1,0,2017-03-31 23:00:00,3',origin='2017-04-01',role='history')
    assert positive_history['target_native']==3.
    joined=[]
    for dataset,year in [('bdg2017',2017),('cofactor2021',2021)]:
        origin=f'{year}-01-01';times=pd.date_range(origin,periods=1488,freq='h')
        records=[];native=np.resize(np.array([0.,3.,8.]),1488)
        for i,t in enumerate(times):
            token=b'' if i%11==0 else str(native[i]*(1000 if dataset=='cofactor2021' else 1)).encode()
            if dataset=='bdg2017':
                row=p.bdg2017(f'{i*7+29},1,0,{t:%Y-%m-%d %H:%M:%S},'.encode()+token,origin=origin,role='forecast_truth')
            else:
                row=p.cofactor(f'{t:%Y-%m-%dT%H:%M:%S}+0100;'.encode()+token+b';\xff',origin=origin,role='forecast_truth',target_index=1,column_count=3,source_unit='Wh')
            records.append(row)
        meta=pd.DataFrame({'original_row_id':(1<<48)+np.arange(1488,dtype='int64')*7+29,
                           'building_id':1,'meter':0,'site_id':0,'timestamp':times})[s.META]
        truth=meta.copy();truth['target_native']=[r['target_native'] for r in records]
        pred=meta.copy();pred['prediction_log']=np.log1p(native.astype('float32')).astype('float64')+.5
        metrics,_=s.score(meta,pred,truth,dataset=dataset,origin=origin,target_unit=s.UNITS[dataset])
        assert metrics['missing_target_rows']==136
        np.testing.assert_allclose(metrics['rmsle'],.5,rtol=0,atol=1e-12)
        joined.append(dict(dataset=dataset,synthetic_grid_rows=1488,missing_targets=136,
                           rmsle=metrics['rmsle'],cofactor_Wh_to_kWh_applied=dataset=='cofactor2021'))
    files=[Path(__file__),ROOT/'target_row_parser.py',ROOT/'score_kernel.py',ROOT/'calendar_policy.py']
    result=dict(status='PASS_SYNTHETIC_TIMESTAMP_GATE_AND_PARSER_TO_SCORE_FIXTURES',
        checked_at=datetime.now().astimezone().isoformat(),poisoned_outside_window_payloads_skipped=skipped,
        rejected_invalid_inputs=rejected,parser_to_score_fixtures=joined,
        real_data_files_opened=False,reserved_payloads_decoded=False,models_fitted=0,
        final_release_frozen=False,real_reader_or_prediction_barrier_bound=False,
        source_pins={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        limitations=['Pure row functions do not authorize reading actual reserved files.',
                     'The future orchestrator still needs frozen source/schema/unit and prediction manifests.',
                     'Blank and NaN are the only accepted missing-target tokens; other malformed selected values fail explicitly.'])
    with (ROOT/'target_row_parser_checks.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
