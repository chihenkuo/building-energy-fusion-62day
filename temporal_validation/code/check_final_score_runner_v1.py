"""Synthetic end-to-end source files, release, forecasts and score barrier."""
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
from datetime import datetime
import json,zipfile
import numpy as np
import pandas as pd
import final_score_runner_v1 as runner
import history_cleaning_v1 as cleaning
from calendar_policy import schedule
from prediction_barrier_v2 import digest

H=Path(__file__).resolve().parent
def main():
    with TemporaryDirectory(prefix='synthetic_final_runner_',dir=H) as tmp:
        root=Path(tmp)
        def pin(path):return dict(path=path,sha256=digest((root/path).read_bytes()))
        def write(path,obj):(root/path).write_text(json.dumps(obj,indent=2),encoding='utf8')
        implementation={}
        for name in runner.MODULES:
            (root/name).write_bytes((H/name).read_bytes());implementation[name]=pin(name)
        (root/'dummy_model.bin').write_bytes(b'SYNTHETIC MODEL CONFIG ONLY')
        release=dict(schema='independent_prediction_barrier_v2',status='frozen',target_units=runner.kernel.UNITS,
            primary_contrast='synthetic quarter versus half log error at year entry',weather_policy='synthetic',
            adaptation_policy='synthetic',missing_target_policy='blank token is missing; true zero retained',
            uncertainty_and_multiplicity_policy='synthetic arithmetic only; no significance inference',
            history_cleaning_policy=cleaning.contract(),history_cleaning_implementation=pin('history_cleaning_v1.py'),
            scoring_implementation=implementation,models=[dict(name=name,role=role,artifacts=[pin('dummy_model.bin')])
                for name,role in [('candidate','candidate'),('baseline','control')]],windows=[])
        csv_lines=[b'row_id,building_id,meter,timestamp,meter_reading\n']
        cof_lines=[b'Header_line;4\n',b';Wh;C\n',b';numeric;numeric\n',b'timestamp;ElImp;Tout\n']
        predictions=[]
        for i,w in enumerate(schedule()):
            ds,origin=w['dataset'],str(w['origin'].date());times=pd.date_range(origin,periods=1488,freq='h')
            bid=42 if ds=='bdg2017' else 6396
            ids=np.arange(1488,dtype='int64')*7+29+i*20000
            meta=pd.DataFrame(dict(original_row_id=ids+(1<<48),building_id=bid,meter=0,site_id=0,timestamp=times))
            native=np.resize(np.array([0.,.001,1.001,19.123]),1488)
            for k,t in enumerate(times):
                token=b'' if k%11==0 else str(native[k]*(1000 if ds=='cofactor2021' else 1)).encode()
                if ds=='bdg2017':csv_lines.append(f'{ids[k]},{bid},0,{t:%Y-%m-%d %H:%M:%S},'.encode()+token+b'\n')
                else:
                    cof_lines.append(f'{t:%Y-%m-%dT%H:%M:%S}+0100;'.encode()+token+b';\xffNOT_DECODED\n')
                    native[k]=float(str(native[k]*1000))*.001
            for name,offset in [('candidate',.25),('baseline',.5)]:
                pred=meta.copy();pred['prediction_log']=runner.kernel.primary_transform(native,ds)+offset
                path=f'prediction_{i}_{name}.parquet';pred.sample(frac=1,random_state=11).to_parquet(root/path,index=False)
                predictions.append(dict(dataset=ds,origin=origin,model=name,prediction=pin(path)))
            path=f'ledger_{i}.parquet';meta.to_parquet(root/path,index=False)
            release['windows'].append(dict(dataset=ds,origin=origin,ledger=pin(path),expected_metadata_rows=1488))
        # These bytes are traversed but must never reach numeric decoding.
        csv_lines.append(b'999999,42,0,2017-12-31 23:00:00,\xffSEALED\n')
        cof_lines.append(b'2021-12-31T23:00:00+0100;\xffSEALED;\xff\n')
        (root/'synthetic_targets.csv').write_bytes(b''.join(csv_lines))
        with zipfile.ZipFile(root/'synthetic_targets.zip','w') as z:z.writestr('building.txt',b''.join(cof_lines))
        release['target_sources']={
            'bdg2017':dict(path=str(root/'synthetic_targets.csv'),sha256=pin('synthetic_targets.csv')['sha256'],
                target_unit=runner.kernel.UNITS['bdg2017'],format='kaggle2017_csv',header=csv_lines[0].decode().strip()),
            'cofactor2021':dict(path=str(root/'synthetic_targets.zip'),sha256=pin('synthetic_targets.zip')['sha256'],
                target_unit=runner.kernel.UNITS['cofactor2021'],format='cofactor_semicolon_zip',source_unit='Wh',
                buildings=[dict(building_id=6396,member='building.txt')])}
        def seal(rel):
            write('release.json',rel);committed=pin('release.json')['sha256'];inventory=dict(release_sha256=committed,forecasts=[])
            for i,p in enumerate(predictions):
                receipt=dict(release_sha256=committed,state='PREDICTIONS_COMPLETE',**p)
                rp=f'receipt_{i}.json';write(rp,receipt)
                inventory['forecasts'].append(dict(**p,receipt=pin(rp)))
            write('inventory.json',inventory);return committed,inventory
        committed,inventory=seal(release)
        report=runner.run(root/'release.json',expected_release_sha256=committed,inventory_path=root/'inventory.json',output_dir=root/'valid_output')
        assert len(report['per_origin_metrics'])==16 and len(report['year_entry_primary'])==4
        assert len(report['four_origin_prequential_secondary'])==4
        for r in report['per_origin_metrics']:
            np.testing.assert_allclose(r['rmsle'],.25 if r['model']=='candidate' else .5,rtol=0,atol=1e-12)
            assert r['missing_target_rows']==136 and r['observed_rows']==1352
        assert report['event_order'][0]['event']=='ALL_PREDICTIONS_VERIFIED'
        assert len(report['event_order'])==9 and all(x['event']=='SOURCE_OPENED_AFTER_BARRIER' for x in report['event_order'][1:])
        assert sum(x['decoded_target_rows'] for x in report['source_access'])==8*1488
        assert all(x['missing_target_tokens']==136 for x in report['source_access'])
        calls=[];original=runner.parser.native_value
        def counted(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
        runner.parser.native_value=counted;rejected=[]
        def fail(name,rel,inv_change=None,message=None):
            committed,inv=seal(rel)
            if inv_change:inv_change(inv);write('inventory.json',inv)
            calls.clear()
            try:runner.run(root/'release.json',expected_release_sha256=committed,inventory_path=root/'inventory.json',output_dir=root/name)
            except (ValueError,AssertionError) as e:
                if message:assert message in str(e),(name,str(e))
                assert not calls,'Invalid release reached target decoding: '+name
                assert not (root/name).exists();rejected.append(name)
            else:raise AssertionError('Unexpected pass: '+name)
        try:
            fail('missing_final_prediction',release,lambda x:x['forecasts'].pop(),'forecast roster')
            x=deepcopy(release);x['scoring_implementation'].pop('target_row_parser.py');fail('missing_scorer_pin',x,message='implementation binding')
            x=deepcopy(release);x['history_cleaning_policy']['roles']=['refit'];fail('different_cleaning',x,message='cleaning policy differs')
            x=deepcopy(release);x['target_sources']['bdg2017']['sha256']='0'*64;fail('source_hash_mismatch',x,message='Target source hash differs')
            x=deepcopy(release);x['target_sources']['cofactor2021']['source_unit']='kWh';fail('source_unit_mismatch',x,message='COFACTOR source schema')
            x=deepcopy(release);x['target_sources']['bdg2017']['header']='unexpected';fail('source_header_contract',x,message='Kaggle source schema')
        finally:runner.parser.native_value=original
        result=dict(status='PASS_SYNTHETIC_END_TO_END_BOUND_READERS_BARRIER_AND_SCORING',
            checked_at=datetime.now().astimezone().isoformat(),windows=8,models=2,score_cells=16,
            known_candidate_rmsle=.25,known_control_rmsle=.5,year_entry_cells=4,prequential_summary_cells=4,
            synthetic_target_rows_decoded=11904,missing_rows_per_window=136,
            poisoned_outside_window_targets_skipped=True,unrequested_weather_bytes_not_decoded=True,
            rejected_before_any_target_value_decode=rejected,valid_barrier_precedes_all_source_open_events=True,
            source_pins={str(H/name):digest((H/name).read_bytes()) for name in runner.MODULES+[Path(__file__).name]},
            actual_reserved_files_opened=False,real_targets_scored=False,model_fits=0,final_release_frozen=False,
            limitations=['Synthetic sources establish control flow and arithmetic, not full-scale source performance.',
                'Real model/runner release not selected or frozen. No uncertainty intervals or final superiority claim.'])
        return result
if __name__=='__main__':
    result=main()
    with (H/'final_score_runner_checks_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))
