from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
from datetime import datetime
import json
import hashlib
import numpy as np
import pandas as pd
from calendar_policy import schedule
from score_kernel import UNITS
from prediction_barrier_v2 import verify, digest
from history_cleaning_v1 import contract

H = Path(__file__).resolve().parent


def run():
    with TemporaryDirectory(prefix='synthetic_barrier_', dir=H) as directory:
        root = Path(directory)
        def write(name, obj):
            (root/name).write_text(json.dumps(obj, indent=2), encoding='utf8')
            return pin(name)
        def pin(name):
            return dict(path=name, sha256=digest((root/name).read_bytes()))
        (root/'dummy_model.bin').write_bytes(b'SYNTHETIC MODEL CONFIG ONLY')
        (root/'history_cleaning_v1.py').write_bytes((H/'history_cleaning_v1.py').read_bytes())
        release = dict(schema='independent_prediction_barrier_v2', status='frozen', target_units=UNITS,
            history_cleaning_policy=contract(), history_cleaning_implementation=pin('history_cleaning_v1.py'),
            primary_contrast='synthetic candidate versus synthetic control', weather_policy='synthetic',
            adaptation_policy='synthetic', missing_target_policy='synthetic', uncertainty_and_multiplicity_policy='synthetic',
            models=[dict(name=name, role=role, artifacts=[pin('dummy_model.bin')])
                    for name, role in [('candidate','candidate'),('baseline','control')]], windows=[])
        original_predictions = {}
        for i,w in enumerate(schedule()):
            ds,origin=w['dataset'],str(w['origin'].date())
            meta=pd.DataFrame(dict(original_row_id=np.arange(1488,dtype='int64')+(1<<48)+i*10000,
                 building_id=np.full(1488,i,dtype='int64'), meter=np.zeros(1488,dtype='int64'),
                 site_id=np.zeros(1488,dtype='int64'),timestamp=pd.date_range(origin,periods=1488,freq='h')))
            name=f'ledger_{i}.parquet';meta.to_parquet(root/name,index=False)
            release['windows'].append(dict(dataset=ds,origin=origin,ledger=pin(name),expected_metadata_rows=1488))
            for model in ['candidate','baseline']:
                frame=meta.copy();frame['prediction_log']=0.5
                # Deliberately reorder without modifying keyed identity.
                frame=frame.sample(frac=1,random_state=7).reset_index(drop=True)
                pred=f'pred_{i}_{model}.parquet';frame.to_parquet(root/pred,index=False)
                original_predictions[(ds,origin,model)]=pin(pred)
        write('release.json', release)
        committed=digest((root/'release.json').read_bytes())
        inventory=dict(release_sha256=committed,forecasts=[])
        for i,((ds,origin,model),prediction) in enumerate(original_predictions.items()):
            receipt=dict(release_sha256=committed,state='PREDICTIONS_COMPLETE',dataset=ds,origin=origin,model=model,prediction=prediction)
            r=write(f'receipt_{i}.json',receipt)
            inventory['forecasts'].append(dict(dataset=ds,origin=origin,model=model,prediction=prediction,receipt=r))
        write('inventory.json',inventory)
        result=verify(root/'release.json',expected_release_sha256=committed,inventory_path=root/'inventory.json')
        assert len(result['forecasts'])==16 and result['windows']==8
        rejected=[]
        def fail(name, inv=None, rel=None, expected=None, message=None):
            write('inventory.json', inventory if inv is None else inv)
            write('release.json', release if rel is None else rel)
            try:
                verify(root/'release.json',expected_release_sha256=committed if expected is None else expected,
                       inventory_path=root/'inventory.json')
            except (ValueError, AssertionError, FileNotFoundError, KeyError) as error:
                if message is not None:assert message in str(error),str(error)
                rejected.append(name)
            else: raise AssertionError('Unexpected gate pass: '+name)
        x=deepcopy(inventory);x['forecasts'].pop();fail('missing_one_of_sixteen',x)
        x=deepcopy(inventory);x['forecasts'][-1]=deepcopy(x['forecasts'][0]);fail('duplicate_replaces_window',x)
        x=deepcopy(inventory);x['forecasts'][0]['model']='extra';fail('unregistered_model',x)
        x=deepcopy(inventory);x['release_sha256']='0'*64;fail('wrong_inventory_release',x)
        x=deepcopy(release);x['weather_policy']='changed';fail('changed_protocol_commitment',rel=x)
        for name,mutate in [('draft_release',lambda x:x.update(status='draft')),
                            ('empty_model_pin',lambda x:x['models'][0].update(artifacts=[])),
                            ('window_gap',lambda x:x['windows'].pop()),
                            ('wrong_units',lambda x:x['target_units'].update(bdg2017='kWh'))]:
            x=deepcopy(release);mutate(x);new=write('release.json',x)['sha256']
            fail(name,rel=x,expected=new)
        for name,mutate,message in [
            ('missing_history_policy',lambda x:x.pop('history_cleaning_policy'),'Historical cleaning policy differs'),
            ('role_specific_cleaning',lambda x:x['history_cleaning_policy'].update(roles=['refit']),'Historical cleaning policy differs'),
            ('missing_cleaning_implementation',lambda x:x.pop('history_cleaning_implementation'),'Historical cleaning implementation is missing'),
            ('different_cleaning_code',lambda x:x.update(history_cleaning_implementation=pin('dummy_model.bin')),'Historical cleaning implementation differs')]:
            x=deepcopy(release);mutate(x);new=write('release.json',x)['sha256']
            fail(name,rel=x,expected=new,message=message)
        # Attacker or accidental writer updates both inventory and receipt pins;
        # schema, coverage and finite predictions must still be checked.
        first=inventory['forecasts'][0];pred=root/first['prediction']['path']
        original=pred.read_bytes();receipt_path=root/first['receipt']['path'];saved_receipt=receipt_path.read_bytes()
        frame=pd.read_parquet(pred)
        for name,change in [('missing_prediction_row',lambda f:f.iloc[:-1].copy()),
                            ('extra_target_column',lambda f:f.assign(target_native=1.)),
                            ('nonfinite_prediction',lambda f:f.assign(prediction_log=np.nan)),
                            ('negative_prediction',lambda f:f.assign(prediction_log=-1.)),
                            ('changed_timestamp',lambda f:f.assign(timestamp=f.timestamp+pd.Timedelta(hours=1)))]:
            altered=change(frame.copy());altered.to_parquet(pred,index=False)
            x=deepcopy(inventory);x['forecasts'][0]['prediction']=pin(pred.name)
            rr=json.loads(saved_receipt);rr['prediction']=pin(pred.name)
            x['forecasts'][0]['receipt']=write(receipt_path.name,rr)
            fail(name,x)
        pred.write_bytes(original);receipt_path.write_bytes(saved_receipt)
        pred.write_bytes(original+b'CHANGED');fail('raw_prediction_tamper');pred.write_bytes(original)
        rr=json.loads(saved_receipt);rr['state']='IN_PROGRESS'
        x=deepcopy(inventory);x['forecasts'][0]['receipt']=write(receipt_path.name,rr);fail('unfinished_receipt',x)
        receipt_path.write_bytes(saved_receipt)
        # Ensure the failure fixtures leave the successful baseline replayable.
        write('release.json',release);write('inventory.json',inventory)
        again=verify(root/'release.json',expected_release_sha256=committed,inventory_path=root/'inventory.json')
        assert again==result
        return dict(status='PASS_SYNTHETIC_FORECAST_BARRIER_WITH_BOUND_COMMON_HISTORY_CLEANING',checked_at=datetime.now().astimezone().isoformat(),
            successful_forecast_artifacts=16,windows=8,models=2,grid_rows_per_forecast=1488,
            rejected_cases=rejected,synthetic_valid_replay=True,real_data_files_opened=False,
            reserved_targets_decoded=False,final_release_frozen=False,
            remaining='Real model selection, immutable pre-fit commitment, forecast runner and scoring reader are not bound yet.',
            source_pins={str(p):digest(p.read_bytes()) for p in [H/'prediction_barrier_v2.py',Path(__file__),H/'score_kernel.py',H/'calendar_policy.py',H/'history_cleaning_v1.py']})


if __name__=='__main__':
    result=run()
    with (H/'prediction_barrier_checks_v2.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))
