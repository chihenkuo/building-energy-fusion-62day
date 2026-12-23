"""Synthetic native-roster adaptation; every target path deliberately absent."""
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import ast,json
import numpy as np
import pandas as pd
import evaluation_inventory_bridge_v1 as bridge
from calendar_policy import schedule
from history_cleaning_v1 import contract
H=Path(__file__).resolve().parent


def main():
    scorer=bridge.scorer;c=bridge.read(H/'primary_method_commitment_v1.json')
    import build_evaluation_binding_v1 as builder
    J=H.parent/'independent_january_preparation_v1'
    for entry in builder.bindings():
        ds,origin=entry['dataset'],entry['origin']
        if ds=='bdg2017':name='bdg_january_pipeline_v2.py' if origin.endswith('-01-01') else 'bdg_prequential_pipeline_v2.py'
        else:name='cofactor_january_primary_assembly_v1.py' if origin.endswith('-01-01') else 'cofactor_prequential_pipeline_v1.py'
        tree=ast.parse((J/name).read_text(encoding='utf8'))
        statuses={kw.value.value for node in ast.walk(tree) if isinstance(node,ast.Call)
                  for kw in node.keywords if kw.arg=='status' and isinstance(kw.value,ast.Constant)}
        assert entry['completion_status'] in statuses,(entry,name)
    bad=[]
    with TemporaryDirectory(prefix='synthetic_native_bridge_',dir=H) as temp:
        root=Path(temp)
        def put(path,value):Path(path).write_text(json.dumps(value,indent=2),encoding='utf8')
        def pin(path):return dict(path=str(Path(path).resolve()),sha256=bridge.sha(path))
        (root/'model.bin').write_bytes(b'SYNTHETIC_MODEL_CONTRACT_ONLY')
        recipe=root/'recipe.json';put(recipe,dict(status='synthetic'))
        cleaning=root/'history_cleaning_v1.py';cleaning.write_bytes((H/'history_cleaning_v1.py').read_bytes())
        release=dict(schema='independent_prediction_barrier_v2',status='frozen',target_units=scorer.kernel.UNITS,
            primary_contrast='Synthetic fixed six-model bridge check',weather_policy='Synthetic',adaptation_policy='Synthetic',
            missing_target_policy='Synthetic',uncertainty_and_multiplicity_policy='Synthetic frozen family copy',
            history_cleaning_policy=contract(),history_cleaning_implementation=pin(cleaning),
            statistical_analysis=c['statistical_analysis'],models=[dict(**m,artifacts=[pin(root/'model.bin')]) for m in c['models']],
            windows=[],native_roster_bindings=[],primary_weather_scenario='observed_weather',required_weather_scenarios=list(bridge.SCENARIOS),
            target_sources={
                'bdg2017':dict(path=str(root/'MUST_NOT_OPEN_targets.csv'),sha256='0'*64,target_unit=scorer.kernel.UNITS['bdg2017'],format='kaggle2017_csv',header='row_id,building_id,meter,timestamp,meter_reading'),
                'cofactor2021':dict(path=str(root/'MUST_NOT_OPEN_targets.zip'),sha256='0'*64,target_unit=scorer.kernel.UNITS['cofactor2021'],format='cofactor_semicolon_zip',source_unit='Wh',buildings=[dict(building_id=i,member=f'{i}.txt') for i in range(3)])})
        for i,w in enumerate(schedule()):
            ds,origin=w['dataset'],str(w['origin'].date());times=pd.date_range(origin,periods=1488,freq='h')
            ledger=pd.concat([pd.DataFrame(dict(original_row_id=i*100000+b*10000+7*np.arange(1488),
                building_id=b,meter=0,site_id=b,timestamp=times)) for b in range(3)],ignore_index=True)
            ledgerpath=root/f'ledger{i}.parquet';ledger.to_parquet(ledgerpath,index=False)
            release['windows'].append(dict(dataset=ds,origin=origin,ledger=pin(ledgerpath),expected_metadata_rows=len(ledger)))
            forecasts=[];replayed=[]
            for s,scenario in enumerate(bridge.SCENARIOS):
                for n,model in enumerate(release['models']):
                    pred=ledger.assign(prediction_log=.1*(s+1)*(n+1))
                    path=root/f'prediction_{i}_{s}_{n}.parquet';pred.sample(frac=1,random_state=11).to_parquet(path,index=False)
                    item=dict(scenario=scenario,model=model['name'],role=model['role'],path=str(path),sha256=bridge.sha(path),rows=len(ledger))
                    forecasts.append(item);replayed.append(dict(scenario=scenario,model=model['name'],rows=len(ledger),sha256=item['sha256'],maximum_replay_difference=0))
            completion=root/f'completion{i}.json';verification=root/f'verification{i}.json'
            put(completion,dict(status='SYNTHETIC_NATIVE_COMPLETE',release_sha256=bridge.sha(recipe),accuracy_scored=False,forecasts=forecasts))
            put(verification,dict(status='PASS_SYNTHETIC_COMPOSITION_RECORDS_NOT_REAL_REPLAY',accuracy_scored=False,forecasts=replayed))
            release['native_roster_bindings'].append(dict(dataset=ds,origin=origin,completion_path=str(completion),verification_path=str(verification),
                recipe_path=str(recipe),recipe_sha256=bridge.sha(recipe),receipt_binding_key='release_sha256',receipt_binding_value=bridge.sha(recipe),completion_status='SYNTHETIC_NATIVE_COMPLETE'))
        releasepath=root/'release.json';put(releasepath,release);digest=bridge.sha(releasepath)
        result=bridge.collect(releasepath,release_sha256=digest,output_dir=root/'valid')
        assert result['joint_weather_forecasts']==96 and result['primary_forecasts']==48 and result['proxy_forecasts']==48
        assert result['forecast_rows_checked']==428544 and result['primary_barrier']['windows']==8
        assert not result['source_target_files_opened']
        sensitivity=bridge.read(root/'valid/proxy_inventory.json')
        assert 'release_sha256' not in sensitivity and len(sensitivity['forecasts'])==48
        try:scorer.barrier.verify(releasepath,expected_release_sha256=digest,inventory_path=root/'valid/proxy_inventory.json')
        except KeyError:bad.append('proxy_roster_cannot_be_primary_inventory')
        else:raise AssertionError('Proxy silently accepted as primary inventory')
        entry=release['native_roster_bindings'][0];cp=Path(entry['completion_path']);vp=Path(entry['verification_path'])
        original_cp=cp.read_bytes();original_vp=vp.read_bytes()
        def fail(name,mutate_q=None,mutate_v=None,mutate_pred=None):
            q=bridge.read(cp);v=bridge.read(vp)
            if mutate_q:mutate_q(q)
            if mutate_v:mutate_v(v)
            saved=None
            if mutate_pred:
                pp=Path(q['forecasts'][0]['path']);saved=(pp,pp.read_bytes())
                f=pd.read_parquet(pp);mutate_pred(f);f.to_parquet(pp,index=False)
                q['forecasts'][0]['sha256']=bridge.sha(pp);v['forecasts'][0]['sha256']=bridge.sha(pp)
            put(cp,q);put(vp,v)
            try:
                try:bridge.collect(releasepath,release_sha256=digest,output_dir=root/name)
                except (ValueError,AssertionError):
                    assert not (root/name).exists();bad.append(name)
                else:raise AssertionError('Bad native artifact accepted '+name)
            finally:
                cp.write_bytes(original_cp);vp.write_bytes(original_vp)
                if saved:saved[0].write_bytes(saved[1])
        # Missing production artifacts are genuine wait states, not releases.
        cp.unlink()
        wait=bridge.collect(releasepath,release_sha256=digest,output_dir=root/'waiting')
        assert wait['status'].startswith('WAIT_') and not (root/'waiting').exists();cp.write_bytes(original_cp)
        vp.unlink()
        wait=bridge.collect(releasepath,release_sha256=digest,output_dir=root/'waiting_replay')
        assert wait['status'].startswith('WAIT_') and not (root/'waiting_replay').exists();vp.write_bytes(original_vp)
        fail('missing_proxy_forecast',lambda q:q['forecasts'].pop())
        fail('duplicate_native_model',lambda q:q['forecasts'].__setitem__(0,deepcopy(q['forecasts'][1])))
        fail('wrong_role',lambda q:q['forecasts'][0].update(role='control'))
        fail('wrong_population',lambda q:q['forecasts'][0].update(rows=1))
        fail('wrong_recipe',lambda q:q.update(release_sha256='0'*64))
        fail('already_scored_native',lambda q:q.update(accuracy_scored=True))
        fail('failed_replay',mutate_v=lambda v:v.update(status='FAILED'))
        fail('replay_missing_proxy',mutate_v=lambda v:v['forecasts'].pop())
        fail('composition_difference',mutate_v=lambda v:v['forecasts'][0].update(maximum_replay_difference=.01))
        fail('nonfinite_prediction',mutate_pred=lambda f:f.loc.__setitem__((0,'prediction_log'),np.nan))
        fail('negative_prediction',mutate_pred=lambda f:f.loc.__setitem__((0,'prediction_log'),-1.))
        fail('duplicate_row_id',mutate_pred=lambda f:f.loc.__setitem__((0,'original_row_id'),f.original_row_id.iloc[1]))
        fail('wrong_building',mutate_pred=lambda f:f.loc.__setitem__((0,'building_id'),99))
        assert not (root/'MUST_NOT_OPEN_targets.csv').exists() and not (root/'MUST_NOT_OPEN_targets.zip').exists()
        return dict(status='PASS_SYNTHETIC96_NATIVE_ROSTERS_PRIMARY48_BARRIER_PROXY_SEPARATION_AND16_GUARDS',
            synthetic_forecast_rows=428544,weather_scenarios=2,origins=8,model_names=6,
            successful_primary_barrier=True,primary_proxy_schema_separated=True,
            missing_artifacts_return_wait_without_output=2,rejected_cases=bad,
            actual_eight_producer_status_literals_checked=True,
            real_target_sources_opened=False,synthetic_target_sources_exist=False,model_fits=0,
            scope='Synthetic native receipt/interface and grid checks; synthetic composition records do not prove actual model weights or accuracy.',
            pins={str(H/n):bridge.sha(H/n) for n in ['evaluation_inventory_bridge_v1.py','check_evaluation_inventory_bridge_v1.py',
                'build_evaluation_binding_v1.py','primary_method_commitment_v1.json']})


if __name__=='__main__':
    result=main()
    bridge.write(H/'evaluation_inventory_bridge_checks_v2.json',result)
    print(result['status'],len(result['rejected_cases']),flush=True)
