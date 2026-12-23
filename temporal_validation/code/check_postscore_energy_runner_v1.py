"""End-to-end synthetic CSV/ZIP -> fixed scores -> gated daily diagnostics.

Uses the actual six-model names and20contrasts, but synthetic files and forecasts.
No trained model or real reserved source is opened.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import json,zipfile
import numpy as np
import pandas as pd
import postscore_energy_runner_v1 as runner
from calendar_policy import schedule
from history_cleaning_v1 import contract
H=Path(__file__).resolve().parent


def main():
    scorer=runner.scorer
    commitment=json.loads((H/'primary_method_commitment_v1.json').read_text(encoding='utf8'))
    with TemporaryDirectory(prefix='synthetic_energy_runner_',dir=H) as temp:
        root=Path(temp)
        def put(name,value):(root/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')
        def pin(name):return dict(path=name,sha256=runner.sha(root/name))
        implementation={}
        for name in scorer.MODULES:
            (root/name).write_bytes((H/name).read_bytes());implementation[name]=pin(name)
        (root/'model.bin').write_bytes(b'SYNTHETIC_NOT_A_TRAINED_MODEL')
        release=dict(schema='independent_prediction_barrier_v2',status='frozen',target_units=scorer.kernel.UNITS,
            primary_contrast='Synthetic six-model end-to-end check',weather_policy='Synthetic observed weather',
            adaptation_policy='No actual fitting',missing_target_policy='Blank missing, zero observed',
            uncertainty_and_multiplicity_policy='Frozen primary commitment copied for synthetic check',
            history_cleaning_policy=contract(),history_cleaning_implementation=pin('history_cleaning_v1.py'),
            scoring_implementation=implementation,statistical_analysis=deepcopy(commitment['statistical_analysis']),
            models=[dict(**m,artifacts=[pin('model.bin')]) for m in commitment['models']],windows=[])
        lines=[b'row_id,building_id,meter,timestamp,meter_reading\n']
        cof={bid:[b'Header_line;4\n',b';Wh;C\n',b';numeric;numeric\n',b'timestamp;ElImp;Tout\n'] for bid in [6396,6397,6398]}
        forecasts=[];hand=[]
        for i,w in enumerate(schedule()):
            ds=w['dataset'];origin=str(w['origin'].date());times=pd.date_range(origin,periods=1488,freq='h')
            metas=[];natives=[];observed=[];clusters=[]
            for cluster in range(3):
                bid=42+cluster if ds=='bdg2017' else 6396+cluster
                ids=i*60000+cluster*11000+7*np.arange(1488,dtype='int64')+29
                meta=pd.DataFrame(dict(original_row_id=(1<<48)+ids,building_id=bid,meter=0,site_id=cluster,timestamp=times))
                native=np.resize(np.array([0.,1.,3.,7.]),1488)
                valid=np.arange(1488)%100!=0
                for k,t in enumerate(times):
                    token=str(native[k]*(1000 if ds=='cofactor2021' else 1)).encode() if valid[k] else b''
                    if ds=='bdg2017':lines.append(f'{ids[k]},{bid},0,{t:%Y-%m-%d %H:%M:%S},'.encode()+token+b'\n')
                    else:cof[bid].append(f'{t:%Y-%m-%dT%H:%M:%S}+0100;'.encode()+token+b';POISON_WEATHER\n')
                metas.append(meta);natives.append(native);observed.append(valid);clusters.extend([cluster]*1488)
            meta=pd.concat(metas,ignore_index=True);native=np.concatenate(natives);valid=np.concatenate(observed)
            clusters=np.array(clusters)
            for j,model in enumerate(release['models']):
                name=model['name'];offset=.01*(j+1)*(clusters+1)
                prediction=meta.assign(prediction_log=scorer.kernel.primary_transform(native,ds)+offset)
                path=f'prediction_{i}_{name}.parquet';prediction.sample(frac=1,random_state=9).to_parquet(root/path,index=False)
                forecasts.append(dict(dataset=ds,origin=origin,model=name,prediction=pin(path)))
                # Independently derive native errors algebraically, by24hour blocks,
                # retaining each frozen target's documented float32 rounding order.
                if ds=='bdg2017':
                    base_log=np.log1p(native.astype('float32')).astype('float64')
                else:
                    base_log=np.log1p(native).astype('float32').astype('float64')
                pred=np.exp(base_log)*np.exp(offset)-1
                rows=[]
                for k in range(0,len(meta),24):
                    if valid[k:k+24].all():
                        rows.append((pred[k:k+24].sum()-native[k:k+24].sum(),
                                     pred[k:k+24].max()-native[k:k+24].max()))
                hand.append(dict(dataset=ds,origin=origin,model=name,complete_days=len(rows),
                    daily_total_mae=float(np.mean([x[0] for x in rows])),
                    peak_mae=float(np.mean([x[1] for x in rows]))))
            path=f'ledger_{i}.parquet';meta.to_parquet(root/path,index=False)
            release['windows'].append(dict(dataset=ds,origin=origin,ledger=pin(path),expected_metadata_rows=len(meta)))
        lines.append(b'999999,42,0,2017-12-31 23:00:00,\xffPOISON\n')
        (root/'targets.csv').write_bytes(b''.join(lines))
        with zipfile.ZipFile(root/'targets.zip','w') as z:
            for bid,content in cof.items():
                content.append(b'2021-12-31T23:00:00+0100;\xffPOISON;\xff\n');z.writestr(f'{bid}.txt',b''.join(content))
        release['target_sources']={
            'bdg2017':dict(path=str(root/'targets.csv'),sha256=runner.sha(root/'targets.csv'),target_unit=scorer.kernel.UNITS['bdg2017'],format='kaggle2017_csv',header=lines[0].decode().strip()),
            'cofactor2021':dict(path=str(root/'targets.zip'),sha256=runner.sha(root/'targets.zip'),target_unit=scorer.kernel.UNITS['cofactor2021'],format='cofactor_semicolon_zip',source_unit='Wh',buildings=[dict(building_id=bid,member=f'{bid}.txt') for bid in cof])}
        put('release.json',release);commit=runner.sha(root/'release.json');inventory=dict(release_sha256=commit,forecasts=[])
        for i,f in enumerate(forecasts):
            path=f'receipt_{i}.json';put(path,dict(release_sha256=commit,state='PREDICTIONS_COMPLETE',**f))
            inventory['forecasts'].append(dict(**f,receipt=pin(path)))
        put('inventory.json',inventory)
        original=scorer.run(root/'release.json',expected_release_sha256=commit,inventory_path=root/'inventory.json',output_dir=root/'scores')
        policy=dict(status='FROZEN_DESCRIPTIVE_DIAGNOSTICS_BEFORE_INDEPENDENT_SCORING',
            primary_method_commitment=str(H/'primary_method_commitment_v1.json'),
            pins={str(H/n):runner.sha(H/n) for n in ['primary_method_commitment_v1.json',
                'postscore_energy_diagnostics_v1.py','postscore_energy_runner_v1.py']})
        put('policy.json',policy)
        args=dict(policy_path=root/'policy.json',policy_sha256=runner.sha(root/'policy.json'),
            release_path=root/'release.json',release_sha256=commit,inventory_path=root/'inventory.json',
            summary_path=root/'scores/summary.json',summary_sha256=runner.sha(root/'scores/summary.json'),output_dir=root/'energy')
        result=runner.run(**args)
        assert len(result['per_origin_model'])==48 and result['original_primary_scores_replayed']
        assert result['event_order'][0]['event']=='COMPLETE_SCORING_AND_ALL48_FORECASTS_REVERIFIED'
        assert len(result['event_order'])==9 and (root/'energy/daily_diagnostics.csv').is_file()
        for got,expected in zip(result['per_origin_model'],hand):
            assert (got['dataset'],got['origin'],got['model'])==(expected['dataset'],expected['origin'],expected['model'])
            m=got['by_meter'][0]
            assert m['complete_observed_days']==expected['complete_days']
            np.testing.assert_allclose(m['daily_total']['mae'],expected['daily_total_mae'],atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose(m['daily_max_hour_interval']['mae'],expected['peak_mae'],atol=1e-12,rtol=1e-12)
        bad=[];opened=[];original_loader=scorer.load_truth
        def spy(*a,**kw):opened.append(1);return original_loader(*a,**kw)
        scorer.load_truth=spy
        def fail(name,mutate):
            clone=deepcopy(original);mutate(clone);put('badsummary.json',clone)
            kw=dict(args,summary_path=root/'badsummary.json',summary_sha256=runner.sha(root/'badsummary.json'),output_dir=root/name)
            opened.clear()
            try:runner.run(**kw)
            except (ValueError,AssertionError,KeyError):
                assert not opened and not (root/name).exists();bad.append(name)
            else:raise AssertionError('Invalid authorization accepted '+name)
        try:
            fail('not_scored',lambda s:s.update(status='FORECASTS_ONLY'))
            fail('no_intervals',lambda s:s.update(uncertainty_intervals_computed=False))
            fail('wrong_release',lambda s:s.update(release_sha256='0'*64))
            fail('missing_window',lambda s:s['barrier'].update(windows=7))
            fail('wrong_inventory',lambda s:s['barrier'].update(inventory_sha256='0'*64))
            fail('missing_forecast',lambda s:s['barrier']['forecasts'].pop())
            fail('missing_score',lambda s:s['per_origin_metrics'].pop())
            fail('duplicate_score',lambda s:s['per_origin_metrics'].__setitem__(0,deepcopy(s['per_origin_metrics'][1])))
            fail('missing_contrast',lambda s:s['statistical_analysis']['contrasts'].pop())
            # Metadata claims alone cannot replace real forecast hashes.
            pth=root/forecasts[0]['prediction']['path'];old=pth.read_bytes();pth.write_bytes(old+b'TAMPER')
            try:
                opened.clear()
                try:runner.run(**dict(args,output_dir=root/'changed_forecast'))
                except ValueError:
                    assert not opened and not (root/'changed_forecast').exists();bad.append('changed_forecast')
                else:raise AssertionError('Changed forecast accepted')
            finally:pth.write_bytes(old)
        finally:scorer.load_truth=original_loader
        return dict(status='PASS_SYNTHETIC_EIGHT_WINDOWS48_SCORES20_CONTRASTS_AND_POSTSCORE_ENERGY_GUARDS',
            windows=8,model_names=6,original_frozen_contrasts=20,real_reserved_sources_opened=False,
            model_fits=0,synthetic_target_rows=35712,synthetic_forecast_rows=214272,
            energy_cells=48,hand_daily_peak_arithmetic_checked=True,
            dataset_specific_frozen_rounding_reproduced_independently=True,
            rejected_before_target_loader=bad,all_forecasts_revalidated_before_source_access=True,
            poisoned_outside_window_targets_skipped=True,
            pins={str(H/n):runner.sha(H/n) for n in ['postscore_energy_diagnostics_v1.py',
                'postscore_energy_runner_v1.py','check_postscore_energy_runner_v1.py','primary_method_commitment_v1.json']})


if __name__=='__main__':
    result=main()
    (H/'postscore_energy_runner_checks_v1.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result['status'],len(result['rejected_before_target_loader']),flush=True)
