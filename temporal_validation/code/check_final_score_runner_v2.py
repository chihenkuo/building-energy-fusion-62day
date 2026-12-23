"""Exercise barrier, real CSV/ZIP parsers, scoring and frozen contrasts synthetically."""
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime
from copy import deepcopy
import json,zipfile
import numpy as np
import pandas as pd
import final_score_runner_v2 as runner
from calendar_policy import schedule
from history_cleaning_v1 import contract
from prediction_barrier_v2 import digest
H=Path(__file__).resolve().parent

def main():
    with TemporaryDirectory(prefix='synthetic_bound_statistics_',dir=H) as temp:
        root=Path(temp)
        def put(path,value):(root/path).write_text(json.dumps(value,indent=2),encoding='utf8')
        def pin(path):return dict(path=path,sha256=digest((root/path).read_bytes()))
        implementation={}
        for name in runner.MODULES:
            (root/name).write_bytes((H/name).read_bytes());implementation[name]=pin(name)
        (root/'model.bin').write_bytes(b'SYNTHETIC_NOT_REAL_MODEL')
        contrasts=[dict(dataset=ds,candidate='candidate',control='baseline') for ds in runner.kernel.UNITS]
        statistical=dict(schema='frozen_cluster_analysis_v1',method='paired_cluster_percentile_bonferroni',replicates=1000,seed=20261010,
            families=[dict(name=scope,scope=scope,family_alpha=.05,contrasts=deepcopy(contrasts)) for scope in runner.analysis.SCOPES])
        release=dict(schema='independent_prediction_barrier_v2',status='frozen',target_units=runner.kernel.UNITS,
            primary_contrast='Synthetic primary candidate versus baseline at January',weather_policy='Synthetic',adaptation_policy='Synthetic',
            missing_target_policy='Blank missing; zero retained',uncertainty_and_multiplicity_policy='Two separate explicit families; paired cluster bootstrap',
            history_cleaning_policy=contract(),history_cleaning_implementation=pin('history_cleaning_v1.py'),scoring_implementation=implementation,
            statistical_analysis=statistical,models=[dict(name=n,role=r,artifacts=[pin('model.bin')]) for n,r in [('candidate','candidate'),('baseline','control')]],windows=[])
        lines=[b'row_id,building_id,meter,timestamp,meter_reading\n']
        cof={bid:[b'Header_line;4\n',b';Wh;C\n',b';numeric;numeric\n',b'timestamp;ElImp;Tout\n'] for bid in [6396,6397,6398]}
        forecasts=[]
        for i,w in enumerate(schedule()):
            ds=w['dataset'];origin=str(w['origin'].date());times=pd.date_range(origin,periods=1488,freq='h')
            metas=[];natives=[];offsets=[]
            for cluster in range(3):
                bid=42+cluster if ds=='bdg2017' else 6396+cluster
                ids=i*60000+cluster*11000+7*np.arange(1488,dtype='int64')+29
                meta=pd.DataFrame(dict(original_row_id=(1<<48)+ids,building_id=bid,meter=0,site_id=cluster,timestamp=times))
                native=np.resize(np.array([0.,.001,1.001,19.123]),1488)
                for k,t in enumerate(times):
                    token=b'' if k%11==0 else str(native[k]*(1000 if ds=='cofactor2021' else 1)).encode()
                    if ds=='bdg2017':lines.append(f'{ids[k]},{bid},0,{t:%Y-%m-%d %H:%M:%S},'.encode()+token+b'\n')
                    else:
                        cof[bid].append(f'{t:%Y-%m-%dT%H:%M:%S}+0100;'.encode()+token+b';POISON_WEATHER\n')
                        native[k]=float(str(native[k]*1000))*.001
                metas.append(meta);natives.append(native);offsets.extend([.2+.1*cluster]*1488)
            meta=pd.concat(metas,ignore_index=True);native=np.concatenate(natives);offset=np.array(offsets)
            for name,factor in [('candidate',1),('baseline',2)]:
                prediction=meta.copy();prediction['prediction_log']=runner.kernel.primary_transform(native,ds)+factor*offset
                path=f'prediction_{i}_{name}.parquet';prediction.sample(frac=1,random_state=7).to_parquet(root/path,index=False)
                forecasts.append(dict(dataset=ds,origin=origin,model=name,prediction=pin(path)))
            path=f'ledger_{i}.parquet';meta.to_parquet(root/path,index=False)
            release['windows'].append(dict(dataset=ds,origin=origin,ledger=pin(path),expected_metadata_rows=len(meta)))
        lines.append(b'999999,42,0,2017-12-31 23:00:00,\xffPOISON\n');(root/'targets.csv').write_bytes(b''.join(lines))
        with zipfile.ZipFile(root/'targets.zip','w') as z:
            for bid,content in cof.items():
                content.append(b'2021-12-31T23:00:00+0100;\xffPOISON;\xff\n');z.writestr(f'{bid}.txt',b''.join(content))
        release['target_sources']={
            'bdg2017':dict(path=str(root/'targets.csv'),sha256=pin('targets.csv')['sha256'],target_unit=runner.kernel.UNITS['bdg2017'],format='kaggle2017_csv',header=lines[0].decode().strip()),
            'cofactor2021':dict(path=str(root/'targets.zip'),sha256=pin('targets.zip')['sha256'],target_unit=runner.kernel.UNITS['cofactor2021'],format='cofactor_semicolon_zip',source_unit='Wh',buildings=[dict(building_id=bid,member=f'{bid}.txt') for bid in cof])}
        def seal(rel):
            put('release.json',rel);commit=pin('release.json')['sha256'];inventory=dict(release_sha256=commit,forecasts=[])
            for i,f in enumerate(forecasts):
                path=f'receipt_{i}.json';put(path,dict(release_sha256=commit,state='PREDICTIONS_COMPLETE',**f))
                inventory['forecasts'].append(dict(**f,receipt=pin(path)))
            put('inventory.json',inventory);return commit,inventory
        commit,_=seal(release)
        report=runner.run(root/'release.json',expected_release_sha256=commit,inventory_path=root/'inventory.json',output_dir=root/'valid')
        expected=float(np.sqrt(np.mean(np.array([.2,.3,.4])**2)))
        assert len(report['per_origin_metrics'])==16 and report['statistical_analysis']['count']==4
        for x in report['per_origin_metrics']:
            np.testing.assert_allclose(x['rmsle'],expected*(1 if x['model']=='candidate' else 2),atol=1e-12,rtol=0)
            assert x['missing_target_rows']==408 and x['observed_rows']==4056
        for x in report['statistical_analysis']['contrasts']:
            np.testing.assert_allclose(x['point']['gain_pct'],50,atol=1e-12,rtol=0)
            np.testing.assert_allclose(x['intervals']['gain_pct'],[50,50],atol=1e-11,rtol=0)
            assert x['family_size']==2 and x['quantile_tails']==[.0125,.9875]
            assert x['cluster_unit']==('site' if x['dataset']=='bdg2017' else 'building')
        assert report['event_order'][0]['event']=='ALL_PREDICTIONS_VERIFIED' and len(report['event_order'])==9
        assert sum(x['decoded_target_rows'] for x in report['source_access'])==35712
        assert (root/'valid/intervals.json').is_file()
        # Reject invalid frozen analysis before even opening a target source.
        opened=[];original=runner.verified_source
        def spy(*args,**kwargs):opened.append(1);return original(*args,**kwargs)
        runner.verified_source=spy;rejected=[]
        def fail(label,rel,inventory_change=None):
            commit,inv=seal(rel)
            if inventory_change:inventory_change(inv);put('inventory.json',inv)
            opened.clear()
            try:runner.run(root/'release.json',expected_release_sha256=commit,inventory_path=root/'inventory.json',output_dir=root/label)
            except (ValueError,AssertionError,KeyError):
                assert not opened and not (root/label).exists();rejected.append(label)
            else:raise AssertionError('Invalid input accepted '+label)
        try:
            x=deepcopy(release);x.pop('statistical_analysis');fail('no_statistics_contract',x)
            x=deepcopy(release);x['statistical_analysis']['families'].pop();fail('missing_scope',x)
            x=deepcopy(release);x['statistical_analysis']['families'][0]['contrasts'].append(deepcopy(contrasts[0]));fail('duplicate_contrast',x)
            x=deepcopy(release);x['statistical_analysis']['families'][0]['contrasts'][0]['control']='unregistered';fail('unknown_model',x)
            x=deepcopy(release);x['statistical_analysis']['families'][0]['family_size']=1;fail('manual_family_size',x)
            x=deepcopy(release);x['statistical_analysis']['replicates']=100;fail('insufficient_tails',x)
            x=deepcopy(release);x['scoring_implementation'].pop('paired_cluster_intervals_v1.py');fail('missing_interval_implementation',x)
            fail('missing_final_forecast',release,lambda inv:inv['forecasts'].pop())
        finally:runner.verified_source=original
        return dict(status='PASS_SYNTHETIC_EIGHT_WINDOWS_SCORES_AND_FOUR_FROZEN_PAIRED_CONTRASTS',
            checked_at=datetime.now().astimezone().isoformat(),windows=8,models=2,clusters_per_dataset=3,
            synthetic_target_rows_decoded=35712,score_cells=16,contrasts=4,replicates_per_contrast=1000,
            known_gain_percent=50,known_gain_intervals=[50,50],family_sizes_derived=[2,2],rejected_before_source_open=rejected,
            full_forecast_barrier_precedes_all_target_reads=True,poisoned_outside_window_targets_skipped=True,
            source_pins={str(H/name):digest((H/name).read_bytes()) for name in runner.MODULES+[Path(__file__).name]},
            real_sources_opened=False,real_targets_scored=False,model_fits=0,final_experiment_release_frozen=False)

if __name__=='__main__':
    result=main()
    with (H/'final_score_runner_checks_v2.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))
