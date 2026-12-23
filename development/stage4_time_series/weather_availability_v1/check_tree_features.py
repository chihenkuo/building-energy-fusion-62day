import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from prepare import *
from tree_features import main_weather_features,main_patch,scenario_weather,external_features,load_module,load_tree_weather
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
done=read(ROOT/'preparation_completion_v1.json');verify(done['artifact_pins'])
paths,_=sources();weather,pins=load_tree_weather(paths);checks=[]
main_binding=read(RESEARCH/'stage3/local_calendar_temperature/release_v1.json')
ext_binding=read(RESEARCH/'external_candidates/cu_bems/local_calendar_temperature_v1/release_v1.json')
for item in done['outputs']:
    dataset,origin=item['dataset'],item['origin'];raw=weather[dataset]
    future=pd.read_parquet(Path(item['output'])/'future_weather.parquet')
    scenario=scenario_weather(raw,future,origin)
    if dataset=='main':
        inventory=next(x for x in main_binding['prepared_origins'] if x['origin']==origin) if 'prepared_origins' in main_binding else None
        if inventory is None:
            matches=[Path(p) for p in main_binding['input_sha256'] if p.endswith('prepared\\manifest.json') and origin in p]
            need(len(matches)==1,'Ambiguous main preparation');manifest=matches[0]
        else:manifest=Path(inventory['path'])
        need(sha(manifest)==main_binding['input_sha256'][str(manifest)],'Changed main manifest')
        m=read(manifest);role=m['roles']['score_raw'];folder=manifest.parent
        for part in ['features','metadata']:
            p=folder/role[part]['path'];need(sha(p)==role[part]['sha256'],'Changed prepared artifact');pins[str(p)]=sha(p)
        x=pd.read_parquet(folder/role['features']['path']);meta=pd.read_parquet(folder/role['metadata']['path'])
        observed=main_weather_features(raw,origin,item['sites']);counterfactual=main_weather_features(scenario,origin,item['sites'])
        checked=0
        for start in range(0,len(meta),65536):
            xb=x.iloc[start:start+65536].reset_index(drop=True);mb=meta.iloc[start:start+65536].reset_index(drop=True)
            rebuilt,cols=main_patch(xb,mb,observed)
            pd.testing.assert_frame_equal(xb,rebuilt,check_exact=True)
            changed,_=main_patch(xb,mb,counterfactual)
            keep=[c for c in xb if c not in cols];pd.testing.assert_frame_equal(xb[keep],changed[keep],check_exact=True)
            checked+=len(xb)
        checks.append({'dataset':dataset,'origin':origin,'all_rows_observed_weather_feature_replay':checked,'weather_derived_columns':len(cols),'unchanged_nonweather_columns':len(keep)})
    else:
        contract=read(ext_binding['contract']);source=RESEARCH/'external_candidates/cu_bems'
        module=load_module('weather_metadata_grid',source/'monthly_target_store.py')
        meta=module.metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
        original=external_features(meta,raw,contract,origin);changed=external_features(meta,scenario,contract,origin)
        need(list(original)==list(changed),'External feature contract changed')
        stable=['stream_id','floor','load_type','hour','dow','month','dayofyear','weekend','hour_of_week','hour_sin','hour_cos','year_sin','year_cos']
        pd.testing.assert_frame_equal(original[stable],changed[stable],check_exact=True)
        # Source weather table includes the previously saved enriched values.
        saved=pd.read_csv(ext_binding['weather'],parse_dates=['timestamp'])
        helper=load_module('weather_existing_external_features',source/'feature_adapter.py')
        old=helper.build_features(meta,saved,contract,include_context=True)
        pd.testing.assert_frame_equal(original,old,check_exact=True)
        checks.append({'dataset':dataset,'origin':origin,'all_rows_observed_weather_feature_replay':len(meta),'unchanged_nonweather_columns':len(stable)})
    print('CHECKED_FEATURES',dataset,origin,flush=True)
for p in [ROOT/'tree_features.py',Path(__file__)]:pins[str(p)]=sha(p)
write(ROOT/'tree_feature_checks_v1.json',{'status':'PASS_SEVEN_ORIGIN_WEATHER_FEATURE_REPLAY','checks':checks,'pins':pins,'energy_targets_read':False})
