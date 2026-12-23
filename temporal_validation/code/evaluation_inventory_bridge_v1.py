"""Adapt native completed rosters to the frozen scorer without any truth access.

Both weather scenarios at all eight origins are required. Primary scoring uses
only observed-weather predictions. Proxy predictions are separately inventoried
as descriptive sensitivity data; this bridge never scores either scenario.
"""
from pathlib import Path
import argparse,hashlib,io,json,shutil
import numpy as np
import pandas as pd
import final_score_runner_v2 as scorer
from calendar_policy import schedule
from score_kernel_v2 import META,need,validate_grid,align

SCENARIOS=('observed_weather','past_weather_proxy')


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p,obj):
    with Path(p).open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)


def validate_bindings(release):
    scorer.bound_sources(release);scorer.analysis.validate(release)
    required={(w['dataset'],str(w['origin'].date())) for w in schedule()}
    entries=release['native_roster_bindings']
    need(len(entries)==8 and {(x['dataset'],x['origin']) for x in entries}==required,'Complete eight native producer bindings required')
    names=[m['name'] for m in release['models']]
    need(len(names)==6 and len(set(names))==6,'All six fixed methods required')
    candidate=[m['name'] for m in release['models'] if m['role']=='candidate']
    need(candidate==['half_hurdle_equal4'],'Unchanged H4 primary candidate required')
    need(release.get('primary_weather_scenario')==SCENARIOS[0] and
         release.get('required_weather_scenarios')==list(SCENARIOS),'Weather scenarios changed')
    need(len(release['windows'])==8 and {(x['dataset'],x['origin']) for x in release['windows']}==required,'Eight scoring windows required')
    for entry in entries:
        for key in ['completion_path','verification_path','recipe_path']:
            need(Path(entry[key]).is_absolute(),'Absolute producer paths required')
        need(entry['receipt_binding_key'] in ['release_sha256','primary_method_commitment_sha256'],'Unknown native receipt binding')
    return entries


def collect(release_path,*,release_sha256,output_dir):
    release_path=Path(release_path).resolve();output=Path(output_dir).resolve()
    need(not output.exists(),'Never overwrite evaluation inventory')
    need(sha(release_path)==release_sha256,'Changed evaluation release')
    release=read(release_path);entries=validate_bindings(release)
    root=release_path.parent
    need(output.is_relative_to(root),'Evaluation inventory/snapshots must stay inside the bound scoring directory')
    # A partial cohort is a WAIT, never a completed inventory or score permission.
    missing=[entry[key] for entry in entries for key in ['completion_path','verification_path']
             if not Path(entry[key]).is_file()]
    if missing:return dict(status='WAIT_ALL96_FORECASTS_AND_EIGHT_COMPOSITION_REPLAYS',
        missing=missing,output_created=False,targets_read=False,accuracy_scored=False)
    names={m['name']:m['role'] for m in release['models']}
    windows={(w['dataset'],w['origin']):w for w in release['windows']}
    records=[];pins={str(release_path):release_sha256}
    for entry in entries:
        ds,origin=entry['dataset'],entry['origin'];key=(ds,origin)
        need(sha(entry['recipe_path'])==entry['recipe_sha256'],'Native recipe changed')
        q=read(entry['completion_path']);check=read(entry['verification_path'])
        need(q.get(entry['receipt_binding_key'])==entry['receipt_binding_value'] and
             q.get('accuracy_scored') is False,'Native receipt does not match committed producer')
        need(q.get('status')==entry['completion_status'],'Wrong native completion status')
        need(check.get('status','').startswith('PASS') and check.get('accuracy_scored') is False,
             'Missing successful unscored composition replay')
        items=q['forecasts'];verified=check['forecasts']
        expected={(s,n) for s in SCENARIOS for n in names}
        for label,rows in [('native',items),('replay',verified)]:
            keys=[(x['scenario'],x['model']) for x in rows]
            need(len(keys)==12 and set(keys)==expected,'Incomplete or duplicate '+label+' weather/model roster')
        vmap={(x['scenario'],x['model']):x for x in verified}
        ledger=validate_grid(pd.read_parquet(io.BytesIO(scorer.barrier.blob(windows[key]['ledger'],root))),ds,origin)
        need(len(ledger)==windows[key]['expected_metadata_rows'],'Window metadata population changed')
        for path in [entry['completion_path'],entry['verification_path'],entry['recipe_path']]:pins[path]=sha(path)
        for item in items:
            scenario,name=item['scenario'],item['model'];v=vmap[(scenario,name)]
            need(item['role']==names[name] and item['rows']==len(ledger),'Wrong native role/population')
            need(v['rows']==len(ledger) and v['sha256']==item['sha256'] and
                 v['maximum_replay_difference']==0,'Fixed composition replay differs')
            need(sha(item['path'])==item['sha256'],'Native prediction changed after completion')
            frame=pd.read_parquet(item['path']);values=align(frame,ledger,'prediction_log')
            need(np.isfinite(values).all() and (values>=0).all(),'Invalid forecast, including rows with missing future truth')
            pins[item['path']]=item['sha256']
            records.append(dict(dataset=ds,origin=origin,scenario=scenario,model=name,role=names[name],
                rows=len(ledger),prediction=dict(path=item['path'],sha256=item['sha256']),
                native_completion=dict(path=entry['completion_path'],sha256=pins[entry['completion_path']]),
                composition_verification=dict(path=entry['verification_path'],sha256=pins[entry['verification_path']]),
                native_recipe=dict(path=entry['recipe_path'],sha256=entry['recipe_sha256'])))
        print('NATIVE96_ROSTER_WINDOW_CHECKED',ds,origin,flush=True)
    need(len(records)==96,'Full96cell joint forecast inventory required')
    for p,d in pins.items():need(sha(p)==d,'Artifact changed during inventory collection '+p)
    output.mkdir(parents=True,exist_ok=False)
    inventories={SCENARIOS[0]:dict(release_sha256=release_sha256,weather_scenario=SCENARIOS[0],forecasts=[]),
                 SCENARIOS[1]:dict(schema='descriptive_weather_sensitivity_roster_v1',
                     primary_evaluation_release_sha256=release_sha256,weather_scenario=SCENARIOS[1],forecasts=[])}
    for i,item in enumerate(records):
        receipt_path=output/f'receipt_{i:02d}.json'
        snapshot=output/f'prediction_{i:02d}.parquet'
        shutil.copyfile(item['prediction']['path'],snapshot)
        need(sha(snapshot)==item['prediction']['sha256'],'Forecast snapshot copy differs')
        prediction=dict(path=str(snapshot.resolve()),sha256=item['prediction']['sha256'])
        if item['scenario']==SCENARIOS[1]:
            inventories[SCENARIOS[1]]['forecasts'].append(dict(item,original_prediction=item['prediction'],prediction=prediction))
            continue
        write(receipt_path,dict(release_sha256=release_sha256,state='PREDICTIONS_COMPLETE',
            dataset=item['dataset'],origin=item['origin'],model=item['model'],prediction=prediction,
            weather_scenario=item['scenario'],native_completion=item['native_completion'],
            composition_verification=item['composition_verification'],native_recipe=item['native_recipe'],original_prediction=item['prediction']))
        inventories[item['scenario']]['forecasts'].append(dict(dataset=item['dataset'],origin=item['origin'],model=item['model'],
            prediction=prediction,receipt=dict(path=str(receipt_path.resolve()),sha256=sha(receipt_path))))
    primary=output/'primary_inventory.json';proxy=output/'proxy_inventory.json'
    write(primary,inventories[SCENARIOS[0]]);write(proxy,inventories[SCENARIOS[1]])
    barrier=scorer.barrier.verify(release_path,expected_release_sha256=release_sha256,inventory_path=primary)
    # Proxy grids were checked above. Its distinct schema deliberately cannot
    # be supplied to the primary scorer as an apparently valid inventory.
    report=dict(status='PASS96_NATIVE_FORECASTS_PRIMARY48_BARRIER_AND_PROXY48_GRIDS_NO_TARGET_ACCESS',
        primary_barrier=barrier,proxy_grid_check='PASS48_PROXY_GRIDS_DESCRIPTIVE_ONLY_NOT_PRIMARY_INVENTORY',
        joint_weather_forecasts=96,primary_forecasts=48,proxy_forecasts=48,
        forecast_rows_checked=sum(x['rows'] for x in records),source_pins=pins,
        primary_inventory_sha256=sha(primary),proxy_inventory_sha256=sha(proxy),
        source_target_files_opened=False,accuracy_scored=False,
        scope='Forecast identity, complete-grid and stored composition checks; no accuracy, untouched-data, pretraining-exclusion or literature-superiority claim.')
    write(output/'completion.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release-path',required=True);p.add_argument('--release-sha256',required=True);p.add_argument('--output-dir',required=True)
    a=p.parse_args();result=collect(**vars(a));print(result['status'],flush=True)
