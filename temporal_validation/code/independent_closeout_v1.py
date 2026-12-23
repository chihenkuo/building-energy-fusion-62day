"""Continue existing frozen producers into scoring, without any new model search.

The only producer-proof adaptation copies an authenticated January replay byte
for byte to its already-bound path. No model, prediction, recipe or frozen
scorer is edited. Failures stop for inspection; no automatic fit/score restart.
"""
from pathlib import Path
from datetime import datetime
import argparse,hashlib,json,time,psutil
import evaluation_inventory_bridge_v1 as bridge
import final_score_runner_v2 as scorer
import postscore_energy_runner_v1 as energy

H=Path(__file__).resolve().parent
J=H.parent/'independent_january_preparation_v1'
RELEASE=H/'final_evaluation_release_v1.json'
RELEASE_SHA='5985c58da202192e3bc2a6cefe4046793000505c1d12d0135fb2eab85a0f8e97'
POLICY=H/'postscore_energy_diagnostics_release_v1.json'
POLICY_SHA='2fe9826309dcfffdf7e07852ab10465257089e0bc10354001a28467d15514ba2'
CONFIG=H/'independent_closeout_release_v1.json'
INVENTORY=H/'final_evaluation_inventory_v1'
SCORES=H/'final_independent_scores_v1'
ENERGY=H/'final_independent_energy_diagnostics_v1'
JAN_REPLAY=J/'bdg2017_prequential_pipeline_v2'/'january_forecast_replay_v1.json'
JAN_CODE=J/'bdg_fixed_forecast_replay_v1.py'
JAN_SHA='a9293f9324f32ec7f521787600d5a7981b8f3f55a9e6526c87828c97d22382e9'
WAIT='WAIT_ALL96_FORECASTS_AND_EIGHT_COMPOSITION_REPLAYS'
PASS='PASS96_NATIVE_FORECASTS_PRIMARY48_BARRIER_AND_PROXY48_GRIDS_NO_TARGET_ACCESS'

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def need(condition,message):
    if not condition:raise RuntimeError(message)

def write(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def event(state,**fields):
    print(json.dumps(dict(time=datetime.now().astimezone().isoformat(),state=state,**fields),ensure_ascii=False),flush=True)

def authenticate(expected):
    need(sha(CONFIG)==expected,'Changed closeout orchestration release')
    config=read(CONFIG)
    for path,digest in config['pins'].items():need(sha(path)==digest,'Changed bound artifact '+path)
    need(sha(RELEASE)==RELEASE_SHA and sha(POLICY)==POLICY_SHA,'Changed evaluation or diagnostic release')
    release=read(RELEASE);policy=read(POLICY)
    for item in release['scoring_implementation'].values():need(sha(item['path'])==item['sha256'],'Changed frozen scorer')
    for path,digest in policy['pins'].items():need(sha(path)==digest,'Changed frozen diagnostic artifact')
    entries=bridge.validate_bindings(release)
    return config,entries

def missing(entries):
    return [(e,key) for e in entries for key in ['completion_path','verification_path'] if not Path(e[key]).is_file()]

def bind_january_proof(entries):
    entry=next(e for e in entries if e['dataset']=='bdg2017' and e['origin']=='2017-01-01')
    target=Path(entry['verification_path']);receipt=Path(entry['completion_path'])
    if target.exists():return 'EXISTING_DECLARED_JANUARY_PROOF'
    if not JAN_REPLAY.is_file() or not receipt.is_file():return 'WAIT_JANUARY_REPLAY'
    # Writers use a new small JSON file. Avoid observing it during serialization.
    if time.time()-JAN_REPLAY.stat().st_mtime<2:return 'WAIT_JANUARY_REPLAY_SERIALIZATION'
    raw=JAN_REPLAY.read_bytes();report=json.loads(raw);roster=read(receipt)
    need(report['status']=='PASS12_BDG_FIXED_FORECASTS_ALL_ROWS_RAW_MAPPING_WEEKLY_FALLBACK_AND_WEIGHTS','Wrong January replay')
    need(report['origin']=='2017-01-01' and report['recipe_sha256']==JAN_SHA,'Wrong January recipe')
    need(report['accuracy_scored'] is False and report['energy_source_read'] is False,'January proof includes target scoring')
    need(report['code_sha256']==sha(JAN_CODE),'Changed January replay implementation')
    need(report['forecast_roster_receipt_sha256']==sha(receipt),'Changed January roster after replay')
    need(roster['status']==entry['completion_status'] and roster['accuracy_scored'] is False,'Incomplete January roster')
    need(roster[entry['receipt_binding_key']]==entry['receipt_binding_value'],'Unbound January producer')
    keys=lambda rows:{(x['scenario'],x['model']):x for x in rows}
    left,right=keys(roster['forecasts']),keys(report['forecasts'])
    expected={(s,m['name']) for s in bridge.SCENARIOS for m in read(RELEASE)['models']}
    need(len(roster['forecasts'])==len(report['forecasts'])==12 and set(left)==set(right)==expected,'Incomplete January proof roster')
    for key,item in left.items():
        verified=right[key]
        need(item['sha256']==verified['sha256'] and item['rows']==verified['rows'] and
             Path(item['path']).resolve()==Path(verified['path']).resolve() and
             verified['maximum_replay_difference']==0,'January proof differs from forecasts')
    need(JAN_REPLAY.read_bytes()==raw,'January proof changed during authentication')
    with target.open('xb') as f:f.write(raw)
    need(sha(target)==sha(JAN_REPLAY),'January proof copy differs')
    event('JANUARY_PROOF_BOUND_BYTE_IDENTICAL',path=str(target),sha256=sha(target))
    return 'BOUND_BYTE_IDENTICAL_JANUARY_PROOF'

def require_live_wait(config,absent):
    # These are producer identities, not arbitrary live Python processes.
    required=set()
    for entry,key in absent:
        if entry['dataset']!='bdg2017':raise RuntimeError('Previously completed COFACTOR artifact disappeared')
        if entry['origin']=='2017-01-01':
            required.add('january_gpu_handoff' if key=='completion_path' else 'prequential_cpu')
        else:required.add('prequential_gpu')
    for name in required:
        spec=config['waiting_producers'][name]
        try:p=psutil.Process(spec['pid'])
        except psutil.NoSuchProcess:raise RuntimeError('Producer missing while required artifact incomplete: '+name)
        need(abs(p.create_time()-spec['created'])<1e-3 and p.is_running(),'Producer identity changed: '+name)
    return sorted(required)

def advance(*,collect=bridge.collect,score=scorer.run,diagnose=energy.run):
    for path in [INVENTORY,SCORES,ENERGY]:need(not path.exists(),'Preserve existing/partial closeout output '+str(path))
    inventory=collect(RELEASE,release_sha256=RELEASE_SHA,output_dir=INVENTORY)
    if inventory['status']==WAIT:
        need(inventory['output_created'] is False and inventory['targets_read'] is False,'Partial inventory cannot authorize scoring')
        return inventory
    need(inventory['status']==PASS and inventory['joint_weather_forecasts']==96 and
         inventory['primary_forecasts']==48 and inventory['proxy_forecasts']==48 and
         inventory['source_target_files_opened'] is False and inventory['accuracy_scored'] is False,
         'All96 forecasts and eight composition proofs required before scoring')
    event('GLOBAL96_FORECAST_BARRIER_COMPLETE_START_FROZEN_SCORING')
    summary=score(RELEASE,expected_release_sha256=RELEASE_SHA,inventory_path=INVENTORY/'primary_inventory.json',output_dir=SCORES)
    need(summary['status']=='COMPLETE_BOUND_SCORING_AND_FROZEN_INTERVALS_NO_MODEL_SELECTION' and
         summary['uncertainty_intervals_computed'] is True and summary['model_fits']==0,
         'Complete frozen scoring required before descriptive diagnostics')
    event('FROZEN_SCORING_COMPLETE_START_DESCRIPTIVE_ENERGY')
    application=diagnose(POLICY,policy_sha256=POLICY_SHA,release_path=RELEASE,release_sha256=RELEASE_SHA,
                         inventory_path=INVENTORY/'primary_inventory.json',summary_path=SCORES/'summary.json',
                         summary_sha256=sha(SCORES/'summary.json'),output_dir=ENERGY)
    need(application['status']=='COMPLETE_DESCRIPTIVE48CELL_ENERGY_DIAGNOSTICS_AFTER_FROZEN_SCORING' and
         application['original_primary_scores_replayed'] is True,'Incomplete diagnostic replay')
    result=dict(status='COMPLETE_FROZEN_INDEPENDENT_SCORING_AND_DESCRIPTIVE_ENERGY_NO_MODEL_SELECTION',
                completed_at=datetime.now().astimezone().isoformat(),release_sha256=RELEASE_SHA,policy_sha256=POLICY_SHA,
                outputs={str(p):sha(p) for p in [INVENTORY/'completion.json',SCORES/'summary.json',ENERGY/'summary.json']},
                model_fits=0,primary_method_changed=False,proxy_accuracy_scored=False,
                scope='Frozen conditional observed-weather accuracy and descriptive native-unit energy errors. Does not establish literature superiority, original architecture or operational savings.')
    write(H/'independent_closeout_completion_v1.json',result)
    event(result['status'])
    return result

def run(expected,once=False):
    config,entries=authenticate(expected)
    if once:
        # Read-only preflight; no January proof copy, inventory creation or truth access.
        absent=missing(entries)
        result=dict(status='READY_NATIVE_ROSTERS' if not absent else WAIT,
                    missing=[e[k] for e,k in absent],targets_read=False,output_created=False)
        if absent:result['authenticated_live_producers']=require_live_wait(config,absent)
        event('READ_ONLY_PREFLIGHT',**result)
        return result
    for path in [INVENTORY,SCORES,ENERGY,H/'independent_closeout_completion_v1.json']:
        need(not path.exists(),'Never restart or overwrite completed/partial evaluation '+str(path))
    last=None;started=time.monotonic()
    while True:
        need(time.monotonic()-started<config['maximum_wait_seconds'],'Closeout observation window expired; do not restart producers')
        bind_january_proof(entries)
        absent=missing(entries)
        if not absent:break
        live=require_live_wait(config,absent)
        state=tuple(e[k] for e,k in absent)
        if state!=last:
            event(WAIT,missing=len(absent),authenticated_live_producers=live,targets_read=False);last=state
        time.sleep(config['poll_seconds'])
    authenticate(expected)
    return advance()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--sha256',required=True);parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    try:run(args.sha256,args.once)
    except Exception as exc:
        event('TERMINAL_CLOSEOUT_FAILURE_NO_AUTOMATIC_RETRY',error_type=type(exc).__name__,message=str(exc));raise
