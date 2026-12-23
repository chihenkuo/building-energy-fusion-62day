"""Prediction-only runner for the separately declared validation-policy control.

Default: authenticate prepared artifacts/headers without decoding any targets.
Execution additionally requires a separately frozen release and a free fit lane.
All 24 fits and all three origins precede any new outer scoring.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
FORWARD = HERE.parent/'forward_validation_runner'
RUN = FORWARD/'runs/run_v1'
sys.path.insert(0,str(FORWARD))
import forward_core as core
import preparation_adapter as prep
import storage_adapter as storage
import estimator as est
from eligibility import ARMS, META, ORIGINS

BINDING_SHA = '81d6aa7e045a45592dbf6f536da08dc1fae7b0444e78ed76743b860a3eec932e'
SCORE_SHA = '65f3ceebdc7e29e5d33030214a5d7edda72e150401b5262e929ac96441d5e35d'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checked(path, digest):
    core.need(prep.file_sha(path) == digest, 'Changed input: '+str(path))
    return read(path)


def check_inputs():
    import pyarrow.parquet as pq
    receipt_path = RUN/'continuation_supervisor_v1/scoring_first_seed/scoring_receipt.json'
    old = checked(receipt_path,SCORE_SHA)
    preflight_path = HERE/'metadata_preflight_v1.json'
    preflight = read(preflight_path)
    core.need(preflight['status'] == 'PASS_ACTUAL_METADATA_PREFLIGHT_NO_FITS', 'Missing eligible-roster audit')
    pins = {str(receipt_path):SCORE_SHA,str(preflight_path):prep.file_sha(preflight_path),**preflight['input_sha256']}
    prep.verify_pins(pins,[Path(p) for p in pins])
    core.need(len(preflight['rosters']) == 6 and {(x['origin'],x['arm']) for x in preflight['rosters']} ==
              {(o,a) for o in ORIGINS for a in ARMS}, 'Incomplete or duplicate eligibility roster')
    binding_path = FORWARD/'root_execution_binding_v1.json'
    release = checked(binding_path,BINDING_SHA)
    audit_path = storage.relative_file(RESEARCH,release['capacity_output_audit_path'])
    capacity_path = HERE.parent/'capacity_search/protocol.json'
    binding = core.bind_candidates(binding_path.read_bytes(),BINDING_SHA,audit_path.read_bytes(),capacity_path.read_bytes())
    pins.update({str(p):prep.file_sha(p) for p in (binding_path,audit_path,capacity_path)})
    origins = []
    for origin in ORIGINS:
        path = RUN/('pilot_july' if origin == '2016-07-01' else 'first_seed')/origin/'prepared/manifest.json'
        digest = old['input_sha256'][str(path)]
        m = checked(path,digest)
        core.need(m['status'] == 'COMPLETE_PREPARED_ORIGIN' and m['complete'] and not m['mock_only'] and
                  m['origin'] == origin and m['binding_sha256'] == BINDING_SHA, 'Wrong prepared origin')
        core.need(m['outer_targets_stored'] is False and m['roles']['score_raw']['target'] is None, 'Outer targets forbidden')
        core.need(len(m['feature_contract']['columns']) == 67, 'Wrong representation')
        pins[str(path)] = digest
        for name in ('forward_core.py','preparation_adapter.py','storage_adapter.py','estimator_adapter.py'):
            source = FORWARD/name
            core.need(prep.file_sha(source) == m['source_sha256'][str(source)], 'Original helper source changed')
            pins[str(source)] = m['source_sha256'][str(source)]
        for artifact in m['artifacts']: storage.verify_artifact(path.parent,artifact)
        roles = {}
        for role in storage.ROLES:
            item = m['roles'][role]
            meta = pq.ParquetFile(storage.relative_file(path.parent,item['metadata']['path']))
            features = pq.ParquetFile(storage.relative_file(path.parent,item['features']['path']))
            core.need(meta.schema_arrow.names == META and features.schema_arrow.names == m['feature_contract']['columns'], 'Stored header differs')
            core.need(meta.metadata.num_rows == features.metadata.num_rows == item['rows'], 'Stored row lengths differ')
            roles[role] = item['rows']
        origins.append({'origin':origin,'path':str(path),'sha256':digest,'roles':roles})
    for p in (Path(__file__),HERE/'estimator.py',HERE/'eligibility.py',HERE/'protocol_v1.json'):
        pins[str(p.resolve())] = prep.file_sha(p)
    prep.verify_pins(pins,[Path(p) for p in pins])
    return binding, preflight, origins, pins, {
        'status':'PASS_VALIDATION_SUPPORT_PREPARED_INPUTS_NO_FITS','origins':origins,
        'prepared_artifacts_hash_verified':True,'feature_values_decoded':False,
        'project_target_values_decoded':False,'real_model_fits':0,
        'original_binding_used_only_for_data_and_recipe_comparability':True}


def busy_process_ids(entries,own_pid):
    indexed = {x['ProcessId']:x for x in entries}
    ancestors, current = {own_pid}, own_pid
    while current in indexed:
        parent = indexed[current].get('ParentProcessId')
        if not parent or parent in ancestors: break
        ancestors.add(parent); current = parent
    markers = ('run_forward.py','run_external.py','run_backend_smoke_2018.py','run_ablation.py','run_control.py',
               'continue_admitted_run_v1.ps1','continue_external_sequence_v1.ps1','continue_external_sequence_v1.py',
               'continue_controls.ps1','continue_controls.py','run_backend_smoke.py')
    return [x['ProcessId'] for x in entries if x['ProcessId'] not in ancestors and
            any(s in (x.get('CommandLine') or '') for s in markers)]


def check_lane():
    core.need(os.name == 'nt','This release uses the Windows process lane')
    terminal = {}
    expected = [
        (RUN/'continuation_supervisor_v1/events.jsonl',{'COMPLETE_ADMITTED_FORWARD_SEQUENCE','STOPPED_SCIENTIFIC_GATE'}),
        (RESEARCH/'external_candidates/cu_bems/external_supervision_v1/events.jsonl',{'COMPLETE_EXTERNAL_REPLICATION'}),
        (HERE.parent/'control_sequence/supervision_v1/events.jsonl',{'COMPLETE_FIXED_DEVELOPMENT_CONTROLS'})]
    for path, states in expected:
        event = json.loads(path.read_text(encoding='utf-8-sig').strip().splitlines()[-1])
        core.need(event['state'] in states,'Predecessor is not successfully terminal: '+str(path))
        terminal[str(path)] = {'last_event':event,'sha256':prep.file_sha(path)}
    command = "Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|pythonw|pwsh|powershell)(\\.exe)?$' } | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
    r = subprocess.run(['pwsh','-NoProfile','-Command',command],check=True,capture_output=True,text=True)
    entries = json.loads(r.stdout) if r.stdout.strip() else []
    if isinstance(entries,dict): entries = [entries]
    busy = busy_process_ids(entries,os.getpid())
    core.need(not busy,'Another fitting worker/supervisor is live: '+str(busy))
    return terminal


def validate_release(path,digest,pins):
    packet = checked(path,digest)
    core.need(packet['status'] == 'FROZEN_VALIDATION_SUPPORT_CONTROL_RELEASE' and packet['maximum_real_fits'] == 24,
              'Wrong control release')
    core.need(packet['outer_scoring_after_all_predictions'] is True and packet['final_test_authorized'] is False,
              'Wrong evaluation boundary')
    frozen = packet['source_sha256']
    core.need(all(frozen.get(p) == h for p,h in pins.items()),'Release does not cover all current inputs')
    core.need(frozen.get(str(HERE/'score_control.py')) is not None,'Independent scorer must be frozen before fitting')
    prep.verify_pins(frozen,[Path(p) for p in frozen])
    return frozen


def run(output,release_path,release_sha):
    predecessors = check_lane()
    binding,preflight,origins,pins,checks = check_inputs()
    frozen = validate_release(Path(release_path).resolve(),release_sha,pins)
    output = Path(output).resolve()
    core.need(output.is_relative_to(HERE/'runs') and output != HERE/'runs','Fresh output inside control runs required')
    output.mkdir(parents=True,exist_ok=False)
    est.dump(output/'run.json',{'status':'STARTED_VALIDATION_SUPPORT_CONTROL','source_sha256':frozen,
        'predecessors':predecessors,'input_checks':checks,'release_path':str(Path(release_path).resolve()),
        'release_sha256':release_sha,'expected_real_fits':24,'outer_targets_available':False,'final_test_accessed':False})
    fits,predictions,selections = [],[],[]
    try:
        for item in origins:
            path = Path(item['path']); manifest = read(path)
            prepared = storage.load_prepared(path,item['sha256'],binding,manifest['source_sha256'])
            selected = {}
            for phase in ('round_selector','full_refit'):
                for arm in ARMS:
                    roster = next(x for x in preflight['rosters'] if (x['origin'],x['arm']) == (item['origin'],arm))
                    for family in est.FAMILIES:
                        selection = selected.get((arm,family)) if phase == 'full_refit' else None
                        choice = None if selection is None else core.RoundChoice(family,0,item['origin'],selection['rounds'],
                            selection['evaluated_rounds'],'new_validation_policy_control')
                        # This recreates only the original recipe and training-population checks.
                        # The independent control adapter applies the declared validation subset.
                        spec = core.estimator_spec(binding,family,item['origin'],0,phase=phase,seed=est.SEED,
                                                   splits=prepared.splits,rounds=choice)
                        dest = output/item['origin']/arm/family/phase
                        result = est.fit_control(prepared=prepared,family=family,arm=arm,phase=phase,original_spec=spec,
                            expected_roster=roster,destination=dest,source_pins=frozen,selection=selection)
                        core.need(result['receipt']['real_model_fit_executed'],'Mock result forbidden in real runner')
                        fits.append({'origin':item['origin'],'arm':arm,'family':family,'phase':phase,
                                     'receipt_path':str(dest/'receipt.json'),'receipt_sha256':prep.file_sha(dest/'receipt.json')})
                        if phase == 'round_selector':
                            selected[arm,family] = result['selection']; selections.append(result['selection'])
                        else:
                            frame = result['predictions_without_targets']
                            meta = prepared.roles['score_raw'].metadata.loc[lambda f:f.meter.eq(0)].reset_index(drop=True)
                            predictions.append({'origin':item['origin'],'arm':arm,'family':family,'meter':0,
                                **storage.save_prediction(frame,meta,output/item['origin']/arm/family/'predictions.parquet')})
                        del result; gc.collect()
            for artifact in manifest['artifacts']: storage.verify_artifact(path.parent,artifact)
            del prepared; gc.collect()
        core.need(len(fits) == 24 and len(predictions) == len(selections) == 12,'Incomplete control roster')
        prep.verify_pins(frozen,[Path(p) for p in frozen])
        artifacts = [storage.record(p,output) for p in sorted(output.rglob('*')) if p.is_file()]
        est.dump(output/'completion.json',{'status':'COMPLETE_VALIDATION_SUPPORT_PREDICTIONS_PENDING_INDEPENDENT_SCORING',
            'origins':list(ORIGINS),'arms':list(ARMS),'families':list(est.FAMILIES),'real_model_fits':24,
            'fits':fits,'predictions':predictions,'selections':selections,'prepared':origins,'artifacts':artifacts,
            'source_sha256':frozen,'source_unchanged':True,'outer_targets_read':False,'final_test_accessed':False,
            'original_results_preserved':True,'unchanged_other_meters_reused_by_independent_scorer':True})
        print(json.dumps({'status':'COMPLETE_VALIDATION_SUPPORT_PREDICTIONS_PENDING_INDEPENDENT_SCORING','output':str(output)}))
    except Exception as exc:
        est.dump(output/'failure.json',{'status':'INCOMPLETE_NO_AUTOMATIC_RESTART','error':repr(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output'); parser.add_argument('--release'); parser.add_argument('--sha256')
    args = parser.parse_args()
    if args.execute:
        core.need(all((args.output,args.release,args.sha256)),'Fresh output and externally hashed release required')
        run(args.output,args.release,args.sha256)
    else:
        *_, pins, check = check_inputs()
        if args.output: est.dump(Path(args.output),{**check,'source_sha256':pins})
        print(json.dumps(check,ensure_ascii=False))
