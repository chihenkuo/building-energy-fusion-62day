"""Single-origin matched hurdle control. Default is input checks, never training.

The prepared feature/row contract is reused from the completed July forward run.
Prediction generation has no outer target loader. Independent scoring is separate.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
import gc
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
FORWARD = HERE.parent/'forward_validation_runner'
sys.path.insert(0, str(FORWARD))
import forward_core as core
import preparation_adapter as prep
import storage_adapter as storage
import estimator

BINDING_SHA = '81d6aa7e045a45592dbf6f536da08dc1fae7b0444e78ed76743b860a3eec932e'
PREPARED_SHA = 'cab15ae69128188df355c8d598154ba65ce5814142254650f259b21002dfd1ce'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()


def dump(path, data):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def check_inputs():
    import pyarrow.parquet as pq
    protocol = read(HERE/'protocol_v1.json')
    path = (HERE/protocol['source_prepared_manifest']).resolve()
    core.need(sha(path) == protocol['source_prepared_manifest_sha256'] == PREPARED_SHA, 'Prepared manifest changed')
    manifest = read(path)
    core.need(manifest['status'] == 'COMPLETE_PREPARED_ORIGIN' and manifest['complete'] and not manifest['mock_only'], 'Incomplete prepared data')
    core.need(manifest['origin'] == '2016-07-01' and manifest['binding_sha256'] == BINDING_SHA, 'Wrong source split')
    core.need(manifest['outer_targets_stored'] is False and manifest['roles']['score_raw']['target'] is None, 'Outer targets forbidden')
    core.need(len(manifest['feature_contract']['columns']) == 67, 'Wrong feature contract')
    for artifact in manifest['artifacts']: storage.verify_artifact(path.parent, artifact)
    roles = {}
    for role in storage.ROLES:
        item = manifest['roles'][role]
        features = pq.ParquetFile(storage.relative_file(path.parent, item['features']['path']))
        metadata = pq.ParquetFile(storage.relative_file(path.parent, item['metadata']['path']))
        core.need(features.metadata.num_rows == metadata.metadata.num_rows == item['rows'], 'Feature/metadata length differs')
        core.need(features.schema_arrow.names == manifest['feature_contract']['columns'], 'Stored feature names differ')
        core.need(metadata.schema_arrow.names == META, 'Metadata contains unexpected columns')
        roles[role] = {'rows':item['rows'], 'columns':len(features.schema_arrow.names), 'has_target':item['target'] is not None}
    for source in ('forward_core.py', 'preparation_adapter.py', 'storage_adapter.py'):
        full = str((FORWARD/source).resolve())
        core.need(sha(full) == manifest['source_sha256'][full], 'Reused source changed: '+source)
    binding_path = FORWARD/'root_execution_binding_v1.json'
    core.need(sha(binding_path) == BINDING_SHA, 'Source split binding changed')
    release = read(binding_path)
    audit_path = storage.relative_file(RESEARCH, release['capacity_output_audit_path'])
    binding = core.bind_candidates(binding_path.read_bytes(), BINDING_SHA, audit_path.read_bytes(),
                                   (HERE.parent/'capacity_search/protocol.json').read_bytes())
    reference_spec = path.parent.parent/'fits/full_meter_lgb_standard_clock_context_cap9999/meter0/round_selector_20261009/fit_spec.json'
    params = read(reference_spec)['parameters']
    core.need(all(params[k] == v for k,v in estimator.COMMON.items()), 'Common training settings no longer match reference')
    return path, manifest, binding, {'status':'PASS_PREPARED_ARTIFACTS_AND_HEADERS_NO_FITS',
        'roles':roles, 'artifacts_verified':len(manifest['artifacts']), 'outer_targets_read':False,
        'feature_values_decoded':False, 'training_target_values_decoded':False, 'model_fits':0}


def busy_process_ids(entries, own_pid):
    # Shell/python launch ancestors repeat this script's command line. They are
    # not competing fits, whereas siblings, children, and unrelated supervisors are.
    indexed = {x['ProcessId']:x for x in entries}
    ancestors = {own_pid}
    current = own_pid
    while current in indexed:
        parent = indexed[current].get('ParentProcessId')
        if not parent or parent in ancestors: break
        ancestors.add(parent); current = parent
    names = ('run_forward.py','run_external.py','run_backend_smoke_2018.py','run_ablation.py','run_control.py',
             'continue_admitted_run_v1.ps1','continue_external_sequence_v1.ps1')
    return [x['ProcessId'] for x in entries if x['ProcessId'] not in ancestors and
            any(name in (x.get('CommandLine') or '') for name in names)]


def check_predecessors(aligned_manifest, aligned_sha):
    core.need(os.name == 'nt', 'Process-lane check is implemented for this Windows workspace')
    main_events = FORWARD/'runs/run_v1/continuation_supervisor_v1/events.jsonl'
    external_events = RESEARCH/'external_candidates/cu_bems/external_supervision_v1/events.jsonl'
    final = lambda p: json.loads(p.read_text(encoding='utf-8-sig').strip().splitlines()[-1])
    core.need(final(main_events)['state'] in ('COMPLETE_ADMITTED_FORWARD_SEQUENCE','STOPPED_SCIENTIFIC_GATE'), 'Forward sequence is not terminal')
    core.need(final(external_events)['state'] == 'COMPLETE_EXTERNAL_REPLICATION', 'External sequence is not complete')
    core.need(aligned_manifest is not None and aligned_sha is not None, 'Aligned-weather predecessor receipt required')
    aligned_manifest = Path(aligned_manifest).resolve()
    core.need(aligned_manifest.is_relative_to(HERE.parent/'aligned_current_weather_ablation'), 'Wrong aligned-weather output location')
    core.need(sha(aligned_manifest) == aligned_sha, 'Aligned-weather receipt changed')
    aligned = read(aligned_manifest)
    core.need(aligned['status'] == 'COMPLETED_FIXED_ABLATION_PENDING_INDEPENDENT_OUTPUT_AUDIT' and
              aligned['completed_meters'] == [0,1,2,3] and aligned['new_model_fits'] == 4, 'Aligned-weather fits incomplete')
    command = "Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|pythonw|pwsh|powershell)(\\.exe)?$' } | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
    process = subprocess.run(['pwsh','-NoProfile','-Command',command], check=True, capture_output=True, text=True)
    entries = json.loads(process.stdout) if process.stdout.strip() else []
    if isinstance(entries, dict): entries = [entries]
    busy = busy_process_ids(entries, os.getpid())
    core.need(not busy, 'Another fit process or reserved supervisor is still live: '+str(busy))
    return {'main_terminal':final(main_events), 'external_terminal':final(external_events),
            'aligned_manifest':str(aligned_manifest), 'aligned_manifest_sha256':aligned_sha,
            'process_lane_checked':True}


def run(output, aligned_manifest, aligned_sha):
    predecessors = check_predecessors(aligned_manifest, aligned_sha)
    path, manifest, binding, checks = check_inputs()
    output = Path(output).resolve()
    core.need(output.is_relative_to(HERE/'runs'), 'Output must be a fresh directory inside matched_hurdle/runs')
    output.mkdir(parents=True, exist_ok=False)
    sources = {str(p.resolve()):sha(p) for p in (Path(__file__), HERE/'estimator.py', HERE/'score_control.py', HERE/'protocol_v1.json', path)}
    dump(output/'run.json', {'status':'STARTED', 'origin':manifest['origin'], 'candidate':'full_meter_lgb127_hurdle_aligned67',
         'source_sha256':sources, 'predecessors':predecessors, 'input_checks':checks, 'expected_real_fits':16,
         'sealed_test_accessed':False, 'outer_labels_available':False})
    try:
        prepared = storage.load_prepared(path, PREPARED_SHA, binding, manifest['source_sha256'])
        selections = {}; fits = []; predictions = []
        # Complete every prior-period selector before any full refit.
        for phase in ('selector', 'refit'):
            train = prepared.roles['inner_fit' if phase == 'selector' else 'full_refit']
            evaluate = prepared.roles['inner_es' if phase == 'selector' else 'score_raw']
            for meter in range(4):
                take = train.metadata.meter.eq(meter).to_numpy()
                score_take = evaluate.metadata.meter.eq(meter).to_numpy()
                tx, ty = train.features.loc[take], train.target_log[take]
                vx = evaluate.features.loc[score_take]
                meta = evaluate.metadata.loc[score_take].reset_index(drop=True)
                vy = evaluate.target_log[score_take] if phase == 'selector' else None
                heads = {}
                for head in ('occurrence', 'positive_log'):
                    result = estimator.fit_head(head=head, phase=phase, train_features=tx, train_log_target=ty,
                        predict_features=vx, destination=output/'fits'/f'meter{meter}'/head/phase,
                        inner_es_log_target=vy, fixed_rounds=selections.get((meter,head)) if phase == 'refit' else None)
                    receipt_path = output/'fits'/f'meter{meter}'/head/phase/'receipt.json'
                    fits.append({'meter':meter, 'head':head, 'phase':phase, 'receipt_path':str(receipt_path), 'receipt_sha256':sha(receipt_path)})
                    if phase == 'selector': selections[meter,head] = result['rounds']
                    else: heads[head] = result['prediction']
                if phase == 'refit':
                    combined = estimator.combine(heads['occurrence'], heads['positive_log'])
                    frame = meta.copy(); frame['prediction_log'] = combined
                    predpath = output/f'meter{meter}_predictions.parquet'
                    predictions.append({'meter':meter, **storage.save_prediction(frame, meta, predpath)})
                    components = meta.copy()
                    components['probability_positive'] = heads['occurrence']
                    components['conditional_positive_log'] = heads['positive_log']
                    storage.parquet_write(components, output/f'meter{meter}_components.parquet')
                del tx,ty,vx,vy,heads,result
                gc.collect()
        core.need(len(fits) == 16 and len(predictions) == 4, 'Incomplete control')
        for p,h in sources.items(): core.need(sha(p) == h, 'Source changed while fitting')
        for artifact in manifest['artifacts']: storage.verify_artifact(path.parent, artifact)
        artifacts = [storage.record(p, output) for p in sorted(output.rglob('*')) if p.is_file()]
        dump(output/'completion.json', {'status':'COMPLETE_MATCHED_HURDLE_PREDICTIONS_PENDING_INDEPENDENT_SCORING',
             'origin':manifest['origin'], 'source_sha256':sources, 'prepared_manifest_sha256':PREPARED_SHA,
             'round_choices':[{'meter':m,'head':h,'rounds':n} for (m,h),n in selections.items()],
             'fits':fits, 'predictions':predictions, 'artifacts':artifacts, 'real_model_fits':16,
             'outer_targets_read':False, 'sealed_test_accessed':False, 'source_unchanged':True})
        print(json.dumps({'status':'COMPLETE_MATCHED_HURDLE_PREDICTIONS_PENDING_INDEPENDENT_SCORING','output':str(output)}))
    except Exception as exc:
        dump(output/'failure.json', {'status':'INCOMPLETE_NO_AUTOMATIC_RESTART','error':repr(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--output')
    parser.add_argument('--aligned-manifest'); parser.add_argument('--aligned-sha256')
    args = parser.parse_args()
    if args.execute:
        core.need(args.output is not None, 'New output path required')
        run(args.output, args.aligned_manifest, args.aligned_sha256)
    else:
        _,_,_,check = check_inputs()
        if args.output: dump(Path(args.output), check)
        print(json.dumps(check, ensure_ascii=False))
