"""Synthetic durable I/O and mocked scheduling; no energy readers/model imports."""
import os
import sys
sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from pathlib import Path
from dataclasses import replace
import argparse
import copy
import datetime
import json
import shutil
import numpy as np
import pandas as pd
import forward_core as core
import preparation_adapter as prep
import storage_adapter as storage
import run_forward as run
from synthetic_checks import fixture, blob, rejects

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]


def synthetic_origin(binding, origin):
    dates = ['2016-01-01', '2016-05-03', '2016-05-05', '2016-06-01', '2016-06-04',
             '2016-06-20', '2016-07-01', '2016-07-05', '2016-07-20', '2016-08-01',
             '2016-08-15', '2016-09-01', '2016-10-01']
    metadata = pd.DataFrame([{'original_row_id': 100*m+i, 'building_id': 200+m, 'meter': m,
        'site_id': m, 'timestamp': pd.Timestamp(t)} for m in range(4) for i, t in enumerate(dates)])[prep.META]
    splits = core.split_metadata(metadata, origin); roles = {}; contract = None
    for name in storage.ROLES:
        meta = splits[name]; x = pd.DataFrame(index=range(len(meta)))
        for col, values in [('building_id', range(2000)), ('site_id', range(30)), ('meter', range(4)),
                            ('primary_use', ['Education', 'Office']), ('building_meter', range(8000))]:
            raw = ['Education']*len(meta) if col == 'primary_use' else (
                meta.building_id*4+meta.meter if col == 'building_meter' else meta[col])
            x[col] = pd.Categorical(raw, categories=values)
        # This fixture validates storage/orchestration, not feature formulas
        # already checked exactly by adapter_mock_v4.
        for j in range(62): x[f'synthetic_numeric_{j:02}'] = (meta.original_row_id.to_numpy()+j).astype('float32')
        contract = prep.feature_contract(x)
        roles[name] = prep.RoleData(meta.copy(), x, None if name == 'score_raw' else np.zeros(len(meta), dtype='float32'))
    return prep.PreparedOrigin(origin, binding.release_sha256, splits, roles, contract, ('Education', 'Office'))


def scorer_receipt(completion, completion_sha, admission, *, passed=True):
    stage = completion['stage']; pilot = stage == 'pilot_july'
    p, r = admission.binding.primary, admission.binding.reference
    pm = .988 if passed else .995
    summary = {p: {'equal_origin_rmsle':pm,'equal_origin_macro':.999,'equal_origin_per_meter_rmsle':{str(m):1.01 for m in range(4)}},
               r: {'equal_origin_rmsle':1.,'equal_origin_macro':1.,'equal_origin_per_meter_rmsle':{str(m):1. for m in range(4)}}}
    by_origin = {o:{p:{'rmsle':pm+(-.01 if i<2 else .02)},r:{'rmsle':1.}} for i,o in enumerate(completion['origins'])}
    a,b=summary[p],summary[r]
    return {'schema_version': 1, 'status': 'MOCK_ONLY_PASS_SCIENTIFIC_SCORING', 'run_id': completion['run_id'],
        'run_manifest_sha256': completion_sha, 'binding_sha256': admission.binding.release_sha256,
        'capacity_audit_sha256': admission.binding.audit_sha256, 'source_sha256': admission.source_pins,
        'stage': stage, 'origins': completion['origins'], 'seeds': completion['seeds'],
        'primary': admission.binding.primary, 'reference': admission.binding.reference,
        'primary_is_reference': core.reference_identity(admission.binding), 'complete': True,
        'checks': {'synthetic_inventory_integrity': True, 'synthetic_resource_integrity': True},
        'equal_origin_metrics':summary,'origin_metrics':by_origin,
        'scientific_gate': {'evaluated': not pilot, 'relative_gain': 1-a['equal_origin_rmsle']/b['equal_origin_rmsle'],
            'equal_origin_macro_harm': a['equal_origin_macro']-b['equal_origin_macro'],
            'origins_improved': sum(by_origin[o][p]['rmsle']<by_origin[o][r]['rmsle'] for o in by_origin),
            'meter_relative_harm': {m:a['equal_origin_per_meter_rmsle'][m]/b['equal_origin_per_meter_rmsle'][m]-1 for m in a['equal_origin_per_meter_rmsle']},
            'pass': passed if not pilot else None, 'reasons': ['SYNTHETIC_SCALARS_ONLY']},
        'admitted': True if pilot else passed, 'admission_scope': 'complete_first_seed_origins' if pilot else ('additional_seeds' if passed else 'none'),
        'reason': 'SYNTHETIC; no scoring of actual outcomes', 'execution_authorized': False, 'sealed_test_authorized': False}


def run_checks(dest):
    calls = []; prepared_calls = []; pin_checks = []
    capacity = (RESEARCH/'stage3/capacity_search/protocol.json').read_bytes()
    release, audit = fixture(capacity)
    audit_path = dest/'synthetic_capacity_audit.json'; audit_path.write_bytes(audit)
    release['capacity_output_audit_path'] = audit_path.relative_to(RESEARCH).as_posix()
    release['source_sha256'] = {str((RESEARCH/p).resolve()): prep.file_sha(RESEARCH/p) for p in run.REQUIRED_CODE}
    release['source_sha256'][str(audit_path.resolve())] = core.digest(audit)
    release['execution_admission'] = {'authorized': True, 'mode': 'mock_only', 'cpu_training_lane_available': True,
        'threads': 2, 'gpu': False, 'sealed_test_authorized': False,
        'budgets': {'meter_seconds': 100., 'origin_seconds': 1000., 'total_seconds': 3000.}}
    release_path = dest/'synthetic_root_binding.json'; release_path.write_bytes(blob(release))
    def verifier(pins, paths):
        assert not any('data_cache' in str(p) for p in paths)
        prep.verify_pins(pins, paths); pin_checks.append(len(paths))
    admission = run.load_admission(RESEARCH, release_path, prep.file_sha(release_path), verifier=verifier)
    checks = {}
    bad = copy.deepcopy(release); bad['execution_admission']['authorized'] = False
    bad_path = dest/'unadmitted_root.json'; bad_path.write_bytes(blob(bad))
    rejects(lambda: run.load_admission(RESEARCH, bad_path, prep.file_sha(bad_path), verifier=verifier))
    bad['execution_admission']['authorized'] = True; bad['execution_admission']['cpu_training_lane_available'] = False
    bad_lane = dest/'occupied_lane_root.json'; bad_lane.write_bytes(blob(bad))
    rejects(lambda: run.load_admission(RESEARCH, bad_lane, prep.file_sha(bad_lane), verifier=verifier))
    broken_audit = json.loads(audit); broken_audit['status'] = 'RUNNING'
    broken_path = dest/'incomplete_capacity_audit.json'; broken_path.write_bytes(blob(broken_audit))
    bad = copy.deepcopy(release); bad['capacity_output_audit_path'] = broken_path.relative_to(RESEARCH).as_posix()
    bad['capacity_output_audit_sha256'] = prep.file_sha(broken_path)
    broken_release = dest/'incomplete_capacity_root.json'; broken_release.write_bytes(blob(bad))
    rejects(lambda: run.load_admission(RESEARCH, broken_release, prep.file_sha(broken_release), verifier=verifier))
    checks['explicit_root_admission_free_CPU2_lane_and_completed_capacity_required']=True

    def loader(research, binding, origin, pins):
        assert pins == admission.source_pins; prepared_calls.append(origin)
        return synthetic_origin(binding, origin)
    def fitter(binding, prepared, family, meter, *, phase, seed, destination, source_pins, budget_seconds, round_choice):
        spec = core.estimator_spec(binding, family, prepared.origin, meter, phase=phase, seed=seed,
            splits=prepared.splits, rounds=round_choice)
        assert budget_seconds > 0 and source_pins == admission.source_pins
        calls.append((prepared.origin, family, meter, phase, seed, spec['num_boost_round']))
        if phase == 'round_selector':
            choice = core.freeze_rounds(family, meter, prepared.origin, train_rows=spec['train_rows'], es_rows=spec['inner_es_rows'], curve=[3.,2.,1.]+[2.]*60)
            eval_meta = prepared.splits['inner_es'].loc[lambda f: f.meter.eq(meter)].reset_index(drop=True)
            n = choice.rounds
        else:
            assert spec['eval_set_role'] is None and spec['early_stopping_rounds'] is None
            choice = None; n = round_choice.rounds
            eval_meta = prepared.splits['score_raw'].loc[lambda f: f.meter.eq(meter)].reset_index(drop=True)
        receipt = {'status': 'MOCK_ONLY_' + ('COMPLETED_SELECTOR' if phase == 'round_selector' else 'COMPLETED_FIXED_ROUND_REFIT'),
            'family': family, 'meter': meter, 'seed': seed, 'origin': prepared.origin, 'rounds': n,
            'outer_targets_available': False, 'cpu_threads': 2, 'GPU_used': False,
            'source_pins_unchanged': True, 'model_serialization_roundtrip_passed': True, 'real_model_fit_executed': False}
        storage.write_json(Path(destination)/'receipt.json', receipt)
        storage.write_json(Path(destination)/'fit_spec.json', spec)
        storage.write_json(Path(destination)/'mock_model.json', {'mock_only': True, 'rounds': n})
        prediction = eval_meta.copy(); prediction['prediction_log'] = np.full(len(prediction), 1., dtype='float32')
        return {'choice': choice, 'receipt': receipt, 'predictions_without_targets': prediction}

    run_root = run.create_run(dest/'runs', 'three_family_mock', admission)
    lock = dest/'mock_cpu2.lock'
    kwargs = {'research': RESEARCH, 'loader': loader, 'fitter': fitter, 'verifier': verifier, 'lock_path': lock}
    rejects(lambda: run.execute_stage(run_root, '2016-11-01', admission, **kwargs))
    # No first-seed stage can bypass the July completion marker.
    try: run.execute_stage(run_root, 'first_seed', admission, **kwargs)
    except FileNotFoundError: pass
    else: raise AssertionError('Skipped July pilot')
    assert calls == prepared_calls == []
    pilot = run.execute_stage(run_root, 'pilot_july', admission, **kwargs)
    assert prepared_calls == ['2016-07-01'] and len(calls) == 24 and len(pilot['predictions']) == 12
    assert all(c[0] == '2016-07-01' and c[4] == core.SEEDS[0] for c in calls)
    rejects(lambda: run.execute_stage(run_root, 'first_seed', admission, **kwargs))
    assert len(calls) == 24 and not (run_root/'first_seed').exists()
    pilot_sha = prep.file_sha(run.completion_path(run_root, 'pilot_july'))
    gate1 = dest/'pilot_integrity_gate.json'; storage.write_json(gate1, scorer_receipt(pilot, pilot_sha, admission))
    first = run.execute_stage(run_root, 'first_seed', admission, gate_path=gate1, gate_sha256=prep.file_sha(gate1), **kwargs)
    assert prepared_calls == ['2016-07-01', '2016-06-01', '2016-08-01'] and len(calls) == 72
    assert len(first['predictions']) == 36 and first['origins'] == list(core.ORIGINS)
    checks['July_integrity_pilot_then_June_August_seed1_no_partial_scientific_gate']=True
    first_sha = prep.file_sha(run.completion_path(run_root, 'first_seed'))
    approved = scorer_receipt(first, first_sha, admission)
    assert run.check_gate(approved, first_sha, first, admission)
    for mutate in [lambda x: x.update(primary=core.BLEND), lambda x: x.update(run_manifest_sha256='0'*64),
                   lambda x: x['scientific_gate']['meter_relative_harm'].update({'3': .03})]:
        bad = copy.deepcopy(approved); mutate(bad)
        rejects(lambda: run.check_gate(bad, first_sha, first, admission))
    boundary=copy.deepcopy(approved); p,r=admission.binding.primary,admission.binding.reference
    boundary['equal_origin_metrics'][p].update(equal_origin_rmsle=.99,equal_origin_macro=1.,
        equal_origin_per_meter_rmsle={str(m):1.02 for m in range(4)})
    for i,o in enumerate(core.ORIGINS):boundary['origin_metrics'][o][p]['rmsle']=[.97,.99,1.01][i]
    boundary['scientific_gate'].update(relative_gain=1-.99,equal_origin_macro_harm=0.,
        origins_improved=2,meter_relative_harm={str(m):1.02-1 for m in range(4)})
    assert (1.02-1)>.02 and run.check_gate(boundary,first_sha,first,admission)
    undefined=copy.deepcopy(approved)
    undefined['equal_origin_metrics'][r]['equal_origin_rmsle']=0.
    undefined['scientific_gate'].update({'relative_gain':None,'pass':False})
    undefined.update(admitted=False,admission_scope='none')
    assert not run.check_gate(undefined,first_sha,first,admission)
    checks['inclusive1pct_2pct_absolute_boundaries_and_undefined_gain_stop']=True
    gate2 = dest/'first_seed_gate.json'; storage.write_json(gate2, approved)
    # Copy only this suite's tiny synthetic completed first-seed artifacts to
    # exercise the stopping branch without mutating the successful branch.
    stop_root = dest/'stopping_branch_mock'; shutil.copytree(run_root, stop_root)
    stopped = scorer_receipt(first, first_sha, admission, passed=False)
    stopgate = dest/'failed_first_seed_gate.json'; storage.write_json(stopgate, stopped)
    before = len(calls)
    result = run.execute_stage(stop_root, 'three_seed', admission, gate_path=stopgate, gate_sha256=prep.file_sha(stopgate), **kwargs)
    assert result['status'] == 'STOPPED_FROZEN_PRIMARY_GATE' and len(calls) == before
    assert not (stop_root/'three_seed').exists()
    all_seeds = run.execute_stage(run_root, 'three_seed', admission, gate_path=gate2, gate_sha256=prep.file_sha(gate2), **kwargs)
    assert len(calls) == 144 and len(all_seeds['predictions']) == 108
    assert len(prepared_calls) == 3 and all(c[3] == 'full_refit' and c[4] in core.SEEDS[1:] and c[5] == 3 for c in calls[72:])
    assert all_seeds['outer_targets_read'] is False and all_seeds['scientific_gate_evaluated_by_runner'] is False
    assert sum(c[3] == 'round_selector' for c in calls) == 36
    checks['three_seed_stage_reuses_durable_prepared_and_frozen_counts_exact144_mock_tasks']=True
    checks['scorer_completion_hash_primary_identity_and_practical_thresholds_fail_closed']=True

    p = first['prepared_origins'][0]; pth = storage.relative_file(run_root, p['manifest_path'])
    restored = storage.load_prepared(pth, p['manifest_sha256'], admission.binding, admission.source_pins, mock_only=True)
    original = synthetic_origin(admission.binding, p['origin'])
    for name in storage.ROLES:
        pd.testing.assert_frame_equal(restored.roles[name].features, original.roles[name].features, check_exact=True)
        pd.testing.assert_frame_equal(restored.roles[name].metadata, original.roles[name].metadata, check_exact=True)
    assert restored.roles['score_raw'].target_log is None
    assert len(restored.roles['score_raw'].features.building_meter.cat.categories) == 8000
    assert restored.roles['score_raw'].features.primary_use.cat.categories.tolist() == ['Education', 'Office']
    read_attempts=[]
    rejects(lambda: storage.load_prepared(pth, '0'*64, admission.binding, admission.source_pins, mock_only=True,
        reader=lambda *a,**k: read_attempts.append(1)))
    assert not read_attempts
    checks['durable_Parquet_NPY_roundtrip_exact_categories_dtypes_IDs_hash_before_decode']=True
    try: run.execute_stage(run_root, 'three_seed', admission, gate_path=gate2, gate_sha256=prep.file_sha(gate2), **kwargs)
    except FileExistsError: pass
    else: raise AssertionError('Completed stage overwritten')
    rr, aa = fixture(capacity, selected_lgb=core.ANCHOR, primary=core.ANCHOR)
    identical = core.bind_candidates(blob(rr), core.digest(blob(rr)), aa, capacity)
    ia = replace(admission, binding=identical)
    prev = {**first, 'primary': identical.primary, 'reference': identical.reference, 'primary_is_reference': True}
    zero = scorer_receipt(prev, first_sha, ia, passed=False)
    zero['scientific_gate'].update(relative_gain=0., equal_origin_macro_harm=0., origins_improved=0,
        meter_relative_harm={str(m): 0. for m in range(4)})
    assert not run.check_gate(zero, first_sha, prev, ia)
    forged = copy.deepcopy(zero); forged['admitted'] = True; forged['scientific_gate']['pass'] = True
    rejects(lambda: run.check_gate(forged, first_sha, prev, ia))
    checks['failed_or_identical_primary_stops_without_reroute_and_completed_stage_immutable']=True
    # Exercise exclusive lane without any worker/model process.
    storage.write_json(lock, {'token': 'occupied', 'pid': -1})
    try:
        with run.lane_lock(lock): raise AssertionError('Occupied lane accepted')
    except FileExistsError: pass
    assert storage.read_json(lock)['token'] == 'occupied'
    checks['exclusive_CPU2_lock_does_not_overwrite_another_owner']=True
    # A fit interruption leaves no completion marker and cannot auto-resume.
    failure_root = run.create_run(dest/'runs', 'injected_failure_mock', admission)
    failed_calls=[]
    def broken_fitter(*args,**kwargs):
        failed_calls.append(1); raise RuntimeError('SYNTHETIC injected worker failure')
    try:
        run.execute_stage(failure_root, 'pilot_july', admission, research=RESEARCH, loader=loader,
            fitter=broken_fitter, verifier=verifier, lock_path=dest/'failure_branch.lock')
    except RuntimeError as exc: assert str(exc)=='SYNTHETIC injected worker failure'
    else: raise AssertionError('Injected fit failure was ignored')
    assert len(failed_calls)==1 and not run.completion_path(failure_root,'pilot_july').exists()
    assert storage.read_json(failure_root/'pilot_july/failure.json')['status']=='INCOMPLETE_NO_AUTOMATIC_RESTART'
    try:
        run.execute_stage(failure_root,'pilot_july',admission,research=RESEARCH,loader=loader,
            fitter=broken_fitter,verifier=verifier,lock_path=dest/'failure_branch.lock')
    except FileExistsError: pass
    else: raise AssertionError('Incomplete stage automatically restarted')
    assert len(failed_calls)==1
    checks['interrupted_fit_preserves_failure_without_completion_or_automatic_restart']=True
    assert 'lightgbm' not in sys.modules and 'xgboost' not in sys.modules
    manifest = storage.read_json(pth)
    interface = {'completion_schema_version': 1, 'completion_required_keys': list(all_seeds),
        'prediction_item': all_seeds['predictions'][0], 'prepared_manifest_path': str(pth.relative_to(dest)),
        'prepared_role_example': {n: manifest['roles'][n] for n in ['full_refit', 'score_raw']},
        'prediction_columns': prep.META+['prediction_log'], 'prediction_dtype': 'float32',
        'paths': 'completion item paths relative to run_root; role artifact paths relative to prepared manifest parent',
        'feature_encoding': 'numeric dtypes unchanged; public categorical columns int32 codes; full values/order in feature_contract',
        'sample_only': True}
    storage.write_json(dest/'scorer_interface_example.json', interface)
    return {'status': 'PASS_DURABLE_STORAGE_AND_ORCHESTRATION_MOCK_ONLY_NOT_EXECUTION_ADMISSION',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'checks': checks, 'check_count': len(checks),
        'mock_fit_tasks': len(calls), 'mock_selectors': sum(c[3] == 'round_selector' for c in calls),
        'mock_fixed_round_refits': sum(c[3] == 'full_refit' for c in calls), 'prepared_origins_generated_successful_run': 3,
        'prepared_origins_generated_including_failure_fixture': len(prepared_calls), 'injected_failed_worker_calls': len(failed_calls),
        'actual_training_cache_reads': 0, 'actual_prediction_or_feature_reads': 0, 'ML_backend_imports': 0,
        'real_or_toy_backend_fits': 0, 'synthetic_Parquet_NPY_files_written': True, 'sealed_test_authorized': False,
        'source_sha256': {n: prep.file_sha(HERE/n) for n in ['storage_adapter.py','run_forward.py','orchestration_mock_checks.py']},
        'limitations': ['Only API-double scheduling; no installed-model integration.', 'Synthetic storage I/O only; no actual cache/schema/large-matrix parity.',
                        'Scientific gate receipts use synthetic scalars, not actual forward predictions/targets.', 'Core/adapters and published study outcomes remain unchanged.']}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--tag', required=True); a=parser.parse_args()
    if Path(a.tag).name != a.tag or a.tag in ('','.','..'): raise ValueError('New local tag required')
    dest=HERE/a.tag; dest.mkdir(exist_ok=False)
    try:
        result=run_checks(dest); storage.write_json(dest/'checks.json', result)
        print(json.dumps({'status': result['status'], 'checks': result['check_count'], 'mock_fit_tasks': result['mock_fit_tasks'],
            'actual_data_reads': 0, 'backend_fits': 0, 'output': str(dest/'checks.json')}))
    except Exception as e:
        storage.write_json(dest/'failure.json', {'status': 'MOCK_CHECK_FAILURE', 'error': repr(e)}); raise


if __name__ == '__main__': main()
