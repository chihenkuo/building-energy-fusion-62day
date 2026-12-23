"""Sequential forward-development stages; real execution requires root admission.

This entry is implemented but only mock integration has been exercised. It never
opens outer targets: the independent scorer consumes immutable stage manifests.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from pathlib import Path
from dataclasses import asdict, dataclass
from contextlib import contextmanager
import argparse
import gc
import json
import math
import time
import uuid
import forward_core as core
import preparation_adapter as prep
import estimator_adapter as est
import storage_adapter as storage

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
STAGES = {'pilot_july': (('2016-07-01',), (core.SEEDS[0],)),
          'first_seed': (core.ORIGINS, (core.SEEDS[0],)),
          'three_seed': (core.ORIGINS, core.SEEDS)}
REQUIRED_CODE = tuple(prep.SOURCE_PINS) + (
    'stage3/forward_validation_plan/protocol_draft_v2.json', 'stage3/capacity_search/protocol.json',
    'stage3/forward_validation_runner/forward_core.py', 'stage3/forward_validation_runner/preparation_adapter.py',
    'stage3/forward_validation_runner/estimator_adapter.py', 'stage3/forward_validation_runner/storage_adapter.py',
    'stage3/forward_validation_runner/run_forward.py')
REQUIRED_SCORER = ('stage3/forward_validation_scoring/score_forward.py',
                   'stage3/forward_validation_scoring/scoring_config.json')


@dataclass(frozen=True)
class Admission:
    binding: core.Binding
    source_pins: dict
    budgets: dict
    mock_only: bool
    release_path: str
    audit_path: str


def small_json_bytes(path):
    p = Path(path); core.need(p.stat().st_size <= 4_000_000, 'Expected a small root/audit JSON receipt')
    return p.read_bytes()


def load_admission(research, release_path, expected_release_sha256, *, verifier=prep.verify_pins):
    """Same completed-capacity binding JSON, with explicit execution fields.

    No default admission, candidate inference, or test unlock exists.
    """
    research = Path(research).resolve(); release_path = Path(release_path).resolve()
    raw = small_json_bytes(release_path)
    core.need(bool(expected_release_sha256) and core.digest(raw) == expected_release_sha256, 'Root binding must be externally pinned')
    release = json.loads(raw); a = release.get('execution_admission', {})
    if a.get('authorized') is not True: raise PermissionError('Explicit root forward-development execution admission is absent')
    core.need(a.get('mode') in ('real', 'mock_only') and a.get('cpu_training_lane_available') is True
              and a.get('threads') == 2 and a.get('gpu') is False and a.get('sealed_test_authorized') is False,
              'Root must reserve the single CPU2 lane; final test/GPU are forbidden')
    budgets = a.get('budgets', {})
    core.need(set(budgets) == {'meter_seconds', 'origin_seconds', 'total_seconds'} and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in budgets.values()),
        'Root must bind concrete positive meter/origin/total active-wall budgets')
    audit_path = storage.relative_file(research, release['capacity_output_audit_path'])
    audit = small_json_bytes(audit_path); capacity_path = research/'stage3/capacity_search/protocol.json'
    if a['mode'] == 'real':
        core.need(release.get('fixture_only') is not True and json.loads(audit).get('fixture_only') is not True,
                  'Synthetic capacity fixtures cannot authorize real execution')
    binding = core.bind_candidates(raw, expected_release_sha256, audit, small_json_bytes(capacity_path))
    pins = release.get('source_sha256', {})
    required = [research/p for p in REQUIRED_CODE] + [audit_path]
    if a['mode'] == 'real':
        required += [research/p for p in REQUIRED_SCORER]
        required += [research/'data_cache'/n for n in prep.CACHES]
        required += [research.parent/'building_metadata.csv', research.parent/'weather_train.csv']
    core.need(all(str(p.resolve()) in pins for p in required), 'Root source/input pins are incomplete')
    core.need(pins[str(audit_path)] == binding.audit_sha256, 'Audited output source pin differs')
    for rel, expected in prep.SOURCE_PINS.items():
        core.need(pins[str((research/rel).resolve())] == expected, 'Root helper/clarification pin differs')
    core.need(pins[str((research/'stage3/forward_validation_plan/protocol_draft_v2.json').resolve())] == core.FORWARD_SHA,
              'Wrong forward protocol pin')
    verifier(pins, [Path(p) for p in pins])
    return Admission(binding, pins, budgets, a['mode'] == 'mock_only', str(release_path), str(audit_path))


def create_run(parent, tag, admission):
    dest = est.immutable_tag(parent, tag, admission.binding)
    storage.write_json(dest/'run.json', {'schema_version': 1, 'run_id': tag, 'binding_sha256': admission.binding.release_sha256,
        'capacity_audit_sha256': admission.binding.audit_sha256, 'release_path': admission.release_path,
        'source_sha256': admission.source_pins, 'budgets': admission.budgets, 'mock_only': admission.mock_only,
        'primary': admission.binding.primary, 'reference': admission.binding.reference,
        'primary_is_reference': core.reference_identity(admission.binding), 'unique_families': list(admission.binding.unique_families),
        'orchestrator_supports_execution': True, 'real_backend_integration_previously_validated': False,
        'stage_order': list(STAGES), 'sealed_test_authorized': False})
    return dest


def _identity(run, admission):
    b = admission.binding
    core.need(run['binding_sha256'] == b.release_sha256 and run['capacity_audit_sha256'] == b.audit_sha256
              and run['source_sha256'] == admission.source_pins and run['budgets'] == admission.budgets
              and run['mock_only'] == admission.mock_only and run['primary'] == b.primary and run['reference'] == b.reference
              and run['primary_is_reference'] == core.reference_identity(b) and run['unique_families'] == list(b.unique_families),
              'Run identity/admission changed')


def completion_path(run_root, stage): return Path(run_root)/stage/'completion_manifest.json'


def _verify_inventory(run_root, manifest):
    for p in manifest['predictions']:
        storage.verify_artifact(run_root, p)
        core.need(prep.file_sha(storage.relative_file(run_root, p['fit_receipt_path'])) == p['fit_receipt_sha256'], 'Fit receipt changed')
    for p in manifest['prepared_origins']:
        path = storage.relative_file(run_root, p['manifest_path'])
        core.need(prep.file_sha(path) == p['manifest_sha256'], 'Prepared completion changed')
        m = storage.read_json(path)
        for a in m['artifacts']: storage.verify_artifact(path.parent, a)
    for p in manifest['frozen_rounds']:
        core.need(prep.file_sha(storage.relative_file(run_root, p['path'])) == p['sha256'], 'Frozen rounds changed')
    for task in manifest['fit_inventory']:
        for artifact in task['artifacts']: storage.verify_artifact(run_root, artifact)


def _roster(manifest, binding):
    stage = manifest['stage']; origins, seeds = STAGES[stage]
    core.need(manifest['origins'] == list(origins) and manifest['seeds'] == list(seeds), 'Stage scope changed')
    expected = {(o, f, s, m) for o in origins for f in binding.unique_families for s in seeds for m in range(4)}
    found = [(p['origin'], p['family'], p['seed'], p['meter']) for p in manifest['predictions']]
    core.need(len(found) == len(expected) and set(found) == expected, 'Incomplete/duplicate prediction roster')
    core.need({p['origin'] for p in manifest['prepared_origins']} == set(origins)
              and len(manifest['prepared_origins']) == len(origins), 'Prepared origin roster changed')
    core.need({p['origin'] for p in manifest['frozen_rounds']} == set(origins)
              and len(manifest['frozen_rounds']) == len(origins), 'Frozen round origin roster changed')


def read_completion(run_root, stage, admission):
    m = storage.read_json(completion_path(run_root, stage)); _identity(m, admission)
    core.need(m['stage'] == stage and m['run_id'] == storage.read_json(Path(run_root)/'run.json')['run_id'],
              'Completion marker belongs to another stage/run')
    core.need(m['complete'] is True and m['status'] == ('MOCK_ONLY_' if admission.mock_only else '') + 'COMPLETE_FORWARD_PREDICTIONS',
              'Previous stage incomplete or wrong mode')
    _roster(m, admission.binding); _verify_inventory(run_root, m)
    return m


def check_gate(receipt, expected_completion_sha, previous, admission):
    """Consume independent scalar receipt; never rerank primary or read labels."""
    b = admission.binding; stage = previous['stage']
    core.need(receipt['status'] == ('MOCK_ONLY_' if admission.mock_only else '') + 'PASS_SCIENTIFIC_SCORING'
              and receipt['schema_version'] == 1 and receipt['run_id'] == previous['run_id']
              and receipt['run_manifest_sha256'] == expected_completion_sha and receipt['binding_sha256'] == b.release_sha256
              and receipt['capacity_audit_sha256'] == b.audit_sha256 and receipt['source_sha256'] == admission.source_pins,
              'Scorer receipt identity/source mismatch')
    core.need(receipt['stage'] == stage and receipt['origins'] == previous['origins'] and receipt['seeds'] == previous['seeds']
              and receipt['primary'] == b.primary and receipt['reference'] == b.reference
              and receipt['primary_is_reference'] == core.reference_identity(b), 'Scorer changed scope or primary/reference')
    core.need(receipt['complete'] is True and bool(receipt['checks']) and all(isinstance(v, bool) for v in receipt['checks'].values())
              and receipt['execution_authorized'] is False and receipt['sealed_test_authorized'] is False,
              'Scorer integrity checks incomplete or unauthorized unlock')
    g = receipt['scientific_gate']
    if not all(receipt['checks'].values()):
        core.need(receipt['admitted'] is False and g['pass'] is False and receipt['admission_scope'] == 'none',
                  'Incomplete scoring checks cannot admit continuation')
        return False
    if stage == 'pilot_july':
        core.need(g['evaluated'] is False and receipt['admitted'] is True and receipt['admission_scope'] == 'complete_first_seed_origins',
                  'July is integrity-only; no single-origin performance selection')
        return True
    core.need(stage == 'first_seed' and g['evaluated'] is True, 'Only complete first seed can admit additional seeds')
    a, r = (receipt['equal_origin_metrics'][n] for n in (b.primary, b.reference))
    meters, am, rm = g['meter_relative_harm'], a['equal_origin_per_meter_rmsle'], r['equal_origin_per_meter_rmsle']
    core.need(set(meters) == set(am) == set(rm) == {'0', '1', '2', '3'}, 'Incomplete equal-origin meter gate')
    by_origin = receipt['origin_metrics']; core.need(set(by_origin) == set(core.ORIGINS), 'Incomplete origin metrics')
    values = [q[k] for q in (a,r) for k in ('equal_origin_rmsle','equal_origin_macro')] + list(am.values()) + list(rm.values())
    values += [by_origin[o][s]['rmsle'] for o in core.ORIGINS for s in (b.primary,b.reference)]
    core.need(all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in values),
              'Nonfinite/negative absolute gate metrics')
    gain = 1-a['equal_origin_rmsle']/r['equal_origin_rmsle'] if r['equal_origin_rmsle'] > 0 else None
    harms = {m: am[m]/rm[m]-1 if rm[m] > 0 else None for m in rm}
    improved = sum(by_origin[o][b.primary]['rmsle'] < by_origin[o][b.reference]['rmsle'] for o in core.ORIGINS)
    core.need(g['relative_gain'] == gain and meters == harms and g['origins_improved'] == improved
              and g['equal_origin_macro_harm'] == a['equal_origin_macro']-r['equal_origin_macro'],
              'Reported ratios/origin counts contradict the independent absolute metrics')
    # Inclusive practical thresholds use cross-products, not rounded ratios.
    passed = (not core.reference_identity(b) and gain is not None and all(v is not None for v in harms.values())
              and a['equal_origin_rmsle'] <= .99*r['equal_origin_rmsle'] and improved >= 2
              and a['equal_origin_macro'] <= r['equal_origin_macro'] and all(am[m] <= 1.02*rm[m] for m in rm))
    core.need(g['pass'] is passed and receipt['admitted'] is passed
              and receipt['admission_scope'] == ('additional_seeds' if passed else 'none'), 'Scorer gate contradicts frozen thresholds')
    return passed


@contextmanager
def lane_lock(path):
    path = Path(path); token = uuid.uuid4().hex
    storage.write_json(path, {'pid': os.getpid(), 'token': token, 'threads': 2, 'GPU': False})
    try: yield
    finally:
        if path.exists() and storage.read_json(path).get('token') == token: path.unlink()


def execute_stage(run_root, stage, admission, *, research=RESEARCH, gate_path=None, gate_sha256=None,
                  loader=prep.load_origin, fitter=est.fit_meter, verifier=prep.verify_pins,
                  clock=time.perf_counter, lock_path=None):
    core.need(stage in STAGES, 'Undeclared/final-test stage')
    run_root = Path(run_root).resolve(); run = storage.read_json(run_root/'run.json'); _identity(run, admission)
    if (run_root/stage).exists(): raise FileExistsError('Immutable stage already exists; no automatic restart')
    run_hash = prep.file_sha(run_root/'run.json'); b = admission.binding
    previous = None; gate_record = None
    if stage != 'pilot_july':
        prior_stage = 'pilot_july' if stage == 'first_seed' else 'first_seed'
        previous = read_completion(run_root, prior_stage, admission)
        if gate_path is None or gate_sha256 is None: raise PermissionError('Independent completed-stage scorer receipt required')
        gate_raw = small_json_bytes(gate_path)
        core.need(core.digest(gate_raw) == gate_sha256, 'Scorer receipt is not externally pinned')
        gate_record = {'path': str(Path(gate_path).resolve()), 'sha256': gate_sha256}
        passed = check_gate(json.loads(gate_raw), prep.file_sha(completion_path(run_root, prior_stage)), previous, admission)
        if not passed:
            stop = {'status': 'STOPPED_FROZEN_PRIMARY_GATE', 'run_id': run['run_id'], 'primary': b.primary,
                'primary_is_reference': core.reference_identity(b), 'new_fits': 0, 'scorer_receipt': gate_record,
                'reason': 'Preserve fixed primary and all outcomes; no superiority-driven seed expansion', 'sealed_test_authorized': False}
            storage.write_json(run_root/'continuation_stop.json', stop); return stop
    else:
        core.need(gate_path is None and gate_sha256 is None, 'Pilot does not take a scientific gate')
    core.need(not (run_root/'continuation_stop.json').exists(), 'A failed gate cannot be silently restarted')
    verifier(admission.source_pins, [Path(p) for p in admission.source_pins])
    stage_dir = run_root/stage; stage_dir.mkdir(exist_ok=False)
    start = clock(); old_total = 0. if previous is None else previous['active_wall_seconds']
    times = {} if previous is None else dict(previous['origin_active_wall_seconds'])
    preds = [] if previous is None else list(previous['predictions'])
    prepared_records = [] if previous is None else list(previous['prepared_origins'])
    rounds_records = [] if previous is None else list(previous['frozen_rounds'])
    fits = [] if previous is None else list(previous['fit_inventory'])
    origins_to_run = ('2016-07-01',) if stage == 'pilot_july' else (('2016-06-01', '2016-08-01') if stage == 'first_seed' else core.ORIGINS)
    seeds_to_run = (core.SEEDS[0],) if stage != 'three_seed' else core.SEEDS[1:]
    current_origin = None; origin_start = None
    def remaining():
        total = admission.budgets['total_seconds'] - old_total - (clock()-start)
        origin = admission.budgets['origin_seconds'] - times.get(current_origin, 0.) - (clock()-origin_start)
        budget = min(admission.budgets['meter_seconds'], total, origin)
        if budget <= 0: raise est.ResourceLimit('Root origin/total active-wall budget exceeded')
        return budget
    def task(prepared, family, meter, phase, seed, choice, base):
        dest = base/family/('meter'+str(meter))/(phase+'_'+str(seed)); dest.mkdir(parents=True, exist_ok=False)
        out = fitter(b, prepared, family, meter, phase=phase, seed=seed, destination=dest,
            source_pins=admission.source_pins, budget_seconds=remaining(), round_choice=choice)
        expected = ('MOCK_ONLY_' if admission.mock_only else '') + ('COMPLETED_SELECTOR' if phase == 'round_selector' else 'COMPLETED_FIXED_ROUND_REFIT')
        receipt = storage.read_json(dest/'receipt.json')
        core.need(receipt == out['receipt'] and receipt['status'] == expected and receipt['real_model_fit_executed'] is (not admission.mock_only),
                  'Estimator completion/mode mismatch')
        core.need((receipt['family'], receipt['meter'], receipt['seed'], receipt['origin']) == (family, meter, seed, prepared.origin)
                  and receipt['outer_targets_available'] is False and receipt['cpu_threads'] == 2 and receipt['GPU_used'] is False
                  and receipt['source_pins_unchanged'] is True and receipt['model_serialization_roundtrip_passed'] is True,
                  'Estimator receipt integrity failed')
        artifacts = [storage.record(p, run_root) for p in sorted(dest.iterdir()) if p.is_file()]
        fits.append({'origin': prepared.origin, 'family': family, 'meter': meter, 'phase': phase, 'seed': seed, 'artifacts': artifacts})
        remaining()
        if phase == 'full_refit':
            core.need(receipt['rounds'] == choice.rounds, 'Refit changed frozen count')
            expected_meta = prepared.splits['score_raw'].loc[lambda f: f.meter.eq(meter)].reset_index(drop=True)
            artifact = storage.save_prediction(out['predictions_without_targets'], expected_meta, dest/'predictions.parquet')
            artifact['path'] = Path(artifact['path']).relative_to(run_root).as_posix()
            preds.append({**artifact, 'origin': prepared.origin, 'family': family, 'meter': meter, 'seed': seed,
                'rounds': choice.rounds, 'fit_receipt_path': (dest/'receipt.json').relative_to(run_root).as_posix(),
                'fit_receipt_sha256': prep.file_sha(dest/'receipt.json')})
        return out['choice']
    try:
        with lane_lock(lock_path or (Path(research)/'stage3/forward_validation_runner/forward_cpu2.lock')):
            for current_origin in origins_to_run:
                origin_start = clock(); remaining(); origin_dir = stage_dir/current_origin; origin_dir.mkdir()
                if stage == 'three_seed':
                    p = next(p for p in prepared_records if p['origin'] == current_origin)
                    prepared = storage.load_prepared(storage.relative_file(run_root, p['manifest_path']), p['manifest_sha256'], b,
                        admission.source_pins, mock_only=admission.mock_only)
                    rr = next(r for r in rounds_records if r['origin'] == current_origin)
                    choices = [core.RoundChoice(**r) for r in storage.read_json(storage.relative_file(run_root, rr['path']))['choices']]
                else:
                    prepared = loader(Path(research), b, current_origin, admission.source_pins)
                    saved = storage.save_prepared(prepared, origin_dir/'prepared', b, admission.source_pins, mock_only=admission.mock_only)
                    del prepared; gc.collect()
                    saved['manifest_path'] = Path(saved['manifest_path']).relative_to(run_root).as_posix(); prepared_records.append(saved)
                    prepared = storage.load_prepared(storage.relative_file(run_root, saved['manifest_path']), saved['manifest_sha256'], b,
                        admission.source_pins, mock_only=admission.mock_only)
                    prior = [core.RoundChoice(**r) for rr in rounds_records for r in storage.read_json(
                        storage.relative_file(run_root, rr['path']))['choices']]
                    choices = []
                    for family in b.unique_families:
                        for meter in range(4):
                            n = int(prepared.splits['inner_fit'].meter.eq(meter).sum())
                            es_rows = int(prepared.splits['inner_es'].meter.eq(meter).sum())
                            if es_rows:
                                choice = task(prepared, family, meter, 'round_selector', core.SEEDS[0], None, origin_dir/'fits')
                            else: choice = core.freeze_rounds(family, meter, current_origin, train_rows=n, es_rows=0, prior=prior)
                            core.need(isinstance(choice, core.RoundChoice) and (choice.family, choice.meter, choice.origin) == (family, meter, current_origin),
                                      'Selector/fallback returned wrong identity')
                            choices.append(choice)
                    rp = origin_dir/'frozen_rounds.json'
                    storage.write_json(rp, {'origin': current_origin, 'binding_sha256': b.release_sha256,
                        'choices': [asdict(c) for c in choices], 'complete': True})
                    rounds_records.append({'origin': current_origin, 'path': rp.relative_to(run_root).as_posix(), 'sha256': prep.file_sha(rp)})
                core.need(len(choices) == len(b.unique_families)*4 and {(c.family, c.meter) for c in choices}
                          == {(f, m) for f in b.unique_families for m in range(4)}, 'Incomplete frozen round roster')
                # Every origin's counts are durable before its first full refit.
                for seed in seeds_to_run:
                    for choice in choices: task(prepared, choice.family, choice.meter, 'full_refit', seed, choice, origin_dir/'fits')
                times[current_origin] = times.get(current_origin, 0.) + clock()-origin_start
                del prepared; gc.collect()  # Never retain all three origins.
            verifier(admission.source_pins, [Path(p) for p in admission.source_pins])
            core.need(prep.file_sha(run_root/'run.json') == run_hash, 'Initial run identity changed')
            if gate_record: core.need(prep.file_sha(gate_record['path']) == gate_record['sha256'], 'Scorer gate changed during execution')
            manifest = {**run, 'schema_version': 1, 'status': ('MOCK_ONLY_' if admission.mock_only else '') + 'COMPLETE_FORWARD_PREDICTIONS',
                'stage': stage, 'origins': list(STAGES[stage][0]), 'seeds': list(STAGES[stage][1]),
                'complete': True, 'resource_checks_passed': True, 'scorer_receipt_used': gate_record,
                'prepared_origins': sorted(prepared_records, key=lambda p: p['origin']),
                'frozen_rounds': sorted(rounds_records, key=lambda p: p['origin']), 'fit_inventory': fits, 'predictions': preds,
                'active_wall_seconds': old_total+clock()-start, 'origin_active_wall_seconds': times,
                'outer_targets_read': False, 'scientific_gate_evaluated_by_runner': False,
                'next_action': 'Independent scientific scorer; no automatic final-test admission'}
            _roster(manifest, b); _verify_inventory(run_root, manifest)
            manifest['active_wall_seconds'] = old_total+clock()-start
            core.need(manifest['active_wall_seconds'] <= admission.budgets['total_seconds'] and
                      all(v <= admission.budgets['origin_seconds'] for v in times.values()), 'Root active-wall budget exceeded before completion')
            storage.write_json(completion_path(run_root, stage), manifest)
            return manifest
    except Exception as exc:
        storage.write_json(stage_dir/'failure.json', {'status': 'INCOMPLETE_NO_AUTOMATIC_RESTART', 'stage': stage,
            'origin': current_origin, 'error': repr(exc), 'completed_prediction_parts': len(preds), 'sealed_test_authorized': False})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', required=True); p.add_argument('--release-sha256', required=True)
    p.add_argument('--stage', required=True, choices=['init', *STAGES]); p.add_argument('--tag'); p.add_argument('--run-root')
    p.add_argument('--gate'); p.add_argument('--gate-sha256'); args = p.parse_args()
    admission = load_admission(RESEARCH, args.release, args.release_sha256)
    core.need(not admission.mock_only, 'Mock admissions are usable only by the isolated synthetic test harness')
    if args.stage == 'init':
        core.need(bool(args.tag) and args.run_root is None and args.gate is None, 'New immutable tag required')
        print(create_run(HERE/'runs', args.tag, admission))
    else:
        core.need(bool(args.run_root) and args.tag is None, 'Existing admitted run directory required')
        result = execute_stage(args.run_root, args.stage, admission, gate_path=args.gate, gate_sha256=args.gate_sha256)
        print(json.dumps({'status': result['status'], 'stage': args.stage, 'run_id': result['run_id']}))


if __name__ == '__main__': main()
