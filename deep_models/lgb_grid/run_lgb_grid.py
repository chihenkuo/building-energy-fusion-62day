"""T2-4 stage (b), LightGBM part: run configurations L0..L7 of lgb_grid.json through the ORIGINAL LightGBM
development runners (design: ../TUNING_PROPOSAL.md, Sections 4-6).

    python run_lgb_grid.py selector --dataset D --origin YYYY-MM-DD --meter M --config L0 [L1 ...]
    python run_lgb_grid.py refit    --dataset D --origin YYYY-MM-DD --meter M --config L0 [...] --seed 20261009 [...]
    python run_lgb_grid.py refit    --dataset D --origin YYYY-MM-DD --meter M --pair L0:20261010 L3:20261010 ...

  stage       selector = the original round-selector fit (seed 20261009, early stopping on the 28-day block before the
              origin, cap 9,999, patience 60) with the parameters of one grid configuration;
              refit    = the original full refit on all pre-origin rows with the rounds frozen by THAT configuration's
              selector, one seed, followed by the original prediction writer.
  --dataset   main (ASHRAE; origins 2016-06-01 / 07-01 / 08-01; --meter 0..3)
              external (CU-BEMS; origins 2019-01-01 / 04-01 / 07-01 / 10-01; --meter 0 = AC, 1 = Light, 2 = Plug)
  --config    one or more of L0..L7 (L0 = the frozen LGB127 parameters)
  --seed      refit only: one or more of 20261009 20261010 20261011; all --config x --seed combinations are run
  --pair      refit only: explicit CONFIG:SEED jobs (added to the --config x --seed combinations)
  --root      output tree, default runs/ in this folder (smoke tests: --root smoke)
  --dry-run   list the state of every requested job and exit; loads no data
  --budget-seconds  wall-clock guard per fit; default = the budget frozen in the original binding (5,400 s)

One process handles ONE (data set, origin, meter) and loads its data once; every (configuration, seed) is a separate
job with its own new folder  <root>/<dataset>/<origin>/meter<M>/<config>/<stage>_seed<S>/  holding the files the
original adapter writes (fit_spec.json, model.txt, receipt.json, selector: training_curve.json [+ frozen_rounds.json],
refit: predictions) plus lgb_grid_result.json, which is written last and is the completion marker.
Finished jobs are skipped; a folder without the marker is never re-run or overwritten (exit code 3).

What is executed is the ORIGINAL code, imported, never copied:
  ASHRAE   stage3/forward_validation_runner: run_forward.load_admission (root binding + all source/input pins),
           storage_adapter.load_prepared (the stored prepared matrices of runs/run_v1), estimator_adapter.fit_meter
           (phase 'round_selector' / 'full_refit'), storage_adapter.save_prediction.
           Grid parameters enter through a derived forward_core.Binding: dataclasses.replace(binding,
           unique_families=(ANCHOR, 'lgb_grid_<ID>'), recipes={ANCHOR: frozen recipe, 'lgb_grid_<ID>': frozen recipe
           with the five grid keys replaced}).  One derived binding per configuration, because
           preparation_adapter.require_binding admits at most three families.
  CU-BEMS  external_candidates/cu_bems: run_external.verify_binding (execution binding + pins),
           monthly_target_store.read_prior_targets / metadata_grid, external_estimator.prepare_origin and fit_group,
           run_external.save_prediction.  Grid parameters enter by replacing the module attribute
           external_estimator.source_parameters with a function that calls the original one (capacity = num_leaves,
           127 and 255 are both in its admitted roster) and then replaces the remaining grid keys.
This file never opens a target of the forecast window: the original adapters receive pre-origin targets only
(storage_adapter refuses stored outer targets; read_prior_targets opens strictly historical partitions).

Exit codes: 0 all requested jobs finished, 1 a job failed, 2 bad arguments, 3 a job folder needs inspection,
4 refit requested without a finished selector of the same configuration.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'              # the frozen two threads (same lines as run_forward.py / fit_meter / fit_group)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'   # CPU only
import sys

sys.dont_write_bytecode = True          # importing the original modules must not create __pycache__ files next to them

import argparse
import copy
import dataclasses
import datetime
import gc
import importlib.metadata
import json
import platform
import time
import traceback
from pathlib import Path

import lgb_common as L
from lgb_common import log, need

PACKAGES = ['lightgbm', 'numpy', 'pandas', 'pyarrow', 'scikit-learn', 'scipy']
MAIN_INVENTORY_SHA = '3a2893455653cfbc35e9d5387990fdf26bfe5467a84be2bbcd95d3f700fe8f7d'   # same pin as ../score_deep.py MAIN_BINDING_SHA


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=L.PHASES)
    p.add_argument('--dataset', required=True, choices=list(L.DATASETS))
    p.add_argument('--origin', required=True)
    p.add_argument('--meter', required=True, type=int)
    p.add_argument('--config', nargs='*', default=[])
    p.add_argument('--seed', nargs='*', type=int, default=[])
    p.add_argument('--pair', nargs='*', default=[])
    p.add_argument('--root', type=Path, default=L.HERE / 'runs')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--budget-seconds', type=float, default=None)
    return p.parse_args(argv)


def resolve_jobs(x):
    """[(config, seed)] in the order given, without duplicates."""
    if x.stage == 'selector':
        need(not x.seed and not x.pair, 'The selector always uses the first seed; do not pass --seed / --pair')
        need(x.config, 'selector needs --config')
        jobs = [(c, L.SELECTOR_SEED) for c in x.config]
    else:
        need(bool(x.config) == bool(x.seed), 'refit: give --config together with --seed (or use --pair)')
        jobs = [(c, s) for s in x.seed for c in x.config]
        for token in x.pair:
            config, _, seed = token.partition(':')
            need(seed.isdigit(), f'--pair expects CONFIG:SEED, got {token!r}')
            jobs.append((config, int(seed)))
        need(jobs, 'refit needs --config with --seed, or --pair')
    out = []
    for config, seed in jobs:
        L.check_job(x.dataset, x.origin, x.meter, config, seed)
        if (config, seed) not in out:
            out.append((config, seed))
    return out


def peak_memory_gb():
    """Peak working set of this process (Windows), for planning two parallel processes; None if unavailable."""
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                                                     'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                                                     'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        c = Counters()
        c.cb = ctypes.sizeof(Counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return None
        return round(c.PeakWorkingSetSize / 2 ** 30, 2)
    except Exception:
        return None


def selector_summary(curve, rounds):
    """The validation metric exactly as the original adapter wrote it to training_curve.json."""
    need(list(curve) == ['valid_0'] and list(curve['valid_0']) == ['rmsle_clipped'], 'Unexpected selector curve layout')
    history = curve['valid_0']['rmsle_clipped']
    need(len(history) >= 1 and all(isinstance(v, float) and v == v and v >= 0 for v in history), 'Invalid selector curve')
    best = min(range(len(history)), key=history.__getitem__) + 1          # earliest minimum, as np.argmin
    need(best == rounds, 'Stored rounds are not the earliest minimum of the stored curve')
    need(len(history) == L.CAP or len(history) == rounds + L.PATIENCE, 'Curve is neither capped nor stopped after 60 rounds')
    return dict(selected_rounds=rounds, evaluated_rounds=len(history), reached_cap=len(history) == L.CAP,
                validation_rmsle_clipped_at_selected_round=history[rounds - 1])


def short(path_text):
    return path_text.replace(str(L.RESEARCH), 'R').replace(chr(92), '/')


class MainBackend:
    """ASHRAE: stage3/forward_validation_runner, stored prepared matrices of runs/run_v1."""

    def __init__(self, origin, meter, stage, grid):
        if str(L.FORWARD) not in sys.path:
            sys.path.insert(0, str(L.FORWARD))
        import forward_core as core
        import preparation_adapter as prep
        import estimator_adapter as est
        import storage_adapter as storage
        import run_forward as rf
        self.core, self.prep, self.est, self.storage = core, prep, est, storage
        self.origin, self.meter, self.grid = origin, meter, grid
        need(core.ANCHOR == L.MAIN_ANCHOR and tuple(core.SEEDS) == L.SEEDS and (core.CAP, core.PATIENCE) == (L.CAP, L.PATIENCE)
             and list(core.ORIGINS) == L.DATASETS['main']['origins'], 'forward_core constants differ from the registry of this folder')
        run = storage.read_json(L.MAIN_RUN / 'run.json')
        need(run['binding_sha256'] == L.MAIN_RELEASE_SHA and Path(run['release_path']).resolve() == L.MAIN_RELEASE.resolve()
             and run['mock_only'] is False, 'runs/run_v1 does not belong to the pinned root binding')
        # Original admission: root binding, capacity audit, frozen parameters, and the hash of every pinned source/input file.
        self.admission = rf.load_admission(L.RESEARCH, L.MAIN_RELEASE, L.MAIN_RELEASE_SHA)
        rf._identity(run, self.admission)
        need(not self.admission.mock_only, 'Mock admission')
        self.pins = self.admission.source_pins
        self.base = self.admission.binding
        self.frozen = self.base.recipes[core.ANCHOR]
        need(self.frozen['backend'] == 'lgb'
             and self.frozen['parameters'] == L.grid_parameters(self.frozen['parameters'], grid[L.FROZEN_CONFIG]),
             'L0 is not the frozen LGB127 recipe of the root binding')
        self.budget = float(self.admission.budgets['meter_seconds'])
        # The completion manifest of the stored first-seed stage names the prepared origin and pins its manifest.  It is
        # itself pinned by stage3/local_calendar_temperature/release_v1.json (the inventory that score_deep.py pins).
        inventory = L.RESEARCH / 'stage3' / 'local_calendar_temperature' / 'release_v1.json'
        need(L.sha256(inventory) == MAIN_INVENTORY_SHA, 'Changed reference inventory')
        completion_path = L.MAIN_RUN / 'first_seed' / 'completion_manifest.json'
        table = {k.lower(): v for k, v in L.read_json(inventory)['input_sha256'].items()}
        need(table.get(str(completion_path.resolve()).lower()) == L.sha256(completion_path),
             'Changed completion manifest of the stored run')
        completion = storage.read_json(completion_path)
        need(completion['complete'] is True and completion['status'] == 'COMPLETE_FORWARD_PREDICTIONS'
             and completion['binding_sha256'] == L.MAIN_RELEASE_SHA and completion['seeds'] == [L.SELECTOR_SEED],
             'Unexpected stored stage')
        records = [p for p in completion['prepared_origins'] if p['origin'] == origin]
        need(len(records) == 1, f'No single prepared origin {origin} in the stored run')
        manifest = storage.relative_file(L.MAIN_RUN, records[0]['manifest_path'])
        self.prepared_record = {'path': 'R/' + manifest.relative_to(L.RESEARCH).as_posix(), 'sha256': records[0]['manifest_sha256']}
        self.prepared = storage.load_prepared(manifest, records[0]['manifest_sha256'], self.base, self.pins)
        need(self.prepared.origin == origin, 'Prepared origin differs')
        # load_prepared has validated all four roles.  One phase uses only two of them; the others are released so that
        # two processes fit into memory (fit_meter reads roles['inner_fit'|'inner_es'] or roles['full_refit'|'score_raw']).
        keep = ('inner_fit', 'inner_es') if stage == 'selector' else ('full_refit', 'score_raw')
        for name in list(self.prepared.roles):
            if name not in keep:
                del self.prepared.roles[name]
        gc.collect()
        self.train_rows = int(self.prepared.splits['inner_fit' if stage == 'selector' else 'full_refit'].meter.eq(meter).sum())
        self.es_rows = int(self.prepared.splits['inner_es'].meter.eq(meter).sum())
        self.code = {short(k): v for k, v in self.pins.items()
                     if ('forward_validation_runner' in k and k.endswith('.py')) or k.endswith('protocol.json')}

    def frozen_parameters(self, seed, rounds):
        p = copy.deepcopy(self.frozen['parameters'])
        p['random_state'] = seed                      # as forward_core.estimator_spec l. 184-185
        p['n_estimators'] = rounds
        return p

    def binding_for(self, config):
        """Derived binding that admits exactly the frozen reference and ONE grid configuration."""
        core = self.core
        family = L.family_name(config)
        recipe = copy.deepcopy(self.frozen)
        recipe['parameters'] = L.grid_parameters(self.frozen['parameters'], self.grid[config])
        if config == L.FROZEN_CONFIG:
            need(recipe == self.frozen, 'L0 recipe differs from the frozen recipe')
        binding = dataclasses.replace(self.base, unique_families=(core.ANCHOR, family),
                                      recipes={core.ANCHOR: copy.deepcopy(self.frozen), family: recipe})
        self.prep.require_binding(binding)
        need(binding.release_sha256 == self.base.release_sha256 and binding.audit_sha256 == self.base.audit_sha256,
             'Binding identity lost')
        return family, binding

    def _receipt(self, dest, out, family, seed, status):
        receipt = self.storage.read_json(dest / 'receipt.json')
        # same integrity conditions as run_forward.execute_stage.task (l. 254-261)
        need(receipt == out['receipt'] and receipt['status'] == status and receipt['real_model_fit_executed'] is True,
             'Estimator completion/mode mismatch')
        need((receipt['family'], receipt['meter'], receipt['seed'], receipt['origin']) == (family, self.meter, seed, self.origin)
             and receipt['outer_targets_available'] is False and receipt['cpu_threads'] == 2 and receipt['GPU_used'] is False
             and receipt['source_pins_unchanged'] is True and receipt['model_serialization_roundtrip_passed'] is True,
             'Estimator receipt integrity failed')
        return receipt

    def selector(self, config, dest, budget):
        core = self.core
        family, binding = self.binding_for(config)
        need(self.es_rows > 0, 'No early-stopping rows for this meter: the original procedure would freeze a fallback '
                               'round count from earlier origins; the grid wrapper does not implement that case')
        dest.mkdir(parents=True, exist_ok=False)            # fit_meter requires a new empty folder
        out = self.est.fit_meter(binding, self.prepared, family, self.meter, phase='round_selector', seed=core.SEEDS[0],
                                 destination=dest, source_pins=self.pins, budget_seconds=budget)
        self._receipt(dest, out, family, core.SEEDS[0], 'COMPLETED_SELECTOR')
        choice = out['choice']
        frozen = self.storage.read_json(dest / 'frozen_rounds.json')
        need(isinstance(choice, core.RoundChoice) and (choice.family, choice.meter, choice.origin) == (family, self.meter, self.origin)
             and frozen == json.loads(json.dumps(dataclasses.asdict(choice))), 'Selector returned a wrong identity')
        need(choice.source == 'earliest_minimum_ES60_cap9999', 'Rounds were not selected by early stopping')
        return dict(rounds=choice.rounds, family_or_capacity=family)

    def refit(self, config, seed, dest, selector_dir, budget):
        core = self.core
        family, binding = self.binding_for(config)
        choice = core.RoundChoice(**self.storage.read_json(selector_dir / 'frozen_rounds.json'))     # as run_forward.py l. 283
        need((choice.family, choice.meter, choice.origin) == (family, self.meter, self.origin)
             and choice.source == 'earliest_minimum_ES60_cap9999', 'Frozen rounds belong to another job')
        dest.mkdir(parents=True, exist_ok=False)
        out = self.est.fit_meter(binding, self.prepared, family, self.meter, phase='full_refit', seed=seed,
                                 destination=dest, source_pins=self.pins, budget_seconds=budget, round_choice=choice)
        receipt = self._receipt(dest, out, family, seed, 'COMPLETED_FIXED_ROUND_REFIT')
        need(receipt['rounds'] == choice.rounds, 'Refit changed the frozen round count')
        # original prediction writer and schema (run_forward.py l. 267-268)
        expected_meta = self.prepared.splits['score_raw'].loc[lambda f: f.meter.eq(self.meter)].reset_index(drop=True)
        artifact = self.storage.save_prediction(out['predictions_without_targets'], expected_meta, dest / L.PREDICTIONS['main'])
        return dict(rounds=choice.rounds, family_or_capacity=family, prediction_rows=artifact['rows'],
                    prediction_sha256=artifact['sha256'])

    def spec_parameters(self, dest):
        spec = self.storage.read_json(dest / 'fit_spec.json')
        need(spec['root_binding_sha256'] == L.MAIN_RELEASE_SHA and spec['backend_execution_mode'] == 'real_backend',
             'Unexpected fit_spec')
        return spec['parameters'], spec['train_rows'], spec['inner_es_rows']


class ExternalBackend:
    """CU-BEMS: external_candidates/cu_bems, same call sequence as run_external.run (l. 145-184) for one load type."""

    def __init__(self, origin, meter, stage, grid):
        if str(L.CU_BEMS) not in sys.path:
            sys.path.insert(0, str(L.CU_BEMS))
        import pandas as pd
        import run_external as rx
        import external_estimator as ee
        import monthly_target_store as mts
        self.rx, self.ee = rx, ee
        self.origin, self.meter, self.grid, self.group = origin, meter, grid, L.EXT_GROUPS[meter]
        need(tuple(rx.SEEDS) == L.SEEDS and rx.ORIGINS == L.DATASETS['external']['origins']
             and (ee.CAP, ee.PATIENCE, ee.SELECTOR_SEED) == (L.CAP, L.PATIENCE, L.SELECTOR_SEED),
             'CU-BEMS constants differ from the registry of this folder')
        # Original admission: execution binding, source pins, bound inputs, target-store manifests, audited plan.
        self.binding, plan = rx.verify_binding(L.EXT_BINDING, L.EXT_BINDING_SHA)
        reference = plan['configurations'][plan['aliases'][plan['reference']]]
        need(reference == {'backend': 'lgb', 'capacity': 127, 'include_context': True}
             and plan['aliases'][plan['reference']] == L.EXT_REFERENCE and self.group in plan['load_types'],
             'Stored reference is not LGB127 with context features')
        self.budget = float(self.binding['budget']['fit_seconds'])
        contract = json.loads(Path(self.binding['feature_contract']['path']).read_text(encoding='utf-8'))
        weather = pd.read_csv(self.binding['weather_features']['path'], parse_dates=['timestamp'])
        stores = [s['path'] for s in self.binding['target_stores']]
        meta, targets, access = mts.read_prior_targets(stores, contract, origin=origin)
        need(access['future_target_partitions_opened'] == 0, 'A future target partition was opened')
        outer = mts.metadata_grid(contract, start=origin, end_exclusive=pd.Timestamp(origin) + pd.Timedelta(days=62))
        roles = ee.prepare_origin(meta, targets, outer, weather, contract, origin=origin,
                                  include_context=reference['include_context'])
        self.role = roles[self.group]
        del roles, meta, targets, outer, weather
        gc.collect()
        self.original_source_parameters = ee.source_parameters
        need(self.original_source_parameters.__module__ == 'external_estimator', 'source_parameters is already replaced')
        frozen = self.frozen_parameters(L.SELECTOR_SEED, L.CAP)
        need(frozen == L.grid_parameters(frozen, grid[L.FROZEN_CONFIG]), 'L0 is not the frozen LGB127 recipe of the CU-BEMS runner')
        self.train_rows = len(self.role['inner_x'] if stage == 'selector' else self.role['full_x'])
        self.es_rows = len(self.role['early_x'])
        keep = ('run_external.py', 'external_estimator.py', 'feature_adapter.py', 'monthly_target_store.py',
                'weather_features.py', 'protocol.json')
        self.code = {short(k): v for k, v in self.binding['source_code_sha256'].items() if Path(k).name in keep}

    def frozen_parameters(self, seed, rounds):
        return self.original_source_parameters('lgb', 127, seed=seed, rounds=rounds)

    def _fit(self, config, **kwargs):
        """Call the original fit_group while external_estimator.source_parameters returns the grid parameters."""
        ee, values, original = self.ee, self.grid[config], self.original_source_parameters

        def grid_source_parameters(backend, capacity, *, seed, rounds):
            need(backend == 'lgb' and capacity == values['num_leaves'], 'Grid wrapper called with another backend/capacity')
            # the original function keeps its own checks (protocol hash, capacity roster, seed list, round range)
            parameters = L.grid_parameters(original(backend, capacity, seed=seed, rounds=rounds), values)
            if config == L.FROZEN_CONFIG:
                need(parameters == original('lgb', 127, seed=seed, rounds=rounds), 'L0 differs from the frozen CU-BEMS recipe')
            return parameters

        ee.source_parameters = grid_source_parameters
        try:
            return ee.fit_group(self.role, backend='lgb', capacity=values['num_leaves'],
                                execution_binding_sha256=L.EXT_BINDING_SHA, **kwargs)
        finally:
            ee.source_parameters = original

    def selector(self, config, dest, budget):
        # fit_group creates `dest` itself (parents=True, exist_ok=False)
        rounds, prediction, receipt = self._fit(config, phase='selector', seed=self.ee.SELECTOR_SEED, destination=dest,
                                                budget_seconds=budget)
        need(prediction is None and receipt['status'] == 'COMPLETED_SELECTOR' and receipt['rounds'] == rounds
             and receipt['outer_labels_available'] is False and receipt['model_serialization_replay_passed'] is True
             and receipt == L.read_json(dest / 'receipt.json'), 'Selector receipt integrity failed')
        return dict(rounds=rounds, family_or_capacity=self.grid[config]['num_leaves'])

    def refit(self, config, seed, dest, selector_dir, budget):
        selected = L.read_json(selector_dir / 'receipt.json')
        need(selected['status'] == 'COMPLETED_SELECTOR' and selected['capacity'] == self.grid[config]['num_leaves']
             and selected['seed'] == L.SELECTOR_SEED, 'Selector receipt belongs to another job')
        rounds = selected['rounds']
        n, prediction, receipt = self._fit(config, phase='refit', seed=seed, rounds=rounds, destination=dest,
                                           budget_seconds=budget)
        need(n == rounds and receipt['status'] == 'COMPLETED_REFIT' and receipt['rounds'] == rounds and receipt['seed'] == seed
             and receipt['outer_labels_available'] is False and receipt['model_serialization_replay_passed'] is True,
             'Refit receipt integrity failed')
        # original prediction writer and schema (run_external.py l. 105-119), for the rows of this load type
        record = self.rx.save_prediction(dest / L.PREDICTIONS['external'], prediction, self.role['prediction_row_ids'])
        return dict(rounds=rounds, family_or_capacity=self.grid[config]['num_leaves'], prediction_rows=record['rows'],
                    prediction_sha256=record['sha256'])

    def spec_parameters(self, dest):
        spec = L.read_json(dest / 'fit_spec.json')
        need(spec['execution_binding_sha256'] == L.EXT_BINDING_SHA and spec['outer_labels_available'] is False,
             'Unexpected fit_spec')
        return spec['parameters'], spec['train_rows'], spec['evaluation_rows']


def run_job(backend, x, root, config, seed, grid, grid_sha, budget, load_seconds, smoke):
    dataset, origin, meter, stage = x.dataset, x.origin, x.meter, x.stage
    dest = L.job_dir(root, dataset, origin, meter, config, stage, seed)
    selector_dir = L.job_dir(root, dataset, origin, meter, config, 'selector', L.SELECTOR_SEED)
    selector_result = None
    if stage == 'refit':
        selector_result = L.read_json(selector_dir / L.RESULT)
        need(selector_result['status'] == L.SELECTOR_STATUS and selector_result['config'] == config
             and selector_result['grid_sha256'] == grid_sha and selector_result['grid_values'] == grid[config]
             and (selector_result['dataset'], selector_result['origin'], selector_result['meter']) == (dataset, origin, meter),
             'Selector result does not belong to this job or to the current lgb_grid.json')
    started = datetime.datetime.now().astimezone().isoformat()
    t0, c0 = time.perf_counter(), time.process_time()
    try:
        if stage == 'selector':
            info = backend.selector(config, dest, budget)
        else:
            info = backend.refit(config, seed, dest, selector_dir, budget)
    except BaseException:
        try:
            dest.rmdir()                # removes the folder only if the original adapter wrote nothing into it
        except OSError:
            pass
        raise
    fit_seconds, fit_cpu_seconds = time.perf_counter() - t0, time.process_time() - c0
    rounds = info['rounds']
    # ---- what did the original adapter really pass to LightGBM? ----
    parameters, train_rows, evaluation_rows = backend.spec_parameters(dest)
    n_estimators = L.CAP if stage == 'selector' else rounds
    frozen = backend.frozen_parameters(seed, n_estimators)
    expected = L.grid_parameters(frozen, grid[config])
    need(parameters == expected, f'The adapter did not use the grid parameters: {parameters} != {expected}')
    changed = L.changed_keys(frozen, parameters)
    need(changed == sorted(k for k in L.GRID_KEYS if grid[config][k] != grid[L.FROZEN_CONFIG][k]),
         f'Unexpected parameter changes {changed}')
    recorded = L.check_model_text(dest / 'model.txt', parameters)
    result = dict(
        status=L.SELECTOR_STATUS if stage == 'selector' else L.REFIT_STATUS,
        dataset=dataset, dataset_label=L.DATASETS[dataset]['label'], origin=origin, meter=meter,
        group=L.group_name(dataset, meter), config=config, phase=stage, seed=seed,
        is_frozen_configuration=config == L.FROZEN_CONFIG, grid_values=grid[config], grid_sha256=grid_sha,
        parameters=parameters, parameters_changed_vs_frozen_LGB127=changed, lightgbm_recorded_in_model_txt=recorded,
        family_or_capacity=info['family_or_capacity'], train_rows=train_rows, evaluation_rows=evaluation_rows,
        cap=L.CAP, patience=L.PATIENCE if stage == 'selector' else None)
    if stage == 'selector':
        result.update(selector_summary(L.read_json(dest / 'training_curve.json'), rounds))
        result['validation_block'] = ('28 days before the origin; ASHRAE: the at most 300,000 rows sampled jointly over the '
                                      'four meter types (forward_core.es_sample_ids), this meter type only; CU-BEMS: all '
                                      'complete hours of this load type')
    else:
        need(L.sha256(dest / L.PREDICTIONS[dataset]) == info['prediction_sha256'], 'Prediction file changed after writing')
        result.update(frozen_rounds=rounds, selector_result_sha256=L.sha256(selector_dir / L.RESULT),
                      selector_validation_rmsle_clipped=selector_result['validation_rmsle_clipped_at_selected_round'],
                      prediction_file=L.PREDICTIONS[dataset], prediction_rows=info['prediction_rows'],
                      prediction_sha256=info['prediction_sha256'])
    result.update(
        timings=dict(fit_call_seconds=round(fit_seconds, 3), fit_call_cpu_seconds_all_threads=round(fit_cpu_seconds, 3),
                     data_load_seconds_shared_by_this_process=round(load_seconds[0], 3),
                     data_load_cpu_seconds_shared_by_this_process=round(load_seconds[1], 3),
                     started_at=started, finished_at=datetime.datetime.now().astimezone().isoformat()),
        budget_seconds=budget, peak_working_set_gb_of_process_so_far=peak_memory_gb(),
        files={p.name: L.sha256(p) for p in sorted(dest.iterdir()) if p.is_file()},
        wrapper_sha256={name: L.sha256(L.HERE / name) for name in ('run_lgb_grid.py', 'lgb_common.py')},
        original_code_sha256_verified_by_original_admission=backend.code,
        prepared_origin=getattr(backend, 'prepared_record', None),
        package_versions={name: importlib.metadata.version(name) for name in PACKAGES},
        python=platform.python_version(), cpu_threads=2, GPU_used=False,
        CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
        outer_target_values_read=False, final_test_read=False, scored=False, smoke_root=smoke)
    L.write_json_new(dest / L.RESULT, result)                  # last write = completion marker
    log('DONE', stage, dataset, origin, f'meter{meter}', config, f'seed{seed}', 'rounds', rounds,
        'fit_call_seconds', round(fit_seconds, 1), 'cpu_seconds', round(fit_cpu_seconds, 1))
    return result


def main(argv=None):
    try:
        x = parse(argv)
        L.check_job(x.dataset, x.origin, x.meter)
        jobs = resolve_jobs(x)
        root = L.check_root(x.root)
        grid = L.load_grid()
    except ValueError as exc:
        print('ARGUMENT_ERROR', exc, flush=True)
        return 2
    grid_sha = L.sha256(L.GRID_FILE)
    smoke = L.is_smoke_root(root)
    states = {}
    for config, seed in jobs:
        dest = L.job_dir(root, x.dataset, x.origin, x.meter, config, x.stage, seed)
        state = L.job_state(dest)
        selector_dir = L.job_dir(root, x.dataset, x.origin, x.meter, config, 'selector', L.SELECTOR_SEED)
        if state == 'TODO' and x.stage == 'refit' and L.job_state(selector_dir) != 'FINISHED':
            state = 'BLOCKED_NO_SELECTOR'
        states[(config, seed)] = state
        log(state, x.stage, x.dataset, x.origin, f'meter{x.meter}', config, f'seed{seed}', L.rel(dest))
    todo = [job for job in jobs if states[job] == 'TODO']
    code = 4 if 'BLOCKED_NO_SELECTOR' in states.values() else 3 if 'NEEDS_INSPECTION' in states.values() else 0
    if x.dry_run or not todo:
        return code
    if smoke:
        root.mkdir(parents=True, exist_ok=True)
        marker = root / 'SMOKE_NOT_A_RESULT.txt'
        if not marker.exists():
            marker.write_text('Smoke / replay-check outputs of run_lgb_grid.py. Not part of the grid results.' + chr(10),
                              encoding='utf-8')
    log('LOADING', x.dataset, x.origin, f'meter{x.meter}', 'for', len(todo), x.stage, 'job(s); threads',
        os.environ['OMP_NUM_THREADS'], 'CUDA_VISIBLE_DEVICES', os.environ['CUDA_VISIBLE_DEVICES'])
    t0, c0 = time.perf_counter(), time.process_time()
    try:
        backend = (MainBackend if x.dataset == 'main' else ExternalBackend)(x.origin, x.meter, x.stage, grid)
    except Exception:
        traceback.print_exc()
        log('FAILED_TO_LOAD', x.dataset, x.origin, f'meter{x.meter}')
        return 1
    load_seconds = (time.perf_counter() - t0, time.process_time() - c0)
    budget = float(x.budget_seconds) if x.budget_seconds is not None else backend.budget
    log('LOADED in', round(load_seconds[0], 1), 's (cpu', round(load_seconds[1], 1), 's); fit rows', backend.train_rows,
        'early-stopping rows', backend.es_rows,
        'per-fit budget', budget, 's; peak memory GB', peak_memory_gb())
    for config, seed in todo:
        log('START', x.stage, x.dataset, x.origin, f'meter{x.meter}', config, f'seed{seed}', grid[config])
        try:
            run_job(backend, x, root, config, seed, grid, grid_sha, budget, load_seconds, smoke)
        except Exception:
            traceback.print_exc()
            log('FAILED', x.stage, x.dataset, x.origin, f'meter{x.meter}', config, f'seed{seed}',
                '- batch stopped, no automatic retry')
            return 1
    return code


if __name__ == '__main__':
    sys.exit(main())
