"""T2-4: re-run one original deep-baseline development job with the seed (and optionally a tuning configuration)
as a parameter.

    python run_deep.py --family F --dataset {main,external} --origin YYYY-MM-DD --meter M --seed S [--config ID]

What is executed is the ORIGINAL code: sequence_job_v2.run (panel verification, training_frame/future_frame,
train_predict = selection on the preceding 1,488-h block -> refit with the selected steps -> prediction,
fallback-row convention, prediction schema, result.json) and, for the later batches, the original
<batch>/worker.run wrapper (model factory + checkpoint-reload check).  Nothing of that logic is copied here.
This file only
  (1) resolves the job, guards the GPU and refuses to overwrite;
  (2) wraps the model CONSTRUCTOR that the original make_model() calls, so that the hard-coded
      random_seed=20261009 (and, for --config / --smoke, a few constructor keywords) can be replaced.  With
      --seed 20261009, the default configuration and no --smoke, NO constructor wrapper is installed: the
      original code path is followed exactly;
  (3) wraps panel.write as seen by sequence_job_v2 so that result.json additionally records seed, config,
      package versions and timings (the original keys are untouched);
  (4) --smoke only: forces CPU, 2 training steps and a handful of fitting series (plumbing test, not a result).

GPU SAFETY.  A real (non-smoke) job needs CUDA exactly like the originals and is refused unless the
environment variable T2_4_ALLOW_GPU=1 is set (run_queue.sh sets it after its wait-for-idle guard).  --smoke
pins the process to CPU before torch is imported and never initialises CUDA.

Exit codes: 0 done, 1 job failed, 2 bad arguments, 3 output exists (refuse to overwrite), 4 GPU not permitted.
"""
import argparse
import datetime
import os
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True      # importing the original modules must not create __pycache__ files next to them

import t24_common as C
from t24_common import log

THREAD_KEYS = ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']
PACKAGES = ['torch', 'neuralforecast', 'chronos-forecasting', 'timesfm', 'numpy', 'pandas', 'pyarrow',
            'pytorch-lightning', 'transformers', 'huggingface-hub']


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--family', required=True)
    p.add_argument('--dataset', required=True, choices=list(C.DATASETS))
    p.add_argument('--origin', required=True)
    p.add_argument('--meter', required=True, type=int)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--config', default='default', help="'default' (= original configuration) or an ID of tuning_grid.json")
    p.add_argument('--smoke', action='store_true', help='CPU plumbing test: writes under smoke/, never a result')
    p.add_argument('--smoke-steps', type=int, default=2)
    p.add_argument('--smoke-series', type=int, default=8, help='fitting series kept in smoke mode (0 = all)')
    p.add_argument('--out-root', type=Path, default=None, help='default: runs/ (or smoke/ with --smoke) in this folder')
    p.add_argument('--dry-run', action='store_true', help='resolve and print the job; import nothing heavy')
    p.add_argument('--construct-only', action='store_true',
                   help='with --smoke: build the selection and refit models on CPU with all overrides, print them, write nothing')
    return p.parse_args(argv)


class Overrides:
    """Keyword overrides applied to the model constructor that the original make_model() calls."""

    def __init__(self, seed, spec, smoke, smoke_steps):
        self.seed, self.spec, self.smoke, self.smoke_steps = seed, spec, smoke, smoke_steps
        self.calls = []

    def needed(self):
        return self.smoke or self.seed != C.ORIGINAL_SEED or bool(self.spec)

    def apply(self, name, kw):
        C.need(kw.get('random_seed') == C.ORIGINAL_SEED,
               f'{name}: the original factory no longer passes random_seed={C.ORIGINAL_SEED}; refusing to guess')
        changed = {}

        def put(key, value):
            if kw.get(key) != value:
                changed[key] = [kw.get(key), value]
            kw[key] = value
        put('random_seed', self.seed)
        selection_phase = kw.get('early_stop_patience_steps', -1) > 0     # original: 3 if selection else -1
        for key, value in self.spec.get('model_kwargs', {}).items():
            C.need(key in kw, f'{name}: config keyword {key!r} is not passed by the original make_model()')
            put(key, value)
        if selection_phase and self.spec.get('patience') is not None:
            put('early_stop_patience_steps', int(self.spec['patience']))
        if self.smoke:
            put('accelerator', 'cpu')
            if self.smoke_steps:
                put('max_steps', min(int(kw['max_steps']), self.smoke_steps))
                put('val_check_steps', min(int(kw['val_check_steps']), int(kw['max_steps'])))
        record = {'constructor': name, 'phase': 'selection' if selection_phase else 'refit', 'changed': changed,
                  'max_steps': int(kw['max_steps'])}
        self.calls.append(record)
        log('MODEL_CONSTRUCTOR', record)
        return kw

    def factory(self, real, name):
        def construct(*args, **kw):
            C.need(not args, f'{name}: the original factory is expected to pass keywords only')
            return real(**self.apply(name, kw))
        construct.__wrapped__ = real
        return construct


def package_versions(release_names=()):
    """Installed versions of PACKAGES and of every package that the original release lists (the AutoTimes release
    also pins safetensors; before 2026-12-21 only PACKAGES were queried, so that pin was read as 'not installed')."""
    import importlib.metadata as metadata
    out = {}
    for name in list(dict.fromkeys(list(PACKAGES) + list(release_names))):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def verify_sources(batch, dataset):
    """The original source files that this job imports must equal the hashes frozen in the original release."""
    release = C.read_json(C.BATCHES[batch]['release'][dataset])
    pins = {k.lower(): v for k, v in release['pins'].items()}
    checked = {}
    for rel in C.BATCHES[batch]['sources']:
        path = (C.STAGE4 / rel).resolve()
        expected = pins.get(str(path).lower())
        C.need(expected is not None, f'{rel} is not pinned by {C.BATCHES[batch]["release"][dataset]}')
        C.need(C.sha256(path) == expected, f'Original source changed since its release: {path}')
        checked[rel] = expected
    return checked, release['package_versions']


def main(argv=None):
    started_at = datetime.datetime.now().astimezone().isoformat()
    a = parse(argv)
    try:
        family = C.check_job(a.dataset, a.family, a.origin, a.meter)
        spec = C.config_spec(family, a.config)
        C.need(a.smoke_steps >= 1 and a.smoke_series >= 0, 'Invalid smoke settings')
        C.need(a.smoke or not a.construct_only, '--construct-only is a CPU check and requires --smoke')
    except ValueError as e:
        log('BAD_ARGUMENTS', e)
        return 2
    info = C.FAMILIES[family]; batch = info['batch']
    cap = int(spec.get('cap', info['cap']))
    if cap != info['cap'] and not (cap == 1000 and batch in C.CAP1000_BATCHES):
        log('BAD_ARGUMENTS', f'step cap {cap} is not available for {family}: only the original cap {info["cap"]} or, for '
            f'batches {C.CAP1000_BATCHES}, the existing 1,000-step derivative convergence_extension_v1/backend.py')
        return 2
    if spec.get('tslib_config') and info['ctor'] != ('batch', 'TSLibForecast'):
        log('BAD_ARGUMENTS', 'tslib_config only applies to the TSLib author networks')
        return 2
    root = a.out_root if a.out_root is not None else C.HERE / ('smoke' if a.smoke else 'runs')
    root = Path(root).resolve()
    if C.HERE not in [root, *root.parents]:
        log('BAD_ARGUMENTS', f'--out-root must stay inside {C.HERE}')
        return 2
    if a.smoke and 'smoke' not in [x.lower() for x in root.relative_to(C.HERE).parts[:1]]:
        log('BAD_ARGUMENTS', 'smoke outputs must be written under the smoke/ folder')
        return 2
    if not a.smoke and root.relative_to(C.HERE).parts[:1] == ('smoke',):
        log('BAD_ARGUMENTS', 'real runs must not be written under smoke/')
        return 2
    out = C.new_run_dir(root, a.dataset, family, a.origin, a.meter, a.seed, a.config)
    panel_root = C.panel_dir(a.dataset, a.origin)
    original = C.original_run_dir(a.dataset, family, a.origin, a.meter)
    plan = {'family': family, 'paper_name': info['paper'], 'batch': batch, 'dataset': a.dataset, 'origin': a.origin,
            'meter': a.meter, 'seed': a.seed, 'config': a.config, 'config_spec': spec, 'selector_step_cap': cap,
            'smoke': a.smoke, 'panel': str(panel_root), 'output': str(out), 'original_run': str(original),
            'exact_original_code_path': (not a.smoke) and a.seed == C.ORIGINAL_SEED and not spec}
    log('JOB', plan)
    if not (panel_root / 'manifest.json').exists():
        log('BAD_ARGUMENTS', f'No prepared panel at {panel_root}')
        return 2
    if out.exists() and not a.construct_only:
        log('REFUSE_OVERWRITE', f'{out} already exists; nothing was run. Move it aside deliberately if a rerun is intended.')
        return 3
    if a.dry_run:
        log('DRY_RUN_ONLY', 'nothing imported, nothing written')
        return 0

    # ---------------------------------------------------------------- GPU guard, before torch is imported
    for key in THREAD_KEYS:
        os.environ[key] = '2'                                   # same value the original workers set
    if a.smoke:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    else:
        if os.environ.get('T2_4_ALLOW_GPU') != '1':
            log('GPU_NOT_PERMITTED', 'a real job trains on the GPU like the originals. Set T2_4_ALLOW_GPU=1 '
                '(run_queue.sh does so after its wait-for-idle guard) or use --smoke / --dry-run.')
            return 4
        if os.environ.get('CUDA_VISIBLE_DEVICES', '0').strip() in ('', '-1'):
            log('GPU_NOT_PERMITTED', 'CUDA_VISIBLE_DEVICES disables the GPU but a real job requires it; not overriding.')
            return 4
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'                # same value the original workers set
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1', PYTHONUTF8='1')

    import numpy as np
    import torch

    def keep_cpu_only():
        """Smoke mode: the imported original workers write CUDA_VISIBLE_DEVICES='0'; put '-1' back at once."""
        if a.smoke:
            os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
            C.need(not torch.cuda.is_available() and not torch.cuda.is_initialized(), 'CUDA became visible in smoke mode')
    # First CUDA query happens while CUDA_VISIBLE_DEVICES=-1: the CUDA runtime of this process is thereby
    # initialised without any device, whatever an imported module writes into os.environ afterwards.
    keep_cpu_only()

    bdir = C.BATCHES[batch]['dir']
    use_backend = cap == 1000
    conv_worker_wanted = use_backend and batch == 'base'
    # Import order of the originals: stage4 first, then the script's own folder; the original modules BEFORE
    # neuralforecast.  The order matters for xLSTM: xlstm_v1/model.py puts the vendored NX-AI package on sys.path,
    # and neuralforecast/models/xlstm.py decides at its own import time whether `xlstm` is importable.
    for path in ([C.CONVERGENCE] if use_backend else []) + ([bdir] if batch != 'base' else []) + [C.STAGE4]:
        sys.path.insert(0, str(path))
    import panel
    import sequence_models_v2 as base
    import sequence_job_v2 as job
    keep_cpu_only()
    batch_models = batch_worker = backend = None
    if batch != 'base':
        import models as batch_models        # <batch>/models.py
        import worker as batch_worker        # <batch>/worker.py
        keep_cpu_only()
        C.need(Path(batch_worker.__file__).resolve().parent == bdir.resolve()
               and Path(batch_models.__file__).resolve().parent == bdir.resolve(), 'Imported the wrong batch modules')
    if use_backend:
        import backend                       # convergence_extension_v1/backend.py (cap 1,000)
        C.need(Path(backend.__file__).resolve().parent == C.CONVERGENCE.resolve(), 'Imported the wrong backend module')
        if conv_worker_wanted:
            import worker as batch_worker    # convergence_extension_v1/worker.py
            C.need(Path(batch_worker.__file__).resolve().parent == C.CONVERGENCE.resolve(), 'Imported the wrong worker module')
        keep_cpu_only()
    # Imported only now (after the original modules) and before any constructor is wrapped, so that
    # core.MODEL_FILENAME_DICT (used by NeuralForecast.load) is bound to the genuine classes.
    import neuralforecast
    import neuralforecast.core as nf_core
    import neuralforecast.models as nf_models
    keep_cpu_only()
    C.need(panel.HORIZON == C.HORIZON and Path(panel.__file__).resolve().parent == C.STAGE4.resolve(), 'Unexpected panel module')
    C.need(Path(job.__file__).resolve().parent == C.STAGE4.resolve(), 'Unexpected sequence_job_v2 module')

    sources, release_versions = verify_sources(batch, a.dataset)
    versions = package_versions(release_versions)
    mismatch = {k: [v, versions.get(k)] for k, v in release_versions.items() if versions.get(k) != v}
    if mismatch and not a.smoke:
        log('FAILED', f'Package versions differ from the original release: {mismatch}')
        return 1

    # ---------------------------------------------------------------- constructor overrides (seed / config / smoke)
    over = Overrides(a.seed, spec, a.smoke, None if a.construct_only else a.smoke_steps)
    if over.needed():
        kind, name = info['ctor']
        holder = nf_models if kind == 'nf' else batch_models
        real = getattr(holder, name)
        C.need(isinstance(real, type), f'{name} is not a class; was it already wrapped?')
        setattr(holder, name, over.factory(real, name))
        log('CONSTRUCTOR_WRAPPER_INSTALLED', f'{holder.__name__}.{name}; random_seed {C.ORIGINAL_SEED} -> {a.seed}; config {a.config}')
        if spec.get('tslib_config'):
            real_namespace = batch_models.SimpleNamespace

            def namespace(**kw):
                for key, value in spec['tslib_config'].items():
                    C.need(key in kw, f'tslib_config key {key!r} is not part of the original TSLib configuration')
                    kw[key] = value
                return real_namespace(**kw)
            batch_models.SimpleNamespace = namespace
            log('TSLIB_CONFIG_OVERRIDE_INSTALLED', spec['tslib_config'])
    else:
        log('NO_OVERRIDE', 'seed 20261009 + default configuration: original constructors are used untouched')

    # ---------------------------------------------------------------- 1,000-step cap through the existing derivative
    if use_backend and batch != 'base':
        backend.original_factory = batch_models.make_model      # backend.make_model -> <batch> factory, steps=1000
        base.train_predict = backend.train_predict              # picked up as `original` inside <batch>/worker.run
        log('CAP1000', f'{batch}/worker.run will train through convergence_extension_v1/backend.train_predict')
    elif use_backend:
        log('CAP1000', 'convergence_extension_v1/worker.run (backend.train_predict + checkpoint-reload check)')

    # ---------------------------------------------------------------- smoke-only plumbing shortcuts
    if a.smoke:
        class TorchProxy:                                       # only what sequence_job_v2.run asks of torch.cuda
            def __init__(self, real_torch):
                self._real = real_torch
                self.cuda = type('NoCuda', (), {'is_available': staticmethod(lambda: True),
                                                'get_device_name': staticmethod(lambda index=0: 'CPU_SMOKE_NO_GPU')})()

            def __getattr__(self, item):
                return getattr(self._real, item)
        job.torch = TorchProxy(torch)
        original_predict = nf_core.NeuralForecast.predict

        def cpu_predict(self, *args, **kw):                     # <batch>/worker.run re-sets accelerator='gpu' after reload
            for model in self.models:
                model.trainer_kwargs.update(accelerator='cpu', devices=1)
            return original_predict(self, *args, **kw)
        nf_core.NeuralForecast.predict = cpu_predict
        if a.smoke_series:
            original_filter = base.fit_eligible_frame

            def few_series(frame, validation_hours, **kw):
                sub, ids = original_filter(frame, validation_hours, **kw)
                ids = ids[:a.smoke_series]
                return sub.loc[sub.unique_id.isin(ids)].copy(), ids
            for module in [base, backend] + [sys.modules.get('training')]:
                if module is not None and getattr(module, 'fit_eligible_frame', None) is original_filter:
                    module.fit_eligible_frame = few_series
        log('SMOKE', f'CPU only, <= {a.smoke_steps} steps, {a.smoke_series or "all"} fitting series; outputs are NOT results')

    if a.construct_only:
        maker = backend.make_model if use_backend else (batch_models.make_model if batch_models is not None else base.make_model)
        for phase, kwargs in [('selection', {}), ('refit', {'steps': 50, 'selection': False})]:
            model = maker(family, **kwargs)
            hp = dict(model.hparams)
            log('CONSTRUCTED', {'phase': phase, 'class': type(model).__name__, 'alias': hp.get('alias'),
                                'parameters': sum(p.numel() for p in model.parameters()), 'max_steps': hp.get('max_steps'),
                                'learning_rate': hp.get('learning_rate'), 'random_seed': hp.get('random_seed'),
                                'early_stop_patience_steps': hp.get('early_stop_patience_steps'),
                                'val_check_steps': hp.get('val_check_steps'), 'accelerator': model.trainer_kwargs.get('accelerator')})
            del model
        C.need(not torch.cuda.is_initialized(), 'CUDA was initialised during a construct-only check')
        log('CONSTRUCT_ONLY_DONE', 'nothing trained, nothing written')
        return 0

    # ---------------------------------------------------------------- result.json: add keys, change nothing else
    runner_pins = {p.name: C.sha256(p) for p in [Path(__file__).resolve(), Path(C.__file__).resolve()]
                   + ([C.HERE / 'tuning_grid.json'] if spec else [])}

    def write_with_receipt(path, payload):
        if Path(path).name == 'result.json':
            details = payload.get('details', {})
            extra = {
                'seed': a.seed, 'original_seed': C.ORIGINAL_SEED, 'config': {'id': a.config, 'spec': spec},
                'dataset': a.dataset, 'selector_step_cap': cap, 'selected_steps': details.get('selected_steps'),
                'timings': {k: (payload.get(k) if k == 'wall_seconds' else details.get(k))
                            for k in ['wall_seconds', 'selection_seconds', 'refit_seconds', 'prediction_seconds']},
                'package_versions': versions, 'package_versions_match_original_release': not mismatch,
                'original_sources_verified_sha256': sources, 'original_run': str(original),
                'constructor_overrides': over.calls, 'exact_original_code_path': plan['exact_original_code_path'],
                'third_party_module_paths': {name: str(getattr(sys.modules[name], '__file__', None))
                                             for name in ['xlstm', 'tslib_vendor', 'author_vendor', 'conv_vendor', 'mae_vendor']
                                             if name in sys.modules},
                'smoke': a.smoke, 'cuda_initialized': bool(torch.cuda.is_initialized()),
                't2_4_runner_sha256': runner_pins, 'started_at': started_at,
                'finished_at': datetime.datetime.now().astimezone().isoformat(), 'final_test_read': False}
            C.need(payload.get('final_test_read') is False and payload.get('outer_target_values_read') is False,
                   'Original receipt reports a target read')
            payload = {**payload, **extra}
            if a.smoke:
                payload.update(status=C.SMOKE_STATUS, GPU_used=False,
                               smoke_settings={'steps': a.smoke_steps, 'fitting_series': a.smoke_series})
        return panel.write(path, payload)
    job.write = write_with_receipt

    # ---------------------------------------------------------------- the original job
    clock = time.perf_counter()
    try:
        if batch_worker is not None:
            batch_worker.run(family, a.meter, panel_root, out)
        else:
            job.run(family, a.meter, panel_root, out)
    except Exception as e:                                      # same convention as the original __main__ blocks
        log('FAILED', repr(e))
        traceback.print_exc()
        sys.stderr.flush()
        if out.exists() and not (out / 'failure.json').exists():
            panel.write(out / 'failure.json', {'error': repr(e), 'traceback': traceback.format_exc(), 'job': plan})
        return 1
    receipt = C.read_json(out / 'result.json')
    C.need((out / C.PREDICTIONS).exists() and receipt['seed'] == a.seed, 'Incomplete outputs')
    if a.smoke:
        C.need(not torch.cuda.is_initialized(), 'CUDA was initialised during a smoke run')
        (out / 'SMOKE_NOT_A_RESULT.txt').write_text(
            'CPU plumbing test (drastically reduced budget). Not a result; never report or score as one.\n', encoding='utf-8')
    log('DONE', {'output': str(out), 'selected_steps': receipt['selected_steps'], 'timings': receipt['timings'],
                 'process_seconds': round(time.perf_counter() - clock, 1), 'status': receipt['status']})
    return 0


if __name__ == '__main__':
    sys.exit(main())
