"""Shared registry and helpers of the LightGBM equal-budget grid (T2-4 stage b, LightGBM part).

Design: ../TUNING_PROPOSAL.md, Sections 4-7 (frozen by the author; lgb_grid.json is the machine-readable copy).
Light-weight on purpose: no numpy / pandas / lightgbm and no original runner module is imported here, so that
planning, dry runs and the selection script never load data.

R = research_20261009.  Nothing in this folder writes outside R/enb_revision_r1/T2_4_deep_models/lgb_grid.
"""
import sys

sys.dont_write_bytecode = True      # importing original modules must never create __pycache__ files next to them

import copy
import datetime
import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent            # .../enb_revision_r1/T2_4_deep_models/lgb_grid
T24 = HERE.parent                                 # .../enb_revision_r1/T2_4_deep_models
REVISION = T24.parent                             # .../enb_revision_r1
RESEARCH = REVISION.parent                        # .../research_20261009
FORWARD = RESEARCH / 'stage3' / 'forward_validation_runner'      # original ASHRAE development runner
CU_BEMS = RESEARCH / 'external_candidates' / 'cu_bems'           # original CU-BEMS runner

if str(T24) not in sys.path:
    sys.path.insert(0, str(T24))
import t24_common as T          # noqa: E402  (registry of the deep part: development origins and meter types)

# ---- identities of the ORIGINAL runs that are replayed (pins, not results) ---------------------------------
# ASHRAE: root binding of runs/run_v1 (run.json 'binding_sha256', also 'root_binding_sha256' of every stored fit_spec).
MAIN_RELEASE = FORWARD / 'root_execution_binding_v1.json'
MAIN_RELEASE_SHA = '81d6aa7e045a45592dbf6f536da08dc1fae7b0444e78ed76743b860a3eec932e'
MAIN_RUN = FORWARD / 'runs' / 'run_v1'
MAIN_ANCHOR = 'full_meter_lgb_standard_clock_context_cap9999'    # = forward_core.ANCHOR (asserted at run time)
# CU-BEMS: execution binding of external_runs/run_v1 ('execution_binding_sha256' of every stored receipt).
EXT_BINDING = CU_BEMS / 'external_supervision_v1' / 'execution_binding.json'
EXT_BINDING_SHA = '4ff4b8e17694a46507c67558551e4758de5ee5a93ef2afdd94a814dc937a7407'
EXT_RUN = CU_BEMS / 'external_runs' / 'run_v1'
EXT_REFERENCE = 'lgb_127_context'                 # folder of the stored LGB127 ('reference') fits

SEEDS = (20261009, 20261010, 20261011)            # = forward_core.SEEDS = run_external.SEEDS (asserted at run time)
SELECTOR_SEED = SEEDS[0]
CAP, PATIENCE = 9999, 60                          # = forward_core.CAP / PATIENCE = external_estimator.CAP / PATIENCE (asserted)

# Meter types.  ASHRAE: the four meter types.  CU-BEMS: the three load types; the integer index is the one of the
# deep panels (stage4_time_series/external_v1/prepare_external.py, l. 15: LOADS = {'AC': 0, 'Light': 1, 'Plug': 2});
# score_lgb_grid.py re-checks it row by row against the panel mapping.
EXT_GROUPS = {0: 'AC', 1: 'Light', 2: 'Plug'}
DATASETS = OrderedDict()
for _name, _d in T.DATASETS.items():
    DATASETS[_name] = dict(label=_d['label'], origins=list(_d['origins']), meters=list(_d['meters']))
assert list(DATASETS) == ['main', 'external'] and DATASETS['external']['meters'] == sorted(EXT_GROUPS)

GRID_FILE = HERE / 'lgb_grid.json'
GRID_KEYS = ('num_leaves', 'learning_rate', 'min_child_samples', 'colsample_bytree', 'subsample')
CONFIGS = tuple(f'L{i}' for i in range(8))
FROZEN_CONFIG = 'L0'
PHASES = ('selector', 'refit')
RESULT = 'lgb_grid_result.json'                   # written last by run_lgb_grid.py = completion marker of a job
SELECTOR_STATUS = 'COMPLETE_LGB_GRID_SELECTOR'
REFIT_STATUS = 'COMPLETE_LGB_GRID_REFIT_PREDICTIONS_NOT_SCORED'
PREDICTIONS = {'main': 'predictions.parquet', 'external': 'predictions.csv.gz'}   # schema of the stored LGB127 forecasts
SELECTION_FILE = 'lgb_tuning_selection.csv'


def log(*parts):
    print(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '|', *parts, flush=True)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json_new(path, value):
    """Create a new JSON file; never overwrite."""
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=1, ensure_ascii=False, allow_nan=False)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rel(path):
    """Path relative to this folder with forward slashes (keeps tables free of the absolute path)."""
    return Path(path).resolve().relative_to(HERE).as_posix()


def load_grid():
    """Return {config: {five grid values}} after checking that lgb_grid.json is the frozen half-fraction design."""
    g = read_json(GRID_FILE)
    need(g.get('status') == 'FROZEN_BEFORE_ANY_GRID_RUN', 'lgb_grid.json is not marked frozen')
    levels, configs = g['levels'], g['configs']
    need(tuple(levels) == GRID_KEYS and all(len(v) == 2 for v in levels.values()), 'Unexpected grid factors/levels')
    need(tuple(configs) == CONFIGS, f'Grid must define exactly {CONFIGS} in this order')
    for i, name in enumerate(CONFIGS):
        a, b, c = i & 1, (i >> 1) & 1, (i >> 2) & 1
        d = a ^ b ^ c                                         # half-fraction generator D = ABC
        expected = {'num_leaves': levels['num_leaves'][a], 'learning_rate': levels['learning_rate'][b],
                    'min_child_samples': levels['min_child_samples'][c],
                    'colsample_bytree': levels['colsample_bytree'][d], 'subsample': levels['subsample'][d]}
        need(configs[name] == expected and tuple(configs[name]) == GRID_KEYS,
             f'{name} differs from the half-fraction design: {configs[name]} != {expected}')
    need(len({json.dumps(v, sort_keys=True) for v in configs.values()}) == len(CONFIGS), 'Duplicate grid configurations')
    return {k: dict(v) for k, v in configs.items()}


def grid_parameters(frozen_parameters, values):
    """Deep copy of the frozen LightGBM parameter dict with exactly the five grid keys replaced.

    Only keys that the frozen recipe already contains are replaced, with a value of the same Python type, so the
    wrapper can neither add a parameter nor change any other one.
    """
    need(tuple(values) == GRID_KEYS, 'Grid configuration must list exactly the five grid keys')
    p = copy.deepcopy(frozen_parameters)
    for key in GRID_KEYS:
        need(key in p, f'Frozen recipe has no parameter {key!r}; refusing to add one')
        need(type(values[key]) is type(p[key]), f'Type of {key} differs from the frozen recipe ({values[key]!r} vs {p[key]!r})')
        p[key] = values[key]
    return p


def changed_keys(frozen_parameters, parameters):
    return sorted(k for k in set(frozen_parameters) | set(parameters) if frozen_parameters.get(k) != parameters.get(k))


def check_job(dataset, origin, meter, config=None, seed=None):
    need(dataset in DATASETS, f'Unknown data set {dataset!r}; choose from {list(DATASETS)}')
    d = DATASETS[dataset]
    need(origin in d['origins'], f'{origin} is not a development origin of {dataset}: {d["origins"]}')
    need(meter in d['meters'], f'meter {meter} is not a meter type of {dataset}: {d["meters"]}')
    if config is not None:
        need(config in CONFIGS, f'Unknown configuration {config!r}; choose from {CONFIGS}')
    if seed is not None:
        need(seed in SEEDS, f'Seed {seed} is outside the fixed list {SEEDS}')


def group_name(dataset, meter):
    return f'meter{meter}' if dataset == 'main' else EXT_GROUPS[meter]


def family_name(config):
    """Name under which a grid configuration is bound in the derived forward_core.Binding (ASHRAE)."""
    need(config in CONFIGS, f'Unknown configuration {config!r}')
    return f'lgb_grid_{config}'


def job_dir(root, dataset, origin, meter, config, phase, seed):
    need(phase in PHASES, f'Unknown phase {phase!r}')
    need(phase != 'selector' or seed == SELECTOR_SEED, 'Only the first seed selects boosting rounds')
    return Path(root) / dataset / origin / f'meter{meter}' / config / f'{phase}_seed{int(seed)}'


_LEAF = re.compile(r'(selector|refit)_seed(\d+)')


def discover(root):
    """Yield dict(dataset, origin, meter, config, phase, seed, path, finished) for every job folder below root."""
    root = Path(root)
    for dataset, d in DATASETS.items():
        for origin in d['origins']:
            for meter in d['meters']:
                for config in CONFIGS:
                    base = root / dataset / origin / f'meter{meter}' / config
                    if not base.is_dir():
                        continue
                    for leaf in sorted(p for p in base.iterdir() if p.is_dir()):
                        m = _LEAF.fullmatch(leaf.name)
                        if m is None:
                            continue
                        yield dict(dataset=dataset, origin=origin, meter=meter, config=config, phase=m.group(1),
                                   seed=int(m.group(2)), path=leaf, finished=(leaf / RESULT).exists())


def job_state(path):
    """FINISHED (completion marker exists), NEEDS_INSPECTION (folder exists without it) or TODO."""
    path = Path(path)
    if (path / RESULT).exists():
        return 'FINISHED'
    return 'NEEDS_INSPECTION' if path.exists() else 'TODO'


def is_smoke_root(root):
    parts = [p.lower() for p in Path(root).resolve().parts[len(HERE.parts):]]
    return any(p.startswith(('smoke', 'selftest')) for p in parts)


def check_root(root):
    root = Path(root).resolve()
    need(HERE in root.parents, f'Outputs must stay inside {HERE}')
    return root


def model_text_parameters(path):
    """The 'parameters:' block that LightGBM itself writes at the end of model.txt, as {name: text}."""
    text = Path(path).read_text(encoding='utf-8')
    start = text.rfind(chr(10) + 'parameters:')
    end = text.rfind('end of parameters')
    need(start >= 0 and end > start, f'No parameter block in {path}')
    out = {}
    for line in text[start:end].splitlines():
        m = re.fullmatch(r'\[([A-Za-z0-9_]+): (.*)\]', line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


# LightGBM's own name (as written to model.txt) of every scikit-learn-style parameter of the frozen recipe.
MODEL_TEXT_NAMES = {'num_leaves': 'num_leaves', 'learning_rate': 'learning_rate', 'min_child_samples': 'min_data_in_leaf',
                    'colsample_bytree': 'feature_fraction', 'subsample': 'bagging_fraction', 'subsample_freq': 'bagging_freq',
                    'reg_lambda': 'lambda_l2', 'reg_alpha': 'lambda_l1', 'n_jobs': 'num_threads', 'random_state': 'seed',
                    'n_estimators': 'num_iterations', 'deterministic': 'deterministic', 'force_col_wise': 'force_col_wise',
                    'objective': 'objective'}


def check_model_text(path, parameters):
    """Assert that the saved model was trained with `parameters`; return the values LightGBM recorded."""
    block = model_text_parameters(path)
    recorded = {}
    for key, name in MODEL_TEXT_NAMES.items():
        need(key in parameters and name in block, f'Parameter {key}/{name} missing in recipe or in {path}')
        want, got = parameters[key], block[name]
        if isinstance(want, bool):
            ok = got == ('1' if want else '0')
        elif isinstance(want, (int, float)):
            ok = float(got) == float(want)
        else:
            ok = got == str(want)
        need(ok, f'{path}: LightGBM recorded {name}={got}, the recipe says {key}={want!r}')
        recorded[name] = got
    need(block.get('device_type') == 'cpu', 'Model was not trained on the CPU')
    recorded['device_type'] = block['device_type']
    return recorded
