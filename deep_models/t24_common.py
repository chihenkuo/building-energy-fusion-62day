"""Shared registry and helpers for the T2-4 deep-baseline multi-seed / tuning runner.

Light-weight on purpose: no torch, no neuralforecast and no stage4 module is imported here, so that
planning, dry runs and queue generation never touch CUDA.  Everything that is a fact about the original
experiments (paths, family -> batch mapping, hard-coded seed) lives here and nowhere else.

R = research_20261009.  Nothing in this folder writes outside R/enb_revision_r1/T2_4_deep_models.
"""
from collections import OrderedDict
from pathlib import Path
import datetime
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent            # .../enb_revision_r1/T2_4_deep_models
REVISION = HERE.parent                            # .../enb_revision_r1
RESEARCH = REVISION.parent                        # .../research_20261009
STAGE4 = RESEARCH / 'stage4_time_series'
CONVERGENCE = STAGE4 / 'convergence_extension_v1'  # frozen derivative of train_predict with a 1,000-step cap

ORIGINAL_SEED = 20261009          # hard-coded in every original make_model() and in sequence_job_v2.run()
EXTRA_SEEDS = (20261010, 20261011)
HORIZON = 62 * 24                 # copied constant; run_deep.py asserts it equals panel.HORIZON at run time

DATASETS = OrderedDict([
    ('main', dict(label='ASHRAE', origins=['2016-06-01', '2016-07-01', '2016-08-01'], meters=[0, 1, 2, 3],
                  panels=STAGE4 / 'prepared_main')),
    ('external', dict(label='CU-BEMS', origins=['2019-01-01', '2019-04-01', '2019-07-01', '2019-10-01'],
                      meters=[0, 1, 2], panels=STAGE4 / 'external_v1' / 'prepared')),
])

# Original experiment batches.  `worker` is the module whose run(family, meter, panel, out) was executed for
# every original job; for the first six families that is sequence_job_v2.run itself.
BATCHES = OrderedDict([
    ('base', dict(
        dir=STAGE4, worker=None, models=None,
        release={'main': STAGE4 / 'release_v2.json', 'external': STAGE4 / 'external_v1' / 'release_v1.json'},
        runs={'main': STAGE4 / 'runs' / 'run_v2', 'external': STAGE4 / 'external_v1' / 'runs' / 'run_v1'},
        summary={'main': STAGE4 / 'summary_v2.json', 'external': STAGE4 / 'external_v1' / 'summary_v1.json'},
        sources=['panel.py', 'sequence_models_v2.py', 'sequence_job_v2.py'])),
    ('additional_sequence_v1', dict(
        dir=STAGE4 / 'additional_sequence_v1', worker='worker', models='models',
        sources=['panel.py', 'sequence_models_v2.py', 'sequence_job_v2.py', 'additional_sequence_v1/models.py',
                 'additional_sequence_v1/worker.py', 'xlstm_v1/model.py'])),
    ('tslib_expansion_v1', dict(
        dir=STAGE4 / 'tslib_expansion_v1', worker='worker', models='models',
        sources=['panel.py', 'sequence_models_v2.py', 'sequence_job_v2.py', 'tslib_expansion_v1/models.py',
                 'tslib_expansion_v1/worker.py'])),
    ('paper_models_v1', dict(
        dir=STAGE4 / 'paper_models_v1', worker='worker', models='models',
        sources=['panel.py', 'sequence_models_v2.py', 'sequence_job_v2.py', 'paper_models_v1/models.py',
                 'paper_models_v1/worker.py', 'paper_models_v1/training.py', 'paper_models_v1/pretrain.py'])),
    ('autotimes_v1', dict(
        dir=STAGE4 / 'autotimes_v1', worker='worker', models='models',
        sources=['panel.py', 'sequence_models_v2.py', 'sequence_job_v2.py', 'autotimes_v1/models.py',
                 'autotimes_v1/worker.py', 'autotimes_v1/training.py'])),
])
for _name, _b in BATCHES.items():
    if _name != 'base':
        _b['release'] = {d: _b['dir'] / 'release_v1.json' for d in DATASETS}
        _b['runs'] = {d: _b['dir'] / 'runs' / 'run_v1' / d for d in DATASETS}
        _b['summary'] = {d: _b['dir'] / 'predictions_summary_v1.json' for d in DATASETS}

# The sixteen trainable deep models of the manuscript (Section 3.5, "Single-model benchmark"), in the order of
# the manuscript sentence.  `paper` is the label used in the manuscript / Fig. 2; the key is the family name
# used by the original code and in every path.  `ctor` tells run_deep.py where the model class is looked up by
# the original make_model(): ('nf', X) = attribute X of the package neuralforecast.models,
# ('batch', X) = module-global X of the batch's models.py.  `cap` is the original selector step cap.
FAMILIES = OrderedDict([
    ('LSTM',               dict(paper='LSTM',         batch='base',                   ctor=('nf', 'LSTM'),     cap=200)),
    ('DLinear',            dict(paper='DLinear',      batch='base',                   ctor=('nf', 'DLinear'),  cap=200)),
    ('TCN',                dict(paper='TCN',          batch='base',                   ctor=('nf', 'TCN'),      cap=200)),
    ('NHITS',              dict(paper='NHITS',        batch='base',                   ctor=('nf', 'NHITS'),    cap=200)),
    ('PatchTST',           dict(paper='PatchTST',     batch='base',                   ctor=('nf', 'PatchTST'), cap=200)),
    ('TFT',                dict(paper='TFT',          batch='base',                   ctor=('nf', 'TFT'),      cap=200)),
    ('xLSTM_mLSTM',        dict(paper='xLSTM',        batch='additional_sequence_v1', ctor=('nf', 'xLSTM'),    cap=200)),
    ('TimesNet',           dict(paper='TimesNet',     batch='additional_sequence_v1', ctor=('nf', 'TimesNet'), cap=200)),
    ('TimeXer',            dict(paper='TimeXer',      batch='tslib_expansion_v1',     ctor=('batch', 'TSLibForecast'), cap=200)),
    ('iTransformer',       dict(paper='iTransformer', batch='tslib_expansion_v1',     ctor=('batch', 'TSLibForecast'), cap=200)),
    ('TimeMixer',          dict(paper='TimeMixer',    batch='tslib_expansion_v1',     ctor=('batch', 'TSLibForecast'), cap=200)),
    ('TSMixer',            dict(paper='TSMixer',      batch='tslib_expansion_v1',     ctor=('batch', 'TSLibForecast'), cap=200)),
    ('TiDE',               dict(paper='TiDE',         batch='tslib_expansion_v1',     ctor=('nf', 'TiDE'),     cap=200)),
    ('ConvTimeNet',        dict(paper='ConvTimeNet',  batch='paper_models_v1',        ctor=('batch', 'PaperForecast'), cap=200)),
    ('TimeMAE_scratch400', dict(paper='TimeMAE (scratch, 400)', batch='paper_models_v1', ctor=('batch', 'PaperForecast'), cap=400)),
    ('AutoTimes_GPT2',     dict(paper='AutoTimes (GPT-2)', batch='autotimes_v1',      ctor=('batch', 'AutoTimesForecast'), cap=200)),
])
ALIASES = {'xLSTM': 'xLSTM_mLSTM', 'TimeMAE': 'TimeMAE_scratch400', 'AutoTimes': 'AutoTimes_GPT2'}
# Batches whose worker trains through sequence_models_v2.train_predict and can therefore be switched to the
# existing 1,000-step derivative convergence_extension_v1/backend.py without writing new training code.
CAP1000_BATCHES = ('base', 'additional_sequence_v1', 'tslib_expansion_v1')
DEFAULT_CONFIGS = ('default', 'c0')

PREDICTIONS = 'predictions_with_fallback_required.parquet'
COMPLETE_STATUS = 'COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING'
SMOKE_STATUS = 'SMOKE_PLUMBING_ONLY_NOT_A_RESULT'


def log(*parts):
    print(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '|', *parts, flush=True)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def resolve_family(name):
    name = ALIASES.get(name, name)
    need(name in FAMILIES, f'Unknown family {name!r}; choose from {list(FAMILIES)} (aliases {ALIASES})')
    return name


def check_job(dataset, family, origin, meter):
    need(dataset in DATASETS, f'Unknown dataset {dataset!r}')
    d = DATASETS[dataset]
    need(origin in d['origins'], f'{origin} is not a development origin of {dataset}: {d["origins"]}')
    need(meter in d['meters'], f'meter {meter} is not a meter type of {dataset}: {d["meters"]}')
    return resolve_family(family)


def panel_dir(dataset, origin):
    return DATASETS[dataset]['panels'] / origin


def original_run_dir(dataset, family, origin, meter):
    """Folder of the stored original (seed 20261009, default configuration) job."""
    return BATCHES[FAMILIES[family]['batch']]['runs'][dataset] / f'{origin}_{family}_meter{meter}'


def config_is_default(config):
    return config in DEFAULT_CONFIGS


def leaf_name(seed, config):
    need(re.fullmatch(r'[A-Za-z0-9]+', str(config)) is not None, 'Config ID must be alphanumeric')
    return f'seed{int(seed)}' if config_is_default(config) else f'seed{int(seed)}_cfg{config}'


def new_run_dir(root, dataset, family, origin, meter, seed, config='default'):
    return Path(root) / dataset / family / origin / f'meter{meter}' / leaf_name(seed, config)


_LEAF = re.compile(r'seed(\d+)(?:_cfg([A-Za-z0-9]+))?')


def discover_runs(root):
    """Yield dict(dataset, family, origin, meter, seed, config, path) for every run folder below root."""
    root = Path(root)
    for dataset in DATASETS:
        base = root / dataset
        if not base.is_dir():
            continue
        for fam in sorted(p for p in base.iterdir() if p.is_dir()):
            if fam.name not in FAMILIES:
                continue
            for org in sorted(p for p in fam.iterdir() if p.is_dir()):
                for met in sorted(p for p in org.iterdir() if p.is_dir() and p.name.startswith('meter')):
                    for leaf in sorted(p for p in met.iterdir() if p.is_dir()):
                        m = _LEAF.fullmatch(leaf.name)
                        if m is None:
                            continue
                        yield dict(dataset=dataset, family=fam.name, origin=org.name, meter=int(met.name[5:]),
                                   seed=int(m.group(1)), config=m.group(2) or 'default', path=leaf)


def load_grid():
    """Tuning grids (design in TUNING_PROPOSAL.md).  {family: {config_id: spec}}."""
    path = HERE / 'tuning_grid.json'
    return read_json(path)['grids'] if path.exists() else {}


def config_spec(family, config):
    if config_is_default(config):
        return {}
    grid = load_grid()
    need(family in grid and config in grid[family],
         f'Config {config!r} is not defined for {family} in tuning_grid.json (defined: '
         f'{ {k: sorted(v) for k, v in grid.items()} })')
    return grid[family][config]
