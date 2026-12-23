"""T2-4: score runs of run_deep.py (and, optionally, the stored original runs) on the DEVELOPMENT targets with the
conventions of the original scorers.

    python score_deep.py [--root runs] [--include-original] [--family F ...] [--dataset main external] [--out DIR]

Reused original pieces (imported, not copied)
  ASHRAE : stage4_time_series/score_sequence_family.summarize and CACHE_RANGES; truth only from
           R/data_cache/{train_month01_06,dev_month07_08,select_month09_10}.parquet (the three caches named in
           CACHE_RANGES; the sealed Nov-Dec cache is never referenced); fixed LGB127 predictions from
           R/stage3/local_calendar_temperature/release_v1.json fill exactly the sequence-ineligible rows.
  CU-BEMS: external_candidates/cu_bems/{monthly_target_store.metadata_grid, score_external.load_score_targets,
           external_metrics.score_observations}; truth only from target_store_2019_v1; the existing LGB127
           'reference' predictions fill the sequence-ineligible rows.
Conventions kept: RMSLE over all observed rows of an origin (all meter types pooled), equal-weight mean over the
origins of a data set.  A per-meter RMSLE (the 'meter{m}' stratum of the original strata.csv) is also written.

Outputs (new folder, never overwritten): scores_tidy.csv, scores_equal_origin.csv, scores_seed_summary.csv,
score_receipt.json.  No model selection happens here; this script must only be run after the predictions exist.
"""
import os
for _k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'          # scoring never needs a GPU
import argparse
import datetime
import functools
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True      # importing the original scorers must not create __pycache__ files next to them

import t24_common as C
from t24_common import log, need

CU_BEMS = C.RESEARCH / 'external_candidates' / 'cu_bems'
sys.path.insert(0, str(CU_BEMS))
sys.path.insert(0, str(C.STAGE4))
import numpy as np
import pandas as pd
import pyarrow as pa
import panel
from panel import META
from score_sequence_family import CACHE_RANGES, summarize            # original ASHRAE scorer pieces
from monthly_target_store import metadata_grid                        # original CU-BEMS scorer pieces
from external_metrics import score_observations
from score_external import load_score_targets

MAIN_BINDING = C.RESEARCH / 'stage3' / 'local_calendar_temperature' / 'release_v1.json'
MAIN_BINDING_SHA = '3a2893455653cfbc35e9d5387990fdf26bfe5467a84be2bbcd95d3f700fe8f7d'   # pinned in score_sequence_family.py
EXT_BINDING = CU_BEMS / 'local_calendar_temperature_v1' / 'release_v1.json'
EXT_BINDING_SHA = 'd11bc179eccacbd50e74fb4baa3d1a39703b9aa4c7ff232ad23de97ab4ef3d3c'    # pinned in external_v1/score_external_sequence.py
EXT_TARGET_STORE = 'target_store_2019_v1'
SEALED_BOUNDARY = pd.Timestamp('2016-11-01')


def pinned(mapping, path):
    table = {k.lower(): v for k, v in mapping.items()}
    key = str(Path(path).resolve()).lower()
    need(key in table, f'No pinned hash for {path}')
    return table[key]


@functools.lru_cache(maxsize=None)
def main_context(origin):
    """Truth, fixed fallback and row identity of one ASHRAE development origin (same steps as score_sequence_family.score)."""
    need(origin in C.DATASETS['main']['origins'], 'Final/sealed test not supported')
    need(panel.sha(MAIN_BINDING) == MAIN_BINDING_SHA, 'Changed reference inventory')
    ref = panel.read(MAIN_BINDING); root = C.panel_dir('main', origin)
    manifest = panel.read(root / 'manifest.json')
    mapping = pd.read_parquet(root / 'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
    baseline = []
    for meter in C.DATASETS['main']['meters']:
        item = next(x for x in ref['references'] if x['origin'] == origin and x['meter'] == meter)
        need(panel.sha(item['path']) == item['sha256'], 'Changed fixed baseline predictions')
        baseline.append(pd.read_parquet(item['path']))
    base = pd.concat(baseline, ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(base[META], mapping[META])
    need(len(mapping) == manifest['outer_rows'] and mapping.original_row_id.is_unique, 'Wrong all-row population')
    start = pd.Timestamp(origin); end = start + pd.Timedelta(hours=panel.HORIZON); truth = []
    for cache, (lo, hi) in CACHE_RANGES.items():
        if start >= pd.Timestamp(hi) or end <= pd.Timestamp(lo):
            continue
        path = C.RESEARCH / 'data_cache' / cache
        need(panel.sha(path) == pinned(ref['input_sha256'], path), 'Changed target cache')
        truth.append(pd.read_parquet(path, columns=META + ['meter_reading'],
                                     filters=[('timestamp', '>=', start), ('timestamp', '<', end)]))
    raw = pd.concat(truth, ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(raw[META], mapping[META])
    need(raw.timestamp.max() < SEALED_BOUNDARY, 'Sealed target boundary crossed')
    native = raw.meter_reading.to_numpy(); need(np.isfinite(native).all() and (native >= 0).all(), 'Invalid native targets')
    b = base.prediction_log.to_numpy(dtype='float64'); need(np.isfinite(b).all() and (b >= 0).all(), 'Invalid fallback')
    log('TRUTH_LOADED', 'ASHRAE', origin, 'rows', len(raw))
    return dict(meta=raw[META], y=np.log1p(native.astype('float32')).astype('float64'), base=b,
                ids=mapping.original_row_id.to_numpy(), meter=mapping.meter.to_numpy(), observed=np.ones(len(raw), dtype=bool),
                fallback_rows=int(manifest['fallback_outer_rows']))


@functools.lru_cache(maxsize=None)
def external_context(origin):
    """Truth, fixed fallback and row identity of one CU-BEMS development origin (same steps as score_external_sequence)."""
    need(origin in C.DATASETS['external']['origins'], 'Undeclared CU-BEMS origin')
    need(panel.sha(EXT_BINDING) == EXT_BINDING_SHA, 'Changed references')
    r = panel.read(EXT_BINDING)
    for name in ['external_metrics.py', 'score_external.py', 'monthly_target_store.py', 'paired_block_bootstrap.py']:
        need(panel.sha(CU_BEMS / name) == pinned(r['source_sha256'], CU_BEMS / name), 'Changed independent scorer')
    contract = panel.read(r['contract'])
    grid = metadata_grid(contract, start=origin, end_exclusive=pd.Timestamp(origin) + pd.Timedelta(hours=panel.HORIZON))
    item = next(x for x in r['references'] if x['origin'] == origin and x['method'] == 'reference')
    need(panel.sha(item['path']) == item['sha256'], 'Changed baseline')
    reference = pd.read_csv(item['path'], float_precision='round_trip')
    np.testing.assert_array_equal(reference.row_id, grid.row_id)
    stores = [s for s in r['stores'] if Path(s).name == EXT_TARGET_STORE]
    need(len(stores) == 1, 'Expected exactly the 2019 target store')
    target, _ = load_score_targets(stores, contract, origin=origin)
    mapping = pd.read_parquet(C.panel_dir('external', origin) / 'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(mapping.original_row_id, grid.row_id)
    t = target.set_index('row_id').loc[grid.row_id].reset_index()
    observed = t.complete_hour.eq(True).to_numpy()
    with np.errstate(invalid='ignore'):
        y = np.log1p(t.power_kw.to_numpy(dtype='float64'))
    need(np.isfinite(y[observed]).all(), 'Invalid observed targets')
    log('TRUTH_LOADED', 'CU-BEMS', origin, 'rows', len(grid), 'observed', int(observed.sum()))
    return dict(meta=mapping[META], y=y, base=reference.prediction_log.to_numpy(dtype='float64'),
                ids=mapping.original_row_id.to_numpy(), meter=mapping.meter.to_numpy(), observed=observed,
                fallback_rows=None, grid=grid, target=target)


def context(dataset, origin):
    return main_context(origin) if dataset == 'main' else external_context(origin)


def read_run(path, family, meter, *, verify_artifacts=False):
    receipt = panel.read(Path(path) / 'result.json')
    need(receipt['family'] == family and receipt['meter'] == meter, f'Wrong receipt identity in {path}')
    need(receipt['status'] in (C.COMPLETE_STATUS, C.SMOKE_STATUS), f'Incomplete run {path}')
    need(receipt['outer_target_values_read'] is False and receipt['final_test_read'] is False, 'Receipt reports a target read')
    file = Path(path) / C.PREDICTIONS
    need(panel.sha(file) == receipt['prediction_sha256'], f'Changed predictions: {file}')
    if verify_artifacts:
        panel.verify(receipt['artifact_pins'])
    return receipt, pd.read_parquet(file).sort_values('original_row_id').reset_index(drop=True)


def score_group(dataset, origin, family, runs, *, verify_artifacts=False):
    """runs: {meter: run folder}.  Returns ({meter or 'all': metrics}, {meter: receipt})."""
    ctx = context(dataset, origin); meters = C.DATASETS[dataset]['meters']
    n = len(ctx['y']); p = np.full(n, np.nan); eligible = np.zeros(n, dtype=bool); receipts = {}
    for meter, path in sorted(runs.items()):
        receipt, frame = read_run(path, family, meter, verify_artifacts=verify_artifacts)
        need(receipt['origin'][:10] == origin, f'Wrong origin in {path}')
        pos = np.flatnonzero(ctx['meter'] == meter)
        need(np.array_equal(frame.original_row_id.to_numpy(), ctx['ids'][pos]), f'Row identity differs: {path}')
        e = frame.sequence_eligible.to_numpy(); v = frame.prediction_log.to_numpy(dtype='float64')
        need(np.isfinite(v[e]).all() and np.isnan(v[~e]).all(), 'Undeclared missing predictions')
        p[pos] = np.where(e, v, ctx['base'][pos]); eligible[pos] = e; receipts[meter] = receipt
    if dataset == 'external':
        p = np.maximum(p, 0)                              # score_observations clips log predictions at zero
    out = {}
    for meter in sorted(runs):
        mask = (ctx['meter'] == meter)
        need(np.isfinite(p[mask]).all() and (p[mask] >= 0).all(), 'Invalid predictions')
        s, _ = summarize(ctx['meta'], ctx['y'], p, mask & ctx['observed'])
        out[meter] = dict(rmsle=s['rmsle'], rows=s['rows'], eligible_rows=int((eligible & mask & ctx['observed']).sum()),
                          fallback_rows=int((~eligible & mask & ctx['observed']).sum()))
    if sorted(runs) == meters:
        if dataset == 'main':
            need(int((~eligible).sum()) == ctx['fallback_rows'], 'Fallback coverage differs')
            s, _ = summarize(ctx['meta'], ctx['y'], p)
            rmsle, rows = s['rmsle'], s['rows']
        else:
            report, _ = score_observations(ctx['grid'], ctx['target'], pd.DataFrame({'row_id': ctx['grid'].row_id, 'prediction_log': p}))
            rmsle, rows = report['rmsle_kw'], report['n']
            s, _ = summarize(ctx['meta'], ctx['y'], p, ctx['observed'])
            need(abs(s['rmsle'] - rmsle) < 1e-12 and s['rows'] == rows, 'summarize and score_observations disagree')
        out['all'] = dict(rmsle=rmsle, rows=rows, eligible_rows=int((eligible & ctx['observed']).sum()),
                          fallback_rows=int((~eligible & ctx['observed']).sum()))
    return out, receipts


def collect(root, include_original, families, datasets, seeds, configs, selection=None):
    """{(source, dataset, family, config, seed, origin): {meter: folder}} for complete jobs; plus incomplete folders."""
    groups, incomplete, index = {}, [], {}
    for run in C.discover_runs(root):
        if not (run['path'] / 'result.json').exists():
            incomplete.append(str(run['path'])); continue
        key = ('t2_4_run', run['dataset'], run['family'], run['config'], run['seed'], run['origin'])
        groups.setdefault(key, {})[run['meter']] = run['path']
        index[(run['dataset'], run['family'], run['origin'], run['meter'], run['config'], run['seed'])] = run['path']
    if include_original:
        for dataset, d in C.DATASETS.items():
            for family in C.FAMILIES:
                for origin in d['origins']:
                    for meter in d['meters']:
                        path = C.original_run_dir(dataset, family, origin, meter)
                        if (path / 'result.json').exists():
                            groups.setdefault(('original_stored', dataset, family, 'default', C.ORIGINAL_SEED, origin), {})[meter] = path
                            index.setdefault((dataset, family, origin, meter, 'default', C.ORIGINAL_SEED), path)
    if selection is not None:
        # 'tuned' = for every job the configuration chosen by select_config.py on the pre-origin validation block.
        chosen = pd.read_csv(selection)
        all_seeds = sorted({k[5] for k in index})
        for row in chosen.itertuples():
            for seed in all_seeds:
                path = index.get((row.dataset, row.family, row.origin, int(row.meter), row.selected_config, seed))
                if path is not None:
                    groups.setdefault(('tuned_selection', row.dataset, row.family, 'tuned', seed, row.origin), {})[int(row.meter)] = path
    keep = {}
    for key, value in groups.items():
        _, dataset, family, config, seed, _ = key
        if (families and family not in families) or (datasets and dataset not in datasets) \
                or (seeds and seed not in seeds) or (configs and config not in configs):
            continue
        keep[key] = value
    return keep, incomplete


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root', type=Path, default=C.HERE / 'runs', help='run tree written by run_deep.py (runs/ or smoke/)')
    a.add_argument('--include-original', action='store_true', help='also score the stored original runs as seed 20261009 / default')
    a.add_argument('--family', nargs='*', default=[]); a.add_argument('--dataset', nargs='*', default=[], choices=list(C.DATASETS))
    a.add_argument('--seed', nargs='*', type=int, default=[]); a.add_argument('--config', nargs='*', default=[])
    a.add_argument('--selection', type=Path, default=None,
                   help="tuning_selection.csv of select_config.py: adds config 'tuned' (per-job selected configuration)")
    a.add_argument('--out', type=Path, default=None); a.add_argument('--verify-artifacts', action='store_true',
                                                                     help='also re-hash every file pinned in each result.json (slow)')
    x = a.parse_args(argv)
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    root = x.root.resolve(); smoke = 'smoke' in [part.lower() for part in root.parts[len(C.HERE.parts):]]
    families = [C.resolve_family(f) for f in x.family]
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out = (x.out if x.out is not None else (C.HERE / 'smoke' / 'scores' if smoke else C.HERE / 'scores') / stamp).resolve()
    need(C.HERE in out.parents, f'Outputs must stay inside {C.HERE}')
    need(not out.exists(), f'Existing score folder {out}; no overwrite')
    groups, incomplete = collect(root, x.include_original, families, x.dataset, x.seed,
                                 [('default' if c in C.DEFAULT_CONFIGS else c) for c in x.config], x.selection)
    need(groups, f'No complete runs found under {root}')
    log('SCORING', len(groups), 'family-origin-seed groups;', len(incomplete), 'incomplete run folders ignored')
    facts_path = C.HERE / 'family_facts.json'
    facts = C.read_json(facts_path)['families'] if facts_path.exists() else {}
    tidy = []
    for key in sorted(groups, key=lambda k: (k[1], list(C.FAMILIES).index(k[2]), k[3], k[4], k[5], k[0])):
        source, dataset, family, config, seed, origin = key
        metrics, receipts = score_group(dataset, origin, family, groups[key], verify_artifacts=x.verify_artifacts)
        for meter, m in metrics.items():
            r = receipts.get(meter)
            tidy.append(dict(dataset=dataset, family=family, config=config, seed=seed, origin=origin, meter=meter,
                             rmsle=m['rmsle'], rows=m['rows'], eligible_rows=m['eligible_rows'], fallback_rows=m['fallback_rows'],
                             selected_steps=None if r is None else r['details']['selected_steps'], source=source,
                             smoke=bool(smoke or any(v.get('smoke') for v in receipts.values())),
                             run_dir='' if r is None else str(groups[key][meter])))
        log('SCORED', source, dataset, family, config, seed, origin,
            {k: round(v['rmsle'], 6) for k, v in metrics.items()})
    tidy = pd.DataFrame(tidy)
    rows = []
    for (source, dataset, family, config, seed), g in tidy[tidy.meter.astype(str) == 'all'].groupby(
            ['source', 'dataset', 'family', 'config', 'seed'], sort=False):
        expected = C.DATASETS[dataset]['origins']; complete = sorted(g.origin) == expected
        rows.append(dict(dataset=dataset, family=family, config=config, seed=seed, source=source, origins_scored=len(g),
                         origins_expected=len(expected), complete=complete,
                         equal_origin_rmsle=float(g.rmsle.mean()) if complete else np.nan, smoke=bool(g.smoke.any())))
    columns = ['dataset', 'family', 'config', 'seed', 'source', 'origins_scored', 'origins_expected', 'complete', 'equal_origin_rmsle', 'smoke']
    equal = pd.DataFrame(rows, columns=columns)
    rows = []
    usable = equal[equal.complete.astype(bool)].copy()       # astype: an empty object column would select columns, not rows
    # One entry per seed: the stored original is preferred over a T2-4 reproduction of the same seed/config.
    usable['rank'] = (usable.source != 'original_stored').astype(int)
    usable = usable.sort_values('rank').drop_duplicates(['dataset', 'family', 'config', 'seed']).sort_values('seed')
    for (dataset, family, config), g in usable.groupby(['dataset', 'family', 'config'], sort=False):
        v = g.equal_origin_rmsle.to_numpy()
        rows.append(dict(dataset=dataset, family=family, config=config, n_seeds=len(v), seeds=' '.join(str(s) for s in g.seed),
                         mean_rmsle=float(v.mean()), sd_rmsle=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                         min_rmsle=float(v.min()), max_rmsle=float(v.max()),
                         manuscript_seed20261009=facts.get(family, {}).get('reported_equal_origin_rmsle', {}).get(dataset) if config == 'default' else None,
                         smoke=bool(g.smoke.any())))
    summary = pd.DataFrame(rows, columns=['dataset', 'family', 'config', 'n_seeds', 'seeds', 'mean_rmsle', 'sd_rmsle', 'min_rmsle',
                                          'max_rmsle', 'manuscript_seed20261009', 'smoke'])
    out.mkdir(parents=True)
    tidy.to_csv(out / 'scores_tidy.csv', index=False)
    equal.to_csv(out / 'scores_equal_origin.csv', index=False)
    summary.to_csv(out / 'scores_seed_summary.csv', index=False)
    receipt = {'status': 'SMOKE_PLUMBING_ONLY_NOT_A_RESULT' if smoke or bool(tidy.smoke.any()) else 'COMPLETE_T2_4_DEVELOPMENT_SCORING',
               'root': str(root), 'include_original': x.include_original, 'groups_scored': len(groups),
               'selection_file': None if x.selection is None else {'path': str(x.selection.resolve()), 'sha256': C.sha256(x.selection)},
               'incomplete_run_folders_ignored': incomplete, 'created_at': datetime.datetime.now().astimezone().isoformat(),
               'conventions': 'Per origin: RMSLE over all observed rows, all meter types pooled, fixed LGB127 fallback on sequence-ineligible '
                              'rows; equal-weight mean over origins; sd over seeds uses ddof=1; per-meter rows are the meter strata.',
               'scorer_sha256': C.sha256(Path(__file__)), 'original_scorer_sha256': {
                   'score_sequence_family.py': C.sha256(C.STAGE4 / 'score_sequence_family.py'),
                   'external_metrics.py': C.sha256(CU_BEMS / 'external_metrics.py'), 'score_external.py': C.sha256(CU_BEMS / 'score_external.py')},
               'truth_sources': {'main': [str(C.RESEARCH / 'data_cache' / c) for c in CACHE_RANGES], 'external': str(CU_BEMS / EXT_TARGET_STORE)},
               'development_data_only': True, 'final_test_read': False, 'model_selection_performed': False}
    (out / 'score_receipt.json').write_text(json.dumps(receipt, indent=1, ensure_ascii=False), encoding='utf-8')
    if smoke or bool(tidy.smoke.any()):
        (out / 'SMOKE_NOT_A_RESULT.txt').write_text('Scores of CPU plumbing runs. Not results.\n', encoding='utf-8')
    with pd.option_context('display.width', 200, 'display.max_columns', 20, 'display.max_rows', 500):
        if len(summary):
            print(summary.to_string(index=False), flush=True)
        elif len(equal):
            print(equal.to_string(index=False), flush=True)
        else:
            print(tidy.drop(columns=['run_dir']).to_string(index=False), flush=True)
    log('WROTE', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
