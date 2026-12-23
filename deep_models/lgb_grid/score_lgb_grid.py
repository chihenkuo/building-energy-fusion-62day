"""T2-4 stage (b), LightGBM part: score the refit predictions of run_lgb_grid.py on the DEVELOPMENT targets only,
with exactly the conventions of ../score_deep.py.

    python score_lgb_grid.py                                   # real scoring: root runs/, lgb_tuning_selection.csv
    python score_lgb_grid.py --test-mode --root DIR --selection FILE --config L0 [--out DIR]      # plumbing tests

Reused, imported, never copied (through ../score_deep.py):
  score_deep.main_context / external_context   truth, row identity and the stored LGB127 reference of one origin
        ASHRAE truth only from R/data_cache/{train_month01_06, dev_month07_08, select_month09_10}.parquet (the three
        caches of score_sequence_family.CACHE_RANGES; the sealed Nov-Dec cache is never referenced);
        CU-BEMS truth only from target_store_2019_v1 via score_external.load_score_targets
  score_deep.summarize (= stage4_time_series/score_sequence_family.summarize) and
  score_deep.score_observations (= external_candidates/cu_bems/external_metrics.score_observations)
Conventions: per origin the RMSLE over all observed rows with all meter types pooled; equal-weight mean over the
origins of a data set; sd over seeds with ddof = 1.  LightGBM predicts every row, so no fallback rows exist.

It refuses to run if the selection file does not exist, and records that file's SHA-256 in its receipt.  Without
--test-mode it also refuses unless (a) the root is runs/ and the selection is lgb_tuning_selection.csv of this folder,
(b) every job of phase C is finished (all eight configurations at seed 20261009; L0 and the selected configuration
at seeds 20261009, 20261010, 20261011; both data sets), and (c) the selection file agrees with the selector metric
and frozen rounds that every refit recorded, and re-applying the rule (smallest metric, ties to the lower ID) to
those recorded metrics gives the same choice.  Nothing is scored before these checks have passed.

Outputs (new folder scores/<stamp>/, never overwritten):
  scores_tidy.csv                       every scored (source, data set, configuration, seed, origin, meter | all)
  scores_equal_origin.csv               equal-origin RMSLE per data set, configuration and seed
  scores_seed_summary.csv               L0 and 'tuned': mean and sd (ddof = 1) over seeds 20261009, 20261010, 20261011
  scores_tuned_minus_L0.csv             tuned - L0 per seed and its mean / sd (the HPO-only effect)
  scores_all_configs_seed20261009.csv   all eight configurations at the selection seed
  scores_seed_mean_prediction.csv       RMSLE of the mean of the three seeds' predictions (L0, tuned); for CU-BEMS this
                                        is the convention of the stored LGB127 'reference' of the manuscript
  selection_counts.csv                  how often each configuration was selected; selectors that reached the cap
  anchor_check.csv                      new L0 forecasts against the stored LGB127 forecasts, same rows and scorer
  score_receipt.json
'stored_LGB127_reference' rows score the stored LGB127 forecasts themselves (ASHRAE: seed 20261009; CU-BEMS: mean of
three seeds) as an anchor: they must equal the LGB127 values of the manuscript.
"""
import os
for _k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import sys

sys.dont_write_bytecode = True      # importing the original scorers must not create __pycache__ files next to them

import argparse
import datetime
import json
from pathlib import Path

import lgb_common as L
from lgb_common import log, need

import numpy as np
import pandas as pd
import pyarrow as pa
import score_deep as SD             # ../score_deep.py (lgb_common puts the parent folder on sys.path)

TUNED = 'tuned'
REFERENCE_SEED_LABEL = {'main': str(L.SELECTOR_SEED), 'external': 'mean_prediction_of_3_seeds'}


def read_refit(path, dataset, origin, meter, config, seed):
    """Result JSON, row ids and log predictions of one finished refit job (prediction file hash is verified)."""
    result = L.read_json(Path(path) / L.RESULT)
    need(result['status'] == L.REFIT_STATUS and result['phase'] == 'refit'
         and (result['dataset'], result['origin'], result['meter'], result['config'], result['seed']) == (dataset, origin, meter, config, seed),
         f'Wrong refit identity in {path}')
    need(result['outer_target_values_read'] is False and result['final_test_read'] is False, 'Result reports a target read')
    file = Path(path) / L.PREDICTIONS[dataset]
    need(L.sha256(file) == result['prediction_sha256'], f'Changed predictions: {file}')
    if dataset == 'main':
        frame = pd.read_parquet(file)
        need(list(frame.columns) == SD.META + ['prediction_log'], f'Unexpected prediction schema: {file}')
        ids = frame.original_row_id.to_numpy()
    else:
        frame = pd.read_csv(file, float_precision='round_trip')
        need(list(frame.columns) == ['row_id', 'prediction_log'], f'Unexpected prediction schema: {file}')
        ids = frame.row_id.to_numpy()
    values = frame.prediction_log.to_numpy(dtype='float64')
    need(len(values) == result['prediction_rows'] and np.isfinite(values).all() and (values >= 0).all(), f'Invalid predictions: {file}')
    return result, ids, values


def score_origin(dataset, origin, parts):
    """parts: {meter: (row ids, log predictions)}.  Same steps as score_deep.score_group (l. 147-177) without fallback rows."""
    ctx = SD.context(dataset, origin)
    meters = L.DATASETS[dataset]['meters']
    p = np.full(len(ctx['y']), np.nan)
    for meter, (ids, values) in sorted(parts.items()):
        pos = np.flatnonzero(ctx['meter'] == meter)
        need(np.array_equal(ids, ctx['ids'][pos]), f'Row identity differs: {dataset} {origin} meter {meter}')
        p[pos] = values
    if dataset == 'external':
        p = np.maximum(p, 0)                              # score_observations clips log predictions at zero
    out = {}
    for meter in sorted(parts):
        mask = ctx['meter'] == meter
        need(np.isfinite(p[mask]).all() and (p[mask] >= 0).all(), 'Invalid predictions')
        s, _ = SD.summarize(ctx['meta'], ctx['y'], p, mask & ctx['observed'])
        out[meter] = dict(rmsle=s['rmsle'], rows=s['rows'])
    if sorted(parts) == meters:
        if dataset == 'main':
            s, _ = SD.summarize(ctx['meta'], ctx['y'], p)
            rmsle, rows = s['rmsle'], s['rows']
        else:
            report, _ = SD.score_observations(ctx['grid'], ctx['target'],
                                              pd.DataFrame({'row_id': ctx['grid'].row_id, 'prediction_log': p}))
            rmsle, rows = report['rmsle_kw'], report['n']
            s, _ = SD.summarize(ctx['meta'], ctx['y'], p, ctx['observed'])
            need(abs(s['rmsle'] - rmsle) < 1e-12 and s['rows'] == rows, 'summarize and score_observations disagree')
        out['all'] = dict(rmsle=rmsle, rows=rows)
    return out


def reference_parts(dataset, origin):
    """The stored LGB127 forecasts that score_deep.py loads as fixed fallback, split by meter type."""
    ctx = SD.context(dataset, origin)
    return {meter: (ctx['ids'][ctx['meter'] == meter], ctx['base'][ctx['meter'] == meter]) for meter in L.DATASETS[dataset]['meters']}


def equal_origin_table(tidy):
    rows = []
    pooled = tidy[tidy.meter.astype(str) == 'all']
    for (source, dataset, config, seed), g in pooled.groupby(['source', 'dataset', 'config', 'seed'], sort=False):
        expected = L.DATASETS[dataset]['origins']
        complete = sorted(g.origin) == expected
        rows.append(dict(dataset=dataset, config=config, seed=seed, source=source, origins_scored=len(g),
                         origins_expected=len(expected), complete=complete,
                         equal_origin_rmsle=float(g.rmsle.mean()) if complete else np.nan))
    return pd.DataFrame(rows, columns=['dataset', 'config', 'seed', 'source', 'origins_scored', 'origins_expected',
                                       'complete', 'equal_origin_rmsle'])


def seed_summary_table(equal):
    """Mean and sd (ddof = 1) over the three fixed seeds for L0 and 'tuned'; tuned - L0 per seed."""
    seeds = [str(s) for s in L.SEEDS]
    usable = equal[equal.complete.astype(bool) & equal.source.isin(['lgb_grid_run', 'tuned_selection'])
                   & equal.config.isin([L.FROZEN_CONFIG, TUNED]) & equal.seed.astype(str).isin(seeds)]
    summary, paired = [], []
    for dataset in L.DATASETS:
        per = {}
        for config in (L.FROZEN_CONFIG, TUNED):
            g = usable[(usable.dataset == dataset) & (usable.config == config)]
            values = {str(s): float(v) for s, v in zip(g.seed, g.equal_origin_rmsle)}
            if not values:
                continue
            per[config] = values
            v = np.array([values[s] for s in seeds if s in values])
            summary.append(dict(dataset=dataset, config=config, n_seeds=len(v), seeds=' '.join(s for s in seeds if s in values),
                                complete_three_seeds=len(v) == len(seeds), mean_rmsle=float(v.mean()),
                                sd_rmsle_ddof1=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                                min_rmsle=float(v.min()), max_rmsle=float(v.max())))
        if len(per) == 2:
            common = [s for s in seeds if s in per[L.FROZEN_CONFIG] and s in per[TUNED]]
            d = np.array([per[TUNED][s] - per[L.FROZEN_CONFIG][s] for s in common])
            for s, value in zip(common, d):
                paired.append(dict(dataset=dataset, seed=s, rmsle_L0=per[L.FROZEN_CONFIG][s], rmsle_tuned=per[TUNED][s],
                                   tuned_minus_L0=float(value), relative_percent=float(100 * value / per[L.FROZEN_CONFIG][s])))
            if len(d):
                base = float(np.mean([per[L.FROZEN_CONFIG][s] for s in common]))
                paired.append(dict(dataset=dataset, seed=f'mean_over_{len(d)}_seeds', rmsle_L0=base,
                                   rmsle_tuned=float(np.mean([per[TUNED][s] for s in common])), tuned_minus_L0=float(d.mean()),
                                   relative_percent=float(100 * d.mean() / base)))
                paired.append(dict(dataset=dataset, seed=f'sd_ddof1_over_{len(d)}_seeds', rmsle_L0=np.nan, rmsle_tuned=np.nan,
                                   tuned_minus_L0=float(d.std(ddof=1)) if len(d) > 1 else np.nan, relative_percent=np.nan))
    return (pd.DataFrame(summary, columns=['dataset', 'config', 'n_seeds', 'seeds', 'complete_three_seeds', 'mean_rmsle',
                                           'sd_rmsle_ddof1', 'min_rmsle', 'max_rmsle']),
            pd.DataFrame(paired, columns=['dataset', 'seed', 'rmsle_L0', 'rmsle_tuned', 'tuned_minus_L0', 'relative_percent']))


def anchor_check(tidy, equal):
    """New L0 forecasts against the stored LGB127 forecasts (same rows, same scorer), and the stored forecasts against
    the LGB127 row of the manuscript's comparison table.  ASHRAE: L0 seed 20261009; CU-BEMS: mean of the three L0 seeds."""
    reference = tidy[tidy.source == 'stored_LGB127_reference']
    rows = []
    for dataset, source, seed in (('main', 'lgb_grid_run', str(L.SELECTOR_SEED)),
                                  ('external', 'seed_mean_prediction', 'mean_prediction_of_3_seeds')):
        new = tidy[(tidy.source == source) & (tidy.dataset == dataset) & (tidy.config == L.FROZEN_CONFIG) & (tidy.seed == seed)]
        merged = new.merge(reference[reference.dataset == dataset], on=['dataset', 'origin', 'meter'], suffixes=('_new', '_stored'))
        for r in merged.itertuples():
            rows.append(dict(dataset=dataset, origin=r.origin, meter=r.meter, rows=r.rows_new, rmsle_new_L0=r.rmsle_new,
                             rmsle_stored_LGB127=r.rmsle_stored, abs_difference=abs(r.rmsle_new - r.rmsle_stored)))
    manuscript = {}
    table = L.RESEARCH / 'stage4_time_series' / 'two_dataset_comparisons_v1' / '20261009_225342' / 'comparison.csv'
    if table.exists():
        row = pd.read_csv(table, encoding='utf-8-sig', float_precision='round_trip').set_index('method').loc['LGB127']
        for dataset, column in (('main', 'main_rmsle'), ('external', 'external_rmsle')):
            e = equal[(equal.source == 'stored_LGB127_reference') & (equal.dataset == dataset) & equal.complete.astype(bool)]
            if len(e):
                here = float(e.equal_origin_rmsle.iloc[0])
                manuscript[dataset] = dict(manuscript_LGB127_equal_origin_rmsle=float(row[column]), stored_forecasts_scored_here=here,
                                           abs_difference=abs(here - float(row[column])))
    return pd.DataFrame(rows, columns=['dataset', 'origin', 'meter', 'rows', 'rmsle_new_L0', 'rmsle_stored_LGB127', 'abs_difference']), manuscript


def load_selection(path, datasets):
    chosen = pd.read_csv(path, float_precision='round_trip')
    need(not chosen.duplicated(['dataset', 'origin', 'meter']).any() and chosen.selected_config.isin(L.CONFIGS).all(),
         'Invalid selection file')
    table = {}
    for row in chosen.to_dict('records'):
        if row['dataset'] in datasets:
            L.check_job(row['dataset'], row['origin'], int(row['meter']), row['selected_config'])
            table[(row['dataset'], row['origin'], int(row['meter']))] = row
    return chosen, table


def check_selection_against_refits(table, index, results, strict):
    """The selection file must agree with what the refits recorded about their own selectors."""
    problems = []
    for (dataset, origin, meter), row in table.items():
        recorded = {}
        for config in L.CONFIGS:
            key = (dataset, origin, meter, config, L.SELECTOR_SEED)
            if key in index:
                r = results[key]
                recorded[config] = r['selector_validation_rmsle_clipped']
                listed, listed_rounds = row.get(f'val_{config}'), row.get(f'rounds_{config}')
                if (pd.isna(listed) or pd.isna(listed_rounds) or listed != r['selector_validation_rmsle_clipped']
                        or int(listed_rounds) != r['frozen_rounds']):
                    problems.append(f'{dataset}/{origin}/meter{meter}/{config}: selection file and refit record differ')
        if len(recorded) == len(L.CONFIGS):
            again = min(recorded, key=lambda c: (recorded[c], L.CONFIGS.index(c)))
            if again != row['selected_config']:
                problems.append(f'{dataset}/{origin}/meter{meter}: rule gives {again}, file says {row["selected_config"]}')
        elif strict:
            problems.append(f'{dataset}/{origin}/meter{meter}: not all eight seed-{L.SELECTOR_SEED} refits exist')
    return problems


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root', type=Path, default=L.HERE / 'runs')
    a.add_argument('--selection', type=Path, default=L.HERE / L.SELECTION_FILE)
    a.add_argument('--dataset', nargs='*', default=list(L.DATASETS), choices=list(L.DATASETS))
    a.add_argument('--config', nargs='*', default=list(L.CONFIGS), choices=list(L.CONFIGS),
                   help='configurations whose predictions may be opened (test mode only; default all eight)')
    a.add_argument('--test-mode', action='store_true', help='plumbing tests: partial rosters and a test selection file are '
                   'accepted; outputs are stamped NOT A RESULT')
    a.add_argument('--out', type=Path, default=None)
    x = a.parse_args(argv)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    root = L.check_root(x.root)
    selection = x.selection.resolve()
    if not selection.is_file():
        log('REFUSED: selection file does not exist:', selection, '- run select_lgb_config.py first; nothing was scored')
        return 1
    selection_sha = L.sha256(selection)
    real = root == (L.HERE / 'runs').resolve() and selection == (L.HERE / L.SELECTION_FILE).resolve()
    need(x.test_mode or (real and list(x.dataset) == list(L.DATASETS) and list(x.config) == list(L.CONFIGS)),
         'Without --test-mode only the complete real run (runs/, lgb_tuning_selection.csv, both data sets, all configurations) is scored')
    need(not (x.test_mode and real), '--test-mode must not be used on the real run tree with the real selection file')
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out = (x.out if x.out is not None else (root / 'scores' if x.test_mode else L.HERE / 'scores') / stamp).resolve()
    need(L.HERE in out.parents and not out.exists(), f'Output must be a new folder inside {L.HERE}: {out}')

    # ---- inventory and all refusals BEFORE any target is read ------------------------------------------------
    chosen, table = load_selection(selection, x.dataset)
    index, unfinished = {}, []
    for job in L.discover(root):
        if job['phase'] != 'refit' or job['dataset'] not in x.dataset or job['config'] not in x.config:
            continue
        if not job['finished']:
            unfinished.append(L.rel(job['path']))
            continue
        index[(job['dataset'], job['origin'], job['meter'], job['config'], job['seed'])] = job['path']
    results = {key: L.read_json(path / L.RESULT) for key, path in index.items()}
    missing = []
    for dataset in x.dataset:
        d = L.DATASETS[dataset]
        for origin in d['origins']:
            for meter in d['meters']:
                row = table.get((dataset, origin, meter))
                if row is None:
                    missing.append(f'selection row {dataset}/{origin}/meter{meter}')
                    continue
                wanted = {(c, L.SELECTOR_SEED) for c in L.CONFIGS}
                wanted |= {(c, s) for c in (L.FROZEN_CONFIG, row['selected_config']) for s in L.SEEDS}
                missing += [f'{dataset}/{origin}/meter{meter}/{c}/refit_seed{s}' for c, s in sorted(wanted)
                            if (dataset, origin, meter, c, s) not in index]
    problems = check_selection_against_refits(table, index, results, strict=not x.test_mode)
    if not x.test_mode and (missing or unfinished or problems):
        log('REFUSED: the run is not complete or the selection file does not match it; nothing was scored.')
        log('missing', len(missing), missing[:8], '| unfinished folders', len(unfinished), unfinished[:8], '| problems', len(problems), problems[:8])
        return 1
    need(index, f'No finished refit under {root}')

    # ---- scoring (development targets are read from here on) -------------------------------------------------
    tidy, cache = [], {}

    def parts_of(dataset, origin, config_of_meter, seed):
        parts = {}
        for meter, config in config_of_meter.items():
            key = (dataset, origin, meter, config, seed)
            if key not in index:
                continue
            if key not in cache:
                cache[key] = read_refit(index[key], *key)[1:]
            parts[meter] = cache[key]
        return parts

    def add(source, dataset, config, seed, origin, parts, config_of_meter=None):
        if not parts:
            return
        for meter, m in score_origin(dataset, origin, parts).items():
            used = '' if meter == 'all' or config_of_meter is None else config_of_meter[meter]
            key = None if meter == 'all' or config_of_meter is None else (dataset, origin, meter, config_of_meter[meter], seed)
            tidy.append(dict(dataset=dataset, config=config, seed=str(seed), origin=origin, meter=meter, rmsle=m['rmsle'],
                             rows=m['rows'], source=source, config_used=used,
                             frozen_rounds='' if key is None else results[key]['frozen_rounds'],
                             run_dir='' if key is None else L.rel(index[key])))
        log('SCORED', source, dataset, config, seed, origin)

    for dataset in x.dataset:
        d = L.DATASETS[dataset]
        for origin in d['origins']:
            add('stored_LGB127_reference', dataset, L.FROZEN_CONFIG, REFERENCE_SEED_LABEL[dataset], origin, reference_parts(dataset, origin))
            for seed in L.SEEDS:
                for config in x.config:
                    same = {meter: config for meter in d['meters']}
                    add('lgb_grid_run', dataset, config, seed, origin, parts_of(dataset, origin, same, seed), same)
                picked = {meter: table[(dataset, origin, meter)]['selected_config'] for meter in d['meters']
                          if (dataset, origin, meter) in table and table[(dataset, origin, meter)]['selected_config'] in x.config}
                add('tuned_selection', dataset, TUNED, seed, origin, parts_of(dataset, origin, picked, seed), picked)
            # mean of the three seeds' predictions (the convention of the stored CU-BEMS reference, run_external.py l. 190)
            for label, config_of_meter in ((L.FROZEN_CONFIG, {m: L.FROZEN_CONFIG for m in d['meters']}),
                                           (TUNED, {m: table[(dataset, origin, m)]['selected_config'] for m in d['meters']
                                                    if (dataset, origin, m) in table and table[(dataset, origin, m)]['selected_config'] in x.config})):
                per_seed = [parts_of(dataset, origin, config_of_meter, seed) for seed in L.SEEDS]
                if all(sorted(p) == d['meters'] for p in per_seed):
                    mean = {m: (per_seed[0][m][0], np.mean([np.maximum(p[m][1], 0) for p in per_seed], axis=0)) for m in d['meters']}
                    add('seed_mean_prediction', dataset, label, 'mean_prediction_of_3_seeds', origin, mean)
    tidy = pd.DataFrame(tidy)
    equal = equal_origin_table(tidy)
    summary, paired = seed_summary_table(equal)
    anchors, manuscript = anchor_check(tidy, equal)
    first = equal[(equal.source == 'lgb_grid_run') & (equal.seed.astype(str) == str(L.SELECTOR_SEED))]
    per_origin = tidy[(tidy.source == 'lgb_grid_run') & (tidy.seed == str(L.SELECTOR_SEED)) & (tidy.meter.astype(str) == 'all')]
    wide = per_origin.pivot_table(index=['dataset', 'config'], columns='origin', values='rmsle', aggfunc='first')
    wide.columns = [f'rmsle_{c}' for c in wide.columns]
    all_configs = first[['dataset', 'config', 'origins_scored', 'origins_expected', 'complete', 'equal_origin_rmsle']].merge(
        wide.reset_index(), on=['dataset', 'config'], how='left') if len(first) else first
    counts = []
    for dataset in x.dataset:
        sub = chosen[chosen.dataset == dataset]
        for config in L.CONFIGS:
            capped = sub[f'reached_cap_{config}'].astype(str).str.lower().eq('true')
            counts.append(dict(dataset=dataset, config=config, jobs_selected=int((sub.selected_config == config).sum()), jobs=len(sub),
                               selectors_reaching_cap_9999=int(capped.sum()),
                               selected_and_reaching_cap=int((capped & (sub.selected_config == config)).sum())))
    out.mkdir(parents=True)
    tidy.to_csv(out / 'scores_tidy.csv', index=False)
    equal.to_csv(out / 'scores_equal_origin.csv', index=False)
    summary.to_csv(out / 'scores_seed_summary.csv', index=False)
    paired.to_csv(out / 'scores_tuned_minus_L0.csv', index=False)
    all_configs.to_csv(out / 'scores_all_configs_seed20261009.csv', index=False)
    equal[equal.source.isin(['seed_mean_prediction', 'stored_LGB127_reference'])].to_csv(out / 'scores_seed_mean_prediction.csv', index=False)
    pd.DataFrame(counts).to_csv(out / 'selection_counts.csv', index=False)
    anchors.to_csv(out / 'anchor_check.csv', index=False)
    refit_times = [results[k]['timings']['started_at'] for k in index]
    receipt = {'status': 'SMOKE_PLUMBING_ONLY_NOT_A_RESULT' if x.test_mode else 'COMPLETE_LGB_GRID_DEVELOPMENT_SCORING',
               'root': L.rel(root) if root != L.HERE else '.', 'test_mode': x.test_mode,
               'selection_file': {'path': L.rel(selection), 'sha256': selection_sha,
                                  'modified': datetime.datetime.fromtimestamp(selection.stat().st_mtime).astimezone().isoformat(),
                                  'earliest_refit_start_in_root': min(refit_times) if refit_times else None},
               'datasets': list(x.dataset), 'configs_opened': list(x.config), 'refit_jobs_read': len(cache), 'refit_jobs_found': len(index),
               'missing_jobs': missing, 'unfinished_folders_ignored': unfinished, 'selection_consistency_problems': problems,
               'anchor_check': {'new_L0_vs_stored_LGB127_comparisons': len(anchors),
                                'largest_abs_rmsle_difference': None if anchors.empty else float(anchors.abs_difference.max()),
                                'stored_LGB127_vs_manuscript_table': manuscript},
               'created_at': datetime.datetime.now().astimezone().isoformat(),
               'conventions': 'Per origin: RMSLE over all observed rows, all meter types pooled (LightGBM predicts every row; no fallback); '
                              'equal-weight mean over origins; sd over seeds uses ddof=1; per-meter rows are the meter strata. '
                              "'tuned' = for every job the configuration of the selection file.",
               'scorer_sha256': L.sha256(Path(__file__)), 'score_deep_sha256': L.sha256(L.T24 / 'score_deep.py'),
               'lgb_grid_sha256': L.sha256(L.GRID_FILE),
               'truth_sources': {'main': ['R/data_cache/' + c for c in SD.CACHE_RANGES if 'main' in x.dataset],
                                 'external': 'R/external_candidates/cu_bems/' + SD.EXT_TARGET_STORE if 'external' in x.dataset else None},
               'development_data_only': True, 'final_test_read': False, 'model_selection_performed': False}
    L.write_json_new(out / 'score_receipt.json', receipt)
    if x.test_mode:
        (out / 'SMOKE_NOT_A_RESULT.txt').write_text('Scores of plumbing / replay runs. Not results.' + chr(10), encoding='utf-8')
    with pd.option_context('display.width', 220, 'display.max_columns', 20, 'display.max_rows', 500):
        for name, frame in (('equal-origin RMSLE', equal), ('seed summary', summary), ('tuned - L0', paired),
                            ('anchor: new L0 vs stored LGB127', anchors)):
            if len(frame):
                print(f'--- {name} ---', flush=True)
                print(frame.to_string(index=False), flush=True)
    log('WROTE', out)
    print('SELECTION_SHA256', selection.name, selection_sha, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
