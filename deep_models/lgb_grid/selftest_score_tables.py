"""Self-test of the aggregation tables of score_lgb_grid.py on a SYNTHETIC tidy table.

    python selftest_score_tables.py

The smoke test can only score partial rosters, so the equal-origin mean, the mean / sd over seeds and the
tuned - L0 table are checked here on fabricated per-origin values (a formula of data set, configuration, seed and
origin).  No prediction, target or real score is opened; the expected values are computed independently with the
standard library (statistics.fmean, statistics.stdev = n - 1 denominator).  The check that ties a selection file to
the selector facts recorded by the refits is exercised with the synthetic selection of selftest_select.py.
Writes selftest/score_tables_<stamp>/selftest_result.json; exit code 0 only if every check passes.
"""
import sys

sys.dont_write_bytecode = True

import datetime
import math
import statistics

import lgb_common as L
import pandas as pd
import score_lgb_grid as G


def value(dataset, config, seed, origin_index):
    """Fabricated per-origin RMSLE."""
    base = 1.0 if dataset == 'main' else 0.4
    c = 9 if config == G.TUNED else int(config[1:])
    return base + 0.013 * c - 0.0007 * c * c + 0.0031 * (seed - L.SEEDS[0]) * (1 + 0.1 * c) + 0.05 * origin_index


def main():
    rows, expected = [], {}
    for dataset, d in L.DATASETS.items():
        runs = [(c, s, 'lgb_grid_run') for c in L.CONFIGS for s in L.SEEDS if s == L.SELECTOR_SEED or c == L.FROZEN_CONFIG]
        runs += [(G.TUNED, s, 'tuned_selection') for s in L.SEEDS]
        for config, seed, source in runs:
            per_origin = [value(dataset, config, seed, i) for i in range(len(d['origins']))]
            expected[(dataset, config, seed)] = statistics.fmean(per_origin)
            for origin, v in zip(d['origins'], per_origin):
                rows.append(dict(dataset=dataset, config=config, seed=str(seed), origin=origin, meter='all', rmsle=v, rows=1000, source=source))
                rows.append(dict(dataset=dataset, config=config, seed=str(seed), origin=origin, meter=0, rmsle=v + 9.0, rows=400, source=source))
    # an incomplete group: L3 at seed 20261010 for the first ASHRAE origin only
    rows.append(dict(dataset='main', config='L3', seed=str(L.SEEDS[1]), origin=L.DATASETS['main']['origins'][0], meter='all', rmsle=1.5, rows=1000,
                     source='lgb_grid_run'))
    tidy = pd.DataFrame(rows)
    equal = G.equal_origin_table(tidy)
    summary, paired = G.seed_summary_table(equal)
    checks = []

    def check(name, ok, detail=''):
        checks.append({'check': name, 'result': 'PASS' if ok else 'FAIL', 'detail': str(detail)})
        L.log('PASS' if ok else 'FAIL', name, detail)

    def close(a, b):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)

    got = {(r.dataset, r.config, int(r.seed)): r for r in equal.itertuples() if r.complete}
    check('equal-origin RMSLE = plain mean of the pooled per-origin values (per-meter rows ignored)',
          set(got) == set(expected) and all(close(got[k].equal_origin_rmsle, expected[k]) for k in expected), f'{len(got)} groups')
    partial = equal[(equal.dataset == 'main') & (equal.config == 'L3') & (equal.seed == str(L.SEEDS[1]))]
    check('incomplete origin roster: flagged, no equal-origin value',
          len(partial) == 1 and not bool(partial.complete.iloc[0]) and pd.isna(partial.equal_origin_rmsle.iloc[0]))
    ok, detail = True, {}
    for dataset in L.DATASETS:
        for config in (L.FROZEN_CONFIG, G.TUNED):
            values = [expected[(dataset, config, s)] for s in L.SEEDS]
            row = summary[(summary.dataset == dataset) & (summary.config == config)]
            ok &= len(row) == 1 and close(row.mean_rmsle.iloc[0], statistics.fmean(values)) \
                and close(row.sd_rmsle_ddof1.iloc[0], statistics.stdev(values)) and int(row.n_seeds.iloc[0]) == 3 \
                and bool(row.complete_three_seeds.iloc[0])
            detail[f'{dataset}/{config}'] = (statistics.fmean(values), statistics.stdev(values))
    check('seed summary: mean and sd with n - 1 over the three seeds, for L0 and tuned only', ok and len(summary) == 4, detail)
    ok = True
    for dataset in L.DATASETS:
        diffs = [expected[(dataset, G.TUNED, s)] - expected[(dataset, L.FROZEN_CONFIG, s)] for s in L.SEEDS]
        sub = paired[paired.dataset == dataset].set_index('seed')
        ok &= all(close(sub.loc[str(s), 'tuned_minus_L0'], v) for s, v in zip(L.SEEDS, diffs))
        ok &= close(sub.loc['mean_over_3_seeds', 'tuned_minus_L0'], statistics.fmean(diffs))
        ok &= close(sub.loc['sd_ddof1_over_3_seeds', 'tuned_minus_L0'], statistics.stdev(diffs))
        base = statistics.fmean(expected[(dataset, L.FROZEN_CONFIG, s)] for s in L.SEEDS)
        ok &= close(sub.loc['mean_over_3_seeds', 'relative_percent'], 100 * statistics.fmean(diffs) / base)
    check('tuned - L0: per seed, mean and sd (n - 1) of the paired differences', ok)
    first = equal[(equal.source == 'lgb_grid_run') & (equal.seed.astype(str) == str(L.SELECTOR_SEED)) & equal.complete.astype(bool)]
    check('all eight configurations are present at the selection seed for both data sets',
          sorted(zip(first.dataset, first.config)) == sorted((d, c) for d in L.DATASETS for c in L.CONFIGS))
    # ---- consistency check between a selection file and the selector facts recorded by the refits ----------------
    # input: the synthetic selection of selftest_select.py (case_rules: ties, a capped selector, non-L0 choices)
    candidates = sorted((L.HERE / 'selftest').glob('select_*/case_rules/' + L.SELECTION_FILE))
    L.need(candidates, 'Run selftest_select.py first')
    _, table = G.load_selection(candidates[-1], list(L.DATASETS))
    index, results = {}, {}
    for (dataset, origin, meter), row in table.items():
        for config in L.CONFIGS:
            key = (dataset, origin, meter, config, L.SELECTOR_SEED)
            index[key] = None
            results[key] = {'selector_validation_rmsle_clipped': float(row[f'val_{config}']), 'frozen_rounds': int(row[f'rounds_{config}'])}
    check('consistency: a selection file agrees with matching refit records', G.check_selection_against_refits(table, index, results, True) == [],
          L.rel(candidates[-1]))
    key = next(iter(results))
    changed = dict(results)
    changed[key] = dict(results[key], selector_validation_rmsle_clipped=math.nextafter(results[key]['selector_validation_rmsle_clipped'], 9.0))
    check('consistency: a selector metric that differs in the last place is detected',
          len(G.check_selection_against_refits(table, index, changed, True)) >= 1)
    job = next(iter(table))
    swapped = dict(table)
    swapped[job] = dict(table[job], selected_config='L1' if table[job]['selected_config'] != 'L1' else 'L2')
    check('consistency: a choice that violates the rule is detected',
          any('rule gives' in p for p in G.check_selection_against_refits(swapped, index, results, True)))
    fewer = {k: v for k, v in index.items() if k != key}
    check('consistency: a missing seed-20261009 refit is detected',
          any('not all eight' in p for p in G.check_selection_against_refits(table, fewer, results, True)))
    passed = all(c['result'] == 'PASS' for c in checks)
    out = L.HERE / 'selftest' / ('score_tables_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True)
    equal.to_csv(out / 'synthetic_scores_equal_origin.csv', index=False)
    summary.to_csv(out / 'synthetic_scores_seed_summary.csv', index=False)
    paired.to_csv(out / 'synthetic_scores_tuned_minus_L0.csv', index=False)
    (out / 'SYNTHETIC_NOT_A_RESULT.txt').write_text('Fabricated values for selftest_score_tables.py.' + chr(10), encoding='utf-8')
    L.write_json_new(out / 'selftest_result.json', {'status': 'ALL_PASS' if passed else 'FAILED', 'synthetic_numbers_only': True, 'checks': checks,
                                                    'score_lgb_grid_sha256': L.sha256(L.HERE / 'score_lgb_grid.py'),
                                                    'created_at': datetime.datetime.now().astimezone().isoformat()})
    L.log('SELFTEST', 'ALL_PASS' if passed else 'FAILED', len(checks), 'checks;', L.rel(out))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
