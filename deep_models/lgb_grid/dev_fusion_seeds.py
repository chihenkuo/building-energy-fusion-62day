"""Development stage (ASHRAE 2016, CU-BEMS 2019): the fixed fusions with every seed of the LightGBM expert, once with the
frozen configuration L0 and once with the configuration selected by the equal-budget grid ("tuned").

    python dev_fusion_seeds.py [--workers 4]

Purpose: separate the effect of tuning the tree (HPO-only) from the effect of fusion, and show how far the development
gains depend on the LightGBM seed.  S, C and T are the stored development forecasts (no training seed); streams without
168 observed context hours take the LightGBM forecast of the same seed, as in the original pool.  No rule is selected
here.  Post hoc analysis on development data; no validation or prospective file is opened.
Checks: with the stored LightGBM forecast the loader reproduces the development scores of H_horizon_rule (E3, E4, L).
Outputs: scores_dev_fusion/dev_fusion_by_origin.csv, dev_fusion_seed_summary.csv
"""
import os
for _k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import sys
sys.dont_write_bytecode = True
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; R = HERE.parents[2]; TS = R / 'stage4_time_series'
for p in [TS, TS / 'learned_hybrid_v2', TS / 'hybrid_diagnostics_v1', HERE]:
    if str(p) not in sys.path:
        sys.path.append(str(p))
SEEDS = [20261009, 20261010, 20261011]
ORIGINS = {'main': ['2016-06-01', '2016-07-01', '2016-08-01'], 'external': ['2019-01-01', '2019-04-01', '2019-07-01', '2019-10-01']}
METERS = {'main': [0, 1, 2, 3], 'external': [0, 1, 2]}


def fusions(p):
    L = p[:, 0]; hist = p[:, 1:].mean(axis=1)
    return {'L': L, 'L+S': p[:, :2].mean(axis=1), 'E3': p[:, :3].mean(axis=1), 'E4': p.mean(axis=1), 'L4': 0.625 * L + 0.375 * hist}


def one(job):
    import lgb_common as G
    from run_gate import outer_inputs
    import analyse as diag
    from score_lgb_grid import read_refit
    dataset, origin = job
    base, key, mapping, _, eligible, p, _ = outer_inputs(dataset, origin)
    y, _, observed, _ = diag.labels(dataset, origin, base, key, mapping)
    p = np.asarray(p, dtype='float64'); ids = base[key].to_numpy(); rows = []
    selection = pd.read_csv(HERE / 'lgb_tuning_selection.csv')
    pick = {r.meter: r.selected_config for r in selection[(selection.dataset == dataset) & (selection.origin == origin)].itertuples()}

    def add(source, seed, q):
        for name, v in fusions(q).items():
            rows.append(dict(dataset=dataset, origin=origin, tree=source, seed=seed, model=name, n=int(observed.sum()),
                             rmsle=float(np.sqrt(np.mean((v[observed] - y[observed]) ** 2)))))
    add('stored', 'stored', p)
    index = pd.Index(ids); assert index.is_unique
    for source in ['L0', 'tuned']:
        for seed in SEEDS:
            tree = np.full(len(ids), np.nan)
            for meter in METERS[dataset]:
                config = 'L0' if source == 'L0' else pick[meter]
                _, rid, v = read_refit(G.job_dir(HERE / 'runs', dataset, origin, meter, config, 'refit', seed), dataset, origin, meter, config, seed)
                pos = index.get_indexer(rid); assert (pos >= 0).all(); tree[pos] = v
            assert np.isfinite(tree).all()
            q = p.copy(); q[:, 0] = tree; q[~eligible, 1:] = tree[~eligible, None]
            add(source, seed, q)
    return rows


def main():
    a = argparse.ArgumentParser(); a.add_argument('--workers', type=int, default=4); x = a.parse_args()
    out = HERE / 'scores_dev_fusion'; out.mkdir()
    jobs = [(d, o) for d in ORIGINS for o in ORIGINS[d]]
    with ProcessPoolExecutor(x.workers) as pool:
        t = pd.DataFrame([r for rows in pool.map(one, jobs) for r in rows])
    t.to_csv(out / 'dev_fusion_by_origin.csv', index=False)
    m = t.groupby(['dataset', 'tree', 'seed', 'model']).rmsle.mean().rename('rmsle').reset_index()
    ha = pd.read_csv(HERE.parents[1] / 'H_horizon_rule/outputs/ha_dev_scores_equal_origin.csv')
    for ds, name in [('main', 'ashrae2016'), ('external', 'cubems2019')]:
        for model in ['L', 'L+S', 'E3', 'E4', 'L4']:
            old = ha[(ha.dataset == name) & (ha.scenario == 'observed_weather') & (ha.model == model)].rmsle.iloc[0]
            new = m[(m.dataset == ds) & (m.tree == 'stored') & (m.model == model)].rmsle.iloc[0]
            assert abs(old - new) < 1e-9, (ds, model, old, new)
    print('stored forecasts reproduce the development scores of H_horizon_rule')
    w = m[m.tree != 'stored'].pivot_table(index=['dataset', 'tree', 'seed'], columns='model', values='rmsle').reset_index()
    ref = w[w.tree == 'L0'].set_index(['dataset', 'seed']).L
    rows = []
    for (ds, tree), g in w.groupby(['dataset', 'tree']):
        for model in ['L', 'L+S', 'E3', 'E4', 'L4']:
            v = g.set_index('seed')[model].loc[SEEDS]; same = 100 * (1 - v / g.set_index('seed').L.loc[SEEDS])
            frozen = 100 * (1 - v / np.array([ref[(ds, s)] for s in SEEDS]))
            rows.append(dict(dataset=ds, tree=tree, model=model, mean=v.mean(), sd=v.std(ddof=1), gain_vs_same_tree=same.mean(), gain_vs_same_tree_sd=same.std(ddof=1),
                             gain_vs_L0=frozen.mean(), gain_vs_L0_sd=frozen.std(ddof=1), **{f'seed_{s}': v[s] for s in SEEDS}))
    s = pd.DataFrame(rows); s.to_csv(out / 'dev_fusion_seed_summary.csv', index=False)
    with pd.option_context('display.width', 220, 'display.max_columns', 30, 'display.float_format', '{:.4f}'.format):
        print(s.to_string(index=False))


if __name__ == '__main__':
    main()
