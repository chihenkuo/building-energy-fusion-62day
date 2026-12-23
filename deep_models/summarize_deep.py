"""T2-4: tables of the seed and equal-budget experiments, in the form fixed in TUNING_PROPOSAL.md, section 7.

    python summarize_deep.py scores/<stamp>

Reads the scorer output only (scores_tidy.csv, scores_equal_origin.csv), the LightGBM half of the experiment
(lgb_grid/scores/<stamp>) and the files that hold no score (tuning_selection.csv, selected_steps.json).  Nothing is
selected here.  Outputs in scores/<stamp>/summary/:
  seeds_default.csv      sixteen families, original configuration: RMSLE per seed, mean, sd, gain over LightGBM
  hpo_only.csv           four deep families and LightGBM: original against validation-selected configuration, per seed
  all_configs.csv        all eight configurations at the selection seed
  selection_counts.csv   how often every configuration was selected
  steps_at_cap.csv       jobs whose selected step equals the cap of the configuration
  same_seed_repeat.csv   same-seed repeat (reproduction plan) against the spread over seeds, on the same origin
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import t24_common as C
from t24_common import need

SEEDS = [20261009, 20261010, 20261011]
GRID_FAMILIES = ['LSTM', 'TSMixer', 'xLSTM_mLSTM', 'PatchTST']


def main():
    base = Path(sys.argv[1]).resolve(); out = base / 'summary'; out.mkdir()
    e = pd.read_csv(base / 'scores_equal_origin.csv'); t = pd.read_csv(base / 'scores_tidy.csv')
    paper = {f: d['paper'] for f, d in C.FAMILIES.items()}
    need(not t.smoke.any(), 'smoke runs present')

    # LightGBM half (scored on 2026-12-21)
    lgb_dirs = sorted((C.HERE / 'lgb_grid' / 'scores').iterdir()); need(len(lgb_dirs) == 1, 'expected one LightGBM score folder')
    lgb = pd.read_csv(lgb_dirs[0] / 'scores_equal_origin.csv')
    print(lgb.to_string(index=False)); print()

    # one entry per seed: the stored original is preferred over the partial reproduction runs of the same seed
    d = e[(e.config == 'default') & e.complete].sort_values('source').drop_duplicates(['dataset', 'family', 'seed'])
    piv = d.pivot_table(index=['dataset', 'family'], columns='seed', values='equal_origin_rmsle')
    need(list(piv.columns) == SEEDS and piv.notna().all().all() and len(piv) == 32, 'incomplete default seeds')
    piv['mean'] = piv[SEEDS].mean(axis=1); piv['sd'] = piv[SEEDS].std(axis=1, ddof=1)

    def lgb_seeds(dataset, config):
        g = lgb[(lgb.dataset == dataset) & (lgb.config == config) & lgb.seed.astype(str).str.isdigit()].copy(); g['seed'] = g.seed.astype(int)
        g = g.drop_duplicates('seed').set_index('seed').equal_origin_rmsle
        need(all(s in g.index for s in SEEDS), f'LightGBM seeds missing: {dataset} {config}')
        return g.loc[SEEDS]
    l0 = {ds: lgb_seeds(ds, 'L0') for ds in C.DATASETS}
    for ds in C.DATASETS:
        m = l0[ds].mean(); idx = piv.index.get_level_values(0) == ds
        piv.loc[idx, 'lgb_mean'] = m
        piv.loc[idx, 'gain_pct'] = 100 * (m - piv.loc[idx, 'mean']) / m
        for s in SEEDS:                                                          # best and least favourable pairing of seeds
            piv.loc[idx, f'gain_seed_{s}'] = 100 * (l0[ds][s] - piv.loc[idx, s]) / l0[ds][s]
        piv.loc[idx, 'seeds_better_than_every_lgb_seed'] = (piv.loc[idx, SEEDS].lt(l0[ds].min())).sum(axis=1)
    piv['rank'] = piv.groupby(level=0)['mean'].rank().astype(int)
    piv = piv.reset_index(); piv.insert(2, 'paper', piv.family.map(paper))
    piv.to_csv(out / 'seeds_default.csv', index=False)

    rows = []
    for ds in C.DATASETS:
        for fam in GRID_FAMILIES + ['LightGBM']:
            if fam == 'LightGBM':
                a = l0[ds]; b = lgb_seeds(ds, 'tuned')
            else:
                a = d[(d.dataset == ds) & (d.family == fam)].set_index('seed').equal_origin_rmsle.loc[SEEDS]
                g = e[(e.dataset == ds) & (e.family == fam) & (e.config == 'tuned') & e.complete].set_index('seed').equal_origin_rmsle
                need(sorted(g.index) == SEEDS, f'tuned seeds missing {ds} {fam}'); b = g.loc[SEEDS]
            ch = 100 * (b / a - 1)
            rows.append(dict(dataset=ds, family=fam, paper=paper.get(fam, 'LightGBM'), default_mean=a.mean(), default_sd=a.std(ddof=1),
                             tuned_mean=b.mean(), tuned_sd=b.std(ddof=1), change_pct=100 * (b.mean() / a.mean() - 1),
                             change_seed_min=ch.min(), change_seed_max=ch.max(),
                             **{f'default_{s}': a[s] for s in SEEDS}, **{f'tuned_{s}': b[s] for s in SEEDS}))
    h = pd.DataFrame(rows)
    for ds in C.DATASETS:
        i = h.dataset == ds; r = h[i & (h.family == 'LightGBM')].iloc[0]
        h.loc[i, 'default_gain_vs_lgb'] = 100 * (1 - h.loc[i, 'default_mean'] / r.default_mean)
        h.loc[i, 'tuned_gain_vs_tuned_lgb'] = 100 * (1 - h.loc[i, 'tuned_mean'] / r.tuned_mean)
        h.loc[i, 'tuned_gain_vs_default_lgb'] = 100 * (1 - h.loc[i, 'tuned_mean'] / r.default_mean)
    h.to_csv(out / 'hpo_only.csv', index=False)

    # all configurations at the selection seed (c0 = the stored original run)
    a = e[(e.seed == SEEDS[0]) & e.complete & e.family.isin(GRID_FAMILIES) & (e.config != 'tuned')]
    a = a.sort_values('source').drop_duplicates(['dataset', 'family', 'config']).copy(); a['config'] = a.config.replace('default', 'c0')
    p = a.pivot_table(index=['dataset', 'family'], columns='config', values='equal_origin_rmsle')
    need(p.shape == (8, 8) and p.notna().all().all(), f'incomplete grid {p.shape}')
    p['tuned'] = e[(e.seed == SEEDS[0]) & (e.config == 'tuned')].set_index(['dataset', 'family']).equal_origin_rmsle
    p['best_config_on_scored_windows_for_information'] = p[[f'c{i}' for i in range(8)]].idxmin(axis=1)
    p.reset_index().to_csv(out / 'all_configs.csv', index=False)

    s = pd.read_csv(C.HERE / 'tuning_selection.csv'); need(len(s) == 96 and (s.configs_available == 8).all(), 'partial selection')
    s['selected_config'] = s.selected_config.replace('default', 'c0')
    sc = s.groupby(['dataset', 'family']).selected_config.value_counts().unstack(fill_value=0)
    sc.reset_index().to_csv(out / 'selection_counts.csv', index=False)

    grid = C.load_grid(); x = t[(t.meter.astype(str) != 'all') & (t.config != 'tuned') & t.selected_steps.notna()].copy()
    x = x.sort_values('source').drop_duplicates(['dataset', 'family', 'config', 'seed', 'origin', 'meter'])

    def cap(r):
        if r.config == 'default':
            return C.FAMILIES[r.family]['cap']
        return grid[r.family][r.config].get('cap', C.FAMILIES[r.family]['cap'])
    x['cap'] = [cap(r) for r in x.itertuples()]; x['at_cap'] = x.selected_steps >= x.cap
    cp = x.groupby(['dataset', 'family', 'config']).agg(jobs=('at_cap', 'size'), at_cap=('at_cap', 'sum'), cap=('cap', 'first'),
                                                       median_steps=('selected_steps', 'median')).reset_index()
    cp.to_csv(out / 'steps_at_cap.csv', index=False)

    # same seed, same origin: repeat on the second workstation against the spread over seeds
    al = t[(t.meter.astype(str) == 'all') & (t.config == 'default')]; rows = []
    for (ds, fam), g in al[al.source == 't2_4_run'].groupby(['dataset', 'family'], sort=False):
        origin = {'main': '2016-07-01', 'external': '2019-01-01'}[ds]
        rep = g[(g.seed == SEEDS[0]) & (g.origin == origin)].rmsle; need(len(rep) == 1, f'repeat missing {ds} {fam}')
        o = al[(al.source == 'original_stored') & (al.dataset == ds) & (al.family == fam) & (al.origin == origin)].rmsle.iloc[0]
        v = [o] + [g[(g.seed == q) & (g.origin == origin)].rmsle.iloc[0] for q in SEEDS[1:]]
        rows.append(dict(dataset=ds, family=fam, origin=origin, original=o, repeat=rep.iloc[0], repeat_change_pct=100 * (rep.iloc[0] / o - 1),
                         sd_over_seeds=np.std(v, ddof=1), range_over_seeds_pct=100 * (max(v) - min(v)) / np.mean(v)))
    pd.DataFrame(rows).to_csv(out / 'same_seed_repeat.csv', index=False)

    with pd.option_context('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 200, 'display.float_format', '{:.4f}'.format):
        for f in ['seeds_default', 'hpo_only', 'all_configs', 'selection_counts', 'steps_at_cap', 'same_seed_repeat']:
            print('=====', f); print(pd.read_csv(out / f'{f}.csv').to_string(index=False)); print()


if __name__ == '__main__':
    main()
