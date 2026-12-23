"""Figure 2 of the revised manuscript: (a, b) single-model benchmark with three seeds, (c, d) equal tuning budget.

Every value is read from a result file:
  trainable models            T2_4_deep_models/scores/<stamp>/summary/{seeds_default,hpo_only}.csv
  LightGBM and tree + weekly  T2_4_deep_models/lgb_grid/scores_dev_fusion/dev_fusion_seed_summary.csv (three seeds)
  S, C, T (no training seed)  H_horizon_rule/outputs/ha_dev_scores_equal_origin.csv
  hurdle, fine-tuned Chronos  one run each, values of the submitted figure (figures/fig2_4_development.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from r1style import *

HERE = Path(__file__).resolve().parent
T24 = HERE.parents[1] / 'T2_4_deep_models'
runs = sorted(p for p in (T24 / 'scores').iterdir() if (p / 'summary' / 'hpo_only.csv').exists())
assert len(runs) == 1, runs
S = pd.read_csv(runs[0] / 'summary/seeds_default.csv'); H = pd.read_csv(runs[0] / 'summary/hpo_only.csv')
F = pd.read_csv(T24 / 'lgb_grid/scores_dev_fusion/dev_fusion_seed_summary.csv').set_index(['dataset', 'tree', 'model'])
D = pd.read_csv(HERE.parents[1] / 'H_horizon_rule/outputs/ha_dev_scores_equal_origin.csv')
D = D[D.scenario == 'observed_weather'].set_index(['dataset', 'model']).rmsle
SETS = [('main', 'ashrae2016', 'ASHRAE'), ('external', 'cubems2019', 'CU-BEMS')]
FAMILY = {'LSTM': 'Recurrent/conv.', 'xLSTM_mLSTM': 'Recurrent/conv.', 'TCN': 'Recurrent/conv.', 'ConvTimeNet': 'Recurrent/conv.',
          'TimesNet': 'Recurrent/conv.', 'DLinear': 'MLP/linear', 'NHITS': 'MLP/linear', 'TSMixer': 'MLP/linear', 'TiDE': 'MLP/linear',
          'TimeMixer': 'MLP/linear', 'PatchTST': 'Transformer', 'TFT': 'Transformer', 'TimeXer': 'Transformer', 'iTransformer': 'Transformer',
          'TimeMAE_scratch400': 'Transformer', 'AutoTimes_GPT2': 'Pretrained'}
LABEL = {'TimeMAE_scratch400': 'TimeMAE (scratch)', 'AutoTimes_GPT2': 'AutoTimes (GPT-2)', 'xLSTM_mLSTM': 'xLSTM'}
SINGLE_RUN = {'Hurdle (H)': ('Tree', 0.986039, 0.370409), 'Chronos-2 fine-tuned': ('Pretrained', 1.005610, np.nan)}
fam_col = {'Statistical': C['grey'], 'Tree': C['orange'], 'Recurrent/conv.': C['sky'], 'MLP/linear': C['green'],
           'Transformer': C['purple'], 'Pretrained': C['red']}

rows = []
for k, (ds, dev, name) in enumerate(SETS):
    ref = F.loc[(ds, 'L0', 'L')]

    def add(model, family, mean, sd=0.0, seeds=1):
        rows.append(dict(dataset=name, model=model, family=family, rmsle=mean, sd=sd, seeds=seeds,
                         gain=100 * (1 - mean / ref['mean']), gain_sd=100 * sd / ref['mean']))
    add('L (LightGBM)', 'Tree', ref['mean'], ref.sd, 3)
    r = F.loc[(ds, 'L0', 'L+S')]; add('½L+½S', 'Statistical', r['mean'], r.sd, 3)
    add('Weekly profile (S)', 'Statistical', D[(dev, 'S')], 0.0, 0)
    add('Chronos-2 (C)', 'Pretrained', D[(dev, 'C')], 0.0, 0); add('TimesFM 3.0 (T)', 'Pretrained', D[(dev, 'T')], 0.0, 0)
    for m, (fam, a, c) in SINGLE_RUN.items():
        add(m, fam, (a, c)[k])
    for r in S[S.dataset == ds].itertuples():
        add(LABEL.get(r.family, r.family), FAMILY[r.family], r.mean, r.sd, 3)
d = pd.DataFrame(rows); d.to_csv(HERE / 'Fig2_r1_data.csv', index=False)
order = d[(d.dataset == 'ASHRAE') & (d.model != 'L (LightGBM)')].sort_values('gain').model.tolist()

fig = plt.figure(figsize=(WIDTH, 176 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[2.35, 1], hspace=0.40, wspace=0.06, left=0.215, right=0.99, top=0.97, bottom=0.105)
y = np.arange(len(order)); first = None
for k, (_, _, name) in enumerate(SETS):
    ax = fig.add_subplot(gs[0, k], sharey=first); first = first or ax
    g = d[d.dataset == name].set_index('model'); band = g.loc['L (LightGBM)', 'gain_sd']; g = g.loc[order]
    ax.axvspan(-band, band, color=C['orange'], alpha=0.25, lw=0, zorder=1)
    shown = np.clip(g.gain.fillna(0.0), -45, 20)
    ax.barh(y, shown, color=[fam_col[f] for f in g.family], height=0.68, zorder=3)
    for yi, v, sd, seeds in zip(y, g.gain, g.gain_sd, g.seeds):
        if np.isnan(v):
            ax.text(0.8, yi, 'n/a', va='center', fontsize=8, color='#555555')
        elif v < -45:
            ax.text(-44.5, yi, f'{v:.0f}%'.replace('-', '−'), va='center', ha='left', fontsize=8, color='white', zorder=5)
        elif seeds == 3:
            ax.plot([v - sd, v + sd], [yi, yi], color='k', lw=0.8, zorder=5)
            for e in (v - sd, v + sd):
                ax.plot([e, e], [yi - 0.18, yi + 0.18], color='k', lw=0.8, zorder=5)
    ax.axvline(0, color='k', lw=0.7, zorder=4); hgrid(ax); ax.set_xlim(-46, 14); ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel('RMSLE gain over L (%)')
    title(ax, 'ab'[k], f'{name}, original settings')
    if k == 0:
        ax.set_yticks(y, order); ax.tick_params(axis='y', length=0)
    else:
        ax.tick_params(axis='y', length=0, labelleft=False)

names = ['LightGBM', 'TSMixer', 'LSTM', 'xLSTM', 'PatchTST']; first = None
for k, (ds, _, name) in enumerate(SETS):
    ax = fig.add_subplot(gs[1, k], sharey=first); first = first or ax
    h = H[H.dataset == ds].copy(); h['label'] = h.family.replace({'xLSTM_mLSTM': 'xLSTM'}); h = h.set_index('label').loc[names[::-1]]
    e4 = F.loc[(ds, 'L0', 'E4')]['mean']; e4t = F.loc[(ds, 'tuned', 'E4')]['mean']
    for i, r in enumerate(h.itertuples()):
        ax.errorbar(r.default_mean, i + 0.16, xerr=r.default_sd, fmt='o', ms=4, mfc='white', mec=C['blue'], ecolor=C['blue'], elinewidth=0.8, capsize=2, zorder=3)
        ax.errorbar(r.tuned_mean, i - 0.16, xerr=r.tuned_sd, fmt='o', ms=4, color=C['blue'], ecolor=C['blue'], elinewidth=0.8, capsize=2, zorder=3)
    ax.axvline(e4, color=C['red'], lw=1.0, ls='--', zorder=2)
    hgrid(ax); ax.set_ylim(-0.6, len(names) - 0.4); ax.set_xlabel('RMSLE')
    title(ax, 'cd'[k], f'{name}, equal budget')
    if k == 0:
        ax.set_yticks(range(len(names)), names[::-1]); ax.tick_params(axis='y', length=0)
    else:
        ax.tick_params(axis='y', length=0, labelleft=False)
handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in fam_col.values()]
fig.legend(handles, fam_col.keys(), ncol=6, loc='center', columnspacing=1.0, handlelength=1.4, bbox_to_anchor=(0.5, 0.366), fontsize=8)
fig.legend([plt.Line2D([], [], marker='o', ls='', mfc='white', mec=C['blue'], ms=4), plt.Line2D([], [], marker='o', ls='', color=C['blue'], ms=4),
            plt.Line2D([], [], color=C['red'], ls='--', lw=1.0)],
           ['Original configuration', 'Selected before the origin', 'E4, original L'],
           ncol=3, loc='center', columnspacing=1.4, bbox_to_anchor=(0.5, 0.018), fontsize=8)
save(fig, 'Fig2_single_model_benchmark_r1')
