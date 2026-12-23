"""Figure 7 of the revised manuscript: error by forecast day and by weather setting, temporal validation.
Source: T1B_scenario/outputs/retro_all_rmsle.csv (unified scoring of the sealed forecasts, three weather settings)."""
from r1style import *
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REV = Path(__file__).resolve().parents[2]
r = pd.read_csv(REV / 'T1B_scenario/outputs/retro_all_rmsle.csv'); r['model'] = r.model.replace({'L+S': '½L+½S'})
DS = [('bdg2017', 'BDG2 2017'), ('cofactor2021', 'COFACTOR 2021')]
fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 128 * MM), gridspec_kw=dict(height_ratios=[1, 1.1]))
order = ['L', '½L+½S', 'E3', 'E4', 'H4', 'L4', 'HA14']
for k, (ds, name) in enumerate(DS):
    ax = axes[0, k]; o = r[(r.dataset == ds) & (r.scenario == 'observed')].set_index('model')
    for m in ['L', 'E4', 'H4', 'L4', 'HA14']:
        ax.plot(range(3), o.loc[m, ['d1_7', 'd8_28', 'd29_62']].astype(float), marker=MARK[m], color=COLOR[m], ms=4.5, lw=1.1)
    ax.set_xticks(range(3), ['1–7', '8–28', '29–62']); ax.set_xlabel('Forecast day'); hgrid(ax, 'y'); title(ax, 'ab'[k], f'{name}, observed weather')
    ax = axes[1, k]; y = np.arange(len(order))
    p = r[r.dataset == ds].pivot(index='model', columns='scenario', values='four_origin').loc[order]
    ax.hlines(y, p.min(axis=1), p.max(axis=1), color='#999999', lw=1.0)
    for s, mk, fc in [('observed', 'o', 'k'), ('exante', 's', C['green']), ('proxy', '^', 'white')]:
        ax.scatter(p[s], y, marker=mk, s=24, facecolor=fc, edgecolor='k', lw=0.8, zorder=3)
    ax.set_yticks(y, order if k == 0 else []); ax.invert_yaxis(); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('RMSLE, mean of four origins'); hgrid(ax); title(ax, 'cd'[k], f'{name}, weather settings')
axes[0, 0].set_ylabel('RMSLE, mean of four origins')
fig.tight_layout(h_pad=3.2, w_pad=1.5)
fig.subplots_adjust(bottom=0.135)
mid = axes[0, 0].get_position().y0 - 0.098
fig.legend([Line2D([], [], marker=MARK[m], color=COLOR[m], ms=4.5, lw=1.1) for m in ['L', 'E4', 'H4', 'L4', 'HA14']], ['L', 'E4', 'H4', 'L4', 'HA14'],
           ncol=5, loc='center', bbox_to_anchor=(0.53, mid))
fig.legend([Line2D([], [], marker='o', ls='', color='k', ms=5), Line2D([], [], marker='s', ls='', mfc=C['green'], mec='k', ms=5),
            Line2D([], [], marker='^', ls='', mfc='white', mec='k', ms=5)], ['Observed weather', 'Ex-ante weather', 'Proxy weather'],
           ncol=3, loc='center', bbox_to_anchor=(0.53, 0.02))
save(fig, 'Fig7_horizon_weather_r1')
