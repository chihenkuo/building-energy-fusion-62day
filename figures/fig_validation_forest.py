"""Forest plot of the paired contrasts against LightGBM in the five validation data sets and the three weather
settings (revised manuscript).  Sources, read as they are:

  temporal validation (retrospective)  T1B_scenario/outputs/retro_all_family9.csv      (summarize_retro_all.py)
  prospective validation               T1A_unseen/scores/T1A_contrasts.csv              (summarize_t1a.py, after scoring)

Both use the nine-contrast family of the sealed protocol (Bonferroni over nine).  A data set or setting whose file
or rows do not exist yet is left out, and the figure says so in its console output.  Output:
Fig_validation_forest.{pdf,png,svg,tif} in this folder and Fig_validation_forest_data.csv.
"""
from pathlib import Path
import pandas as pd
from r1style import WIDTH
from figstyle import *
from r1style import *

HERE = Path(__file__).resolve().parent

REV = HERE.parents[1]
PANELS = [('L+S vs L', r'$\frac{1}{2}$L+$\frac{1}{2}$S vs. L'), ('E3 vs L', 'E3 vs. L'), ('E4 vs L', 'E4 vs. L'), ('L4 vs L', 'L4 vs. L'), ('HA14 vs L', 'HA14 vs. L')]
SETS = [('bdg2017', 'BDG2 2017\n(temporal)'), ('cofactor2021', 'COFACTOR 2021\n(temporal)'), ('C22', 'COFACTOR 2022\n(prospective)'),
        ('OSL', 'Oslo schools 2022\n(prospective)'), ('BNC', 'BDG2 outside GEPIII\n(prospective)')]
WEATHER = [('observed', 'Observed weather', C['black'], 'o'), ('exante', 'Ex-ante weather', C['green'], 's'), ('proxy', 'Proxy weather', C['orange'], '^')]

frames = []
p = REV / 'T1B_scenario/outputs/retro_all_family9.csv'
if p.exists():
    frames.append(pd.read_csv(p)[['dataset', 'weather', 'contrast', 'gain_pct', 'lo', 'hi']])
p = REV / 'T1A_unseen/scores/T1A_contrasts.csv'
if p.exists():
    t = pd.read_csv(p)
    primary = ((t.code == 'C22') & (t.endpoint == 'January')) | ((t.code != 'C22') & (t.endpoint == 'four-origin'))
    t = t[primary & t.cluster.isin(['building_id', 'site_id'])].copy()
    t['weather'] = t.weather.map({'observed_weather': 'observed', 'exante_weather': 'exante', 'past_weather_proxy': 'proxy'})
    frames.append(t.rename(columns={'code': 'dataset'})[['dataset', 'weather', 'contrast', 'gain_pct', 'lo', 'hi']])
if not frames:
    raise SystemExit('no contrast file exists yet')
d = pd.concat(frames, ignore_index=True)
d = d[d.contrast.isin([c for c, _ in PANELS])]
d.to_csv(HERE / 'Fig_validation_forest_data.csv', index=False)
present = [s for s in SETS if s[0] in set(d.dataset)]
print('data sets in the figure:', [s[0] for s in present], '| settings:', sorted(set(d.weather)))

HEIGHT = 27 + 14 * len(present)                      # mm
fig, axes = plt.subplots(1, len(PANELS), figsize=(WIDTH, HEIGHT * MM), sharey=True, sharex=True)
off = {'observed': 0.24, 'exante': 0.0, 'proxy': -0.24}
for ax, (contrast, title) in zip(axes, PANELS):
    for i, (code, _) in enumerate(present):
        y0 = len(present) - 1 - i
        for key, _, col, mark in WEATHER:
            r = d[(d.dataset == code) & (d.weather == key) & (d.contrast == contrast)]
            if len(r) != 1:
                continue
            r = r.iloc[0]
            ax.plot([r.lo, r.hi], [y0 + off[key]] * 2, color=col, lw=1.0, solid_capstyle='butt', zorder=2)
            ax.plot(r.gain_pct, y0 + off[key], mark, color=col, ms=3.6, zorder=3)
    ax.axvline(0, color='#555555', lw=0.6, ls='--', zorder=1)
    hgrid(ax, 'x')
    ax.set_title(title, loc='center', fontsize=8, fontweight='bold')
    
    ax.tick_params(labelsize=8)
    ax.set_ylim(-0.6, len(present) - 0.4); ax.set_xlim(-27, 55); ax.set_xticks([-25, 0, 25, 50])
axes[0].set_yticks(range(len(present)))
axes[0].set_yticklabels([name for _, name in reversed(present)], fontsize=8)
handles = [plt.Line2D([], [], color=col, marker=mark, ms=3.6, lw=1.0, label=name) for key, name, col, mark in WEATHER if key in set(d.weather)]
fig.text(0.60, 9.2 / HEIGHT, 'RMSLE gain over L (%)', ha='center', fontsize=8)
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.58, 0.0))
fig.subplots_adjust(left=0.215, right=0.985, top=1 - 6 / HEIGHT, bottom=18 / HEIGHT, wspace=0.12)
save(fig, 'Fig_validation_forest')
