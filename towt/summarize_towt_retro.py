"""T1-C retrospective summary: energy read-outs and RMSLE for log-space and native-space fusions."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; O = HERE / 'outputs'
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 400)
s = pd.concat([pd.read_csv(p) for p in sorted(O.glob('towt_retro_stream_*.csv'))], ignore_index=True)
ORDER = ['L', 'E4', 'E4n', 'E5n', 'E3w', 'W']
s['group'] = np.where(s.dataset == 'bdg2017', 'BDG2 ' + s.meter.map({0: 'electricity', 1: 'chilled water', 2: 'steam', 3: 'hot water'}), 'COFACTOR')
lines = []
def show(t, f):
    lines.append(f'=== {t} ===\n{f.to_string()}\n')
r = s.groupby(['scenario', 'dataset', 'model', 'origin'])[['n', 'sse']].sum(); r = np.sqrt(r.sse / r.n)
show('RMSLE, equal-origin mean', r.groupby(['scenario', 'dataset', 'model']).mean().unstack('model')[ORDER].round(4))
show('RMSLE, January origin', r[r.index.get_level_values('origin').str.endswith('01-01')].groupby(['scenario', 'dataset', 'model']).mean().unstack('model')[ORDER].round(4))
agg = s.groupby(['scenario', 'group', 'model', 'origin'])[['y', 'yhat']].sum(); agg['bias'] = 100 * (agg.yhat / agg.y - 1)
bias = agg.bias.groupby(['scenario', 'group', 'model']).mean().unstack('model')[ORDER]
show('Portfolio energy bias % (mean of four origins; negative = under-forecast)', bias.round(1)); bias.to_csv(O / 'towt_retro_bias.csv')
absb = agg.bias.abs().groupby(['scenario', 'group', 'model']).mean().unstack('model')[ORDER]
show('Portfolio energy bias: mean of |bias| % over the four origins (signed means can cancel)', absb.round(1)); absb.to_csv(O / 'towt_retro_absbias.csv')
s['ybar'] = s.y / s.n; ok = (s.n >= 168) & (s.ybar > 0)
s['cv'] = np.where(ok, 100 * np.sqrt(s.res2 / s.n) / s.ybar, np.nan); s['nmbe'] = np.where(ok, 100 * s.res / (s.n * s.ybar), np.nan)
s['g14'] = (s.cv <= 30) & (s.nmbe.abs() <= 10); s['within10'] = s.nmbe.abs() <= 10
st = s[ok].groupby(['scenario', 'group', 'model', 'origin']).agg(g14=('g14', 'mean'), within10=('within10', 'mean'), nmbe_median=('nmbe', 'median'), cv_median=('cv', 'median'))
st[['g14', 'within10']] *= 100
for col, title in [('nmbe_median', 'Median stream NMBE % (positive = under-forecast)'), ('within10', 'Share of streams with |NMBE| <= 10 %'),
                   ('g14', 'Share of streams inside Guideline 14 hourly limits %'), ('cv_median', 'Median CV(RMSE) %')]:
    t = st[col].groupby(['scenario', 'group', 'model']).mean().unstack('model')[ORDER]; show(title + ' (mean of four origins)', t.round(1)); t.to_csv(O / f'towt_retro_{col}.csv')
ds = s[ok].groupby(['scenario', 'dataset', 'model', 'origin']).agg(g14=('g14', 'mean'), within10=('within10', 'mean'), nmbe_median=('nmbe', 'median'), cv_median=('cv', 'median'))
ds[['g14', 'within10']] *= 100
show('Whole data set (mean of four origins)', ds.groupby(['scenario', 'dataset', 'model']).mean().round(1).unstack('model').swaplevel(axis=1).sort_index(axis=1)[ORDER])
tot = s.groupby(['scenario', 'dataset', 'model', 'origin'])[['y', 'yhat']].sum(); tot['bias'] = 100 * (tot.yhat / tot.y - 1)
show('Whole data set energy bias % by origin', tot.bias.unstack('origin').round(1))
(O / 'towt_retro_summary.txt').write_text('\n'.join(lines), encoding='utf8'); print('\n'.join(lines))
