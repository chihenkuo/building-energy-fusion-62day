"""Post hoc check: can the choice between the tree-weighted rule L4 and the equal-weight rule E4 be made before the
origin?  Diagnostic = RMSLE of the weekly profile S divided by the RMSLE of LightGBM (L), (a) in the scored window itself
(descriptive) and (b) in the previous window of the same portfolio (known at the origin; April, July and October only).
No forecast is changed and nothing is selected here; stored squared errors are only re-aggregated.
Outputs: outputs/by_window.csv, outputs/summary.txt, outputs/g14_bdg2017.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; REV = HERE.parent; OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
KEEP = ['L', 'S', 'E4', 'L4', 'HA14']
parts = []
for ds in ['bdg2017', 'cofactor2021']:
    t = pd.read_csv(REV / f'T1B_scenario/outputs/retro_all_stream_{ds}.csv', usecols=['n', 'sse', 'scenario', 'dataset', 'origin', 'model'])
    parts.append(t[t.model.isin(KEEP)])
p = pd.read_csv(REV / 'T1A_unseen/scores/stream_band_sse.csv', usecols=['n', 'sse', 'code', 'origin', 'weather', 'method']).rename(columns={'code': 'dataset', 'method': 'model'})
p['scenario'] = p.weather.map({'observed_weather': 'observed', 'exante_weather': 'exante', 'past_weather_proxy': 'proxy'})
parts.append(p[p.model.isin(KEEP)][['n', 'sse', 'scenario', 'dataset', 'origin', 'model']])
a = pd.concat(parts); g = a.groupby(['scenario', 'dataset', 'origin', 'model'])[['n', 'sse']].sum()
r = np.sqrt(g.sse / g.n).unstack('model').reset_index()
r['ratio_S_L'] = r.S / r.L; r['E4_gain_over_L4'] = 100 * (1 - r.E4 / r.L4)
r['prev_ratio'] = r.groupby(['scenario', 'dataset']).ratio_S_L.shift(1)
r.to_csv(OUT / 'by_window.csv', index=False)
lines = [r.round(3).to_string()]
for scen, q in r.groupby('scenario'):
    for col in ['ratio_S_L', 'prev_ratio']:
        z = q.dropna(subset=[col]); choose = np.where(z[col] < 1, z.E4, z.L4)
        lines.append(f'{scen:9s} {col:10s} windows {len(z):2d} | E4 better than L4 when ratio<1: {int(((z[col] < 1) & (z.E4 < z.L4)).sum())}/{int((z[col] < 1).sum())}, '
                     f'L4 better when ratio>=1: {int(((z[col] >= 1) & (z.L4 < z.E4)).sum())}/{int((z[col] >= 1).sum())} | mean gain over L (%): '
                     f'rule {100 * (1 - choose / z.L).mean():.1f}, E4 {100 * (1 - z.E4 / z.L).mean():.1f}, L4 {100 * (1 - z.L4 / z.L).mean():.1f}, HA14 {100 * (1 - z.HA14 / z.L).mean():.1f} | '
                     f'windows with a gain over L: E4 {int((z.E4 < z.L).sum())}, L4 {int((z.L4 < z.L).sum())}, HA14 {int((z.HA14 < z.L).sum())}; '
                     f'smallest gain E4 {100 * (1 - z.E4 / z.L).min():.1f}, L4 {100 * (1 - z.L4 / z.L).min():.1f}, HA14 {100 * (1 - z.HA14 / z.L).min():.1f}')
(OUT / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8'); print('\n'.join(lines))

b = pd.read_csv(REV / 'T1B_scenario/outputs/retro_all_stream_bdg2017.csv')
s = b.groupby(['scenario', 'origin', 'model', 'building_id', 'meter'])[['n', 'y', 'yhat', 'res', 'res2']].sum().reset_index()
s = s[s.y > 0]; mean = s.y / s.n; s['cv'] = 100 * np.sqrt(s.res2 / s.n) / mean; s['nmbe'] = 100 * s.res / s.n / mean
s['g14'] = 100.0 * ((s.cv <= 30) & (s.nmbe.abs() <= 10))
o = s.groupby(['scenario', 'model', 'origin']).g14.mean().groupby(['scenario', 'model']).mean().unstack('scenario')
o.to_csv(OUT / 'g14_bdg2017.csv'); print(o.round(1).to_string())
