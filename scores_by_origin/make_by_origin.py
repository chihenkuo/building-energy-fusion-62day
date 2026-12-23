"""RMSLE of every method at every origin of the five validation data sets and three weather settings (re-aggregated from the
stored squared errors; no forecast is read)."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REV = HERE.parents[1]; parts = []
for ds in ['bdg2017', 'cofactor2021']:
    parts.append(pd.read_csv(REV / f'T1B_scenario/outputs/retro_all_stream_{ds}.csv', usecols=['n', 'sse', 'scenario', 'dataset', 'origin', 'model']))
p = pd.read_csv(REV / 'T1A_unseen/scores/stream_band_sse.csv', usecols=['n', 'sse', 'code', 'origin', 'weather', 'method']).rename(columns={'code': 'dataset', 'method': 'model'})
p['scenario'] = p.weather.map({'observed_weather': 'observed', 'exante_weather': 'exante', 'past_weather_proxy': 'proxy'}); parts.append(p.drop(columns='weather'))
g = pd.concat(parts).groupby(['dataset', 'scenario', 'origin', 'model'])[['n', 'sse']].sum().reset_index()
g['rmsle'] = np.sqrt(g.sse / g.n); g = g.rename(columns={'n': 'scored_hours'}).drop(columns='sse')
g.to_csv(HERE / 'rmsle_by_origin.csv', index=False, float_format='%.6f')
print(len(g), g.groupby('dataset').origin.nunique().to_dict(), sorted(g.model.unique()))
t = pd.read_csv(REV / 'T1A_unseen/scores/T1A_rmsle.csv'); w = {'observed_weather': 'observed', 'exante_weather': 'exante', 'past_weather_proxy': 'proxy'}; worst = 0
for r in t.itertuples():
    q = g[(g.dataset == r.code) & (g.scenario == w[r.weather])]
    for m in ['L', 'S', 'C', 'T', 'E4', 'L4', 'HA14', 'W', 'E5n']:
        v = q[q.model == m]; v = v[v.origin.str.contains('-01-01')] if r.endpoint == 'January' else v
        if m in t.columns and len(v): worst = max(worst, abs(v.rmsle.mean() - getattr(r, m)))
print('largest difference from the scored summary', worst)
