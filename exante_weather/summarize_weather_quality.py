"""T1-B: quality of the weather input of each setting (air temperature, mean absolute error against the station record
of the forecast window).  Reads outputs/weather_quality_all.csv and outputs/scenario_sources_all.csv (written by
exante.py).  Sites that keep the 28-day proxy in the ex-ante setting are excluded from both columns, so the two
settings are compared on the same sites and hours.  Weighted by hours (n).  Weather only; no energy value is read.
"""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / 'outputs'
q = pd.read_csv(OUT / 'weather_quality_all.csv'); s = pd.read_csv(OUT / 'scenario_sources_all.csv')
t = s[s['var'] == 't'][['dataset', 'origin', 'site_index', 'site', 'source']].drop_duplicates()
t['has_forecast'] = ~t.source.str.startswith('28-day proxy')
per_site = t.groupby(['dataset', 'origin', 'site'], as_index=False).has_forecast.max()
m = q.merge(per_site, on=['dataset', 'origin', 'site'], how='left', validate='many_to_one')
assert m.has_forecast.notna().all()
cov = per_site.groupby('dataset').agg(site_origins=('has_forecast', 'size'), with_forecast=('has_forecast', 'sum')).reset_index()
sites = per_site.groupby('dataset').apply(lambda g: pd.Series({'sites': g.site.nunique(), 'sites_with_forecast': g[g.has_forecast].site.nunique()}), include_groups=False).reset_index()
m = m[m.has_forecast].copy(); m['abs_sum'] = m.mae * m.n; m['bias_sum'] = m.bias * m.n
g = m.groupby(['dataset', 'scenario', 'band'], as_index=False)[['abs_sum', 'bias_sum', 'n']].sum()
g['mae'] = g.abs_sum / g.n; g['bias'] = g.bias_sum / g.n
g = g.merge(sites, on='dataset')
g[['dataset', 'scenario', 'band', 'mae', 'bias', 'n', 'sites', 'sites_with_forecast']].to_csv(OUT / 'weather_quality_summary.csv', index=False)
order = ['d1_7', 'd8_14', 'd15_28', 'd29_62']
with pd.option_context('display.width', 200, 'display.float_format', '{:.2f}'.format):
    print(g.pivot_table(index=['dataset', 'scenario'], columns='band', values='mae')[order].to_string())
    print(sites.to_string(index=False)); print(cov.to_string(index=False))
