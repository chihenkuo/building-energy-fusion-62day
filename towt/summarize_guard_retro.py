"""Summary of score_guard_retro.py (retrospective, post hoc): guarded rules and forecasts above the cap.

Reads outputs/guard_retro_stream_*.csv and outputs/guard_retro_above_cap_*.csv; writes outputs/guard_retro_summary.txt,
guard_retro_rmsle.csv, guard_retro_energy.csv and guard_retro_above_cap_counts.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; O = HERE / 'outputs'
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 400)
s = pd.concat([pd.read_csv(p) for p in sorted(O.glob('guard_retro_stream_*.csv'))], ignore_index=True)
ORDER = ['E4', 'E4g', 'E5n', 'E5g']; lines = []


def show(title, frame):
    lines.append(f'=== {title} ===\n{frame.to_string()}\n')


r = s.groupby(['scenario', 'dataset', 'model', 'origin'])[['n', 'sse']].sum(); r = np.sqrt(r.sse / r.n)
four = r.groupby(['scenario', 'dataset', 'model']).mean().unstack('model')[ORDER]
jan = r[r.index.get_level_values('origin').str.endswith('01-01')].groupby(['scenario', 'dataset', 'model']).mean().unstack('model')[ORDER]
show('RMSLE, equal-origin mean', four.round(4)); show('RMSLE, January origin', jan.round(4))
pd.concat([four.add_suffix('_four'), jan.add_suffix('_january')], axis=1).to_csv(O / 'guard_retro_rmsle.csv')
s['group'] = np.where(s.dataset == 'bdg2017', 'BDG2 ' + s.meter.map({0: 'electricity', 1: 'chilled water', 2: 'steam', 3: 'hot water'}), 'COFACTOR')
agg = s.groupby(['scenario', 'group', 'model', 'origin'])[['y', 'yhat']].sum(); agg['bias'] = 100 * (agg.yhat / agg.y - 1)
bias = agg.bias.groupby(['scenario', 'group', 'model']).mean().unstack('model')[ORDER]
absb = agg.bias.abs().groupby(['scenario', 'group', 'model']).mean().unstack('model')[ORDER]
fmt = lambda v: f'{v:.1f}' if abs(v) < 1e4 else f'{v:.2e}'
show('Portfolio energy bias % (mean of four origins; negative = under-forecast)', bias.map(fmt))
show('Mean over origins of the absolute portfolio bias %', absb.map(fmt))
s['ybar'] = s.y / s.n; ok = (s.n >= 168) & (s.ybar > 0)
s['cv'] = np.where(ok, 100 * np.sqrt(s.res2 / s.n) / s.ybar, np.nan); s['nmbe'] = np.where(ok, 100 * s.res / (s.n * s.ybar), np.nan)
s['g14'] = (s.cv <= 30) & (s.nmbe.abs() <= 10); s['within10'] = s.nmbe.abs() <= 10
st = s[ok].groupby(['scenario', 'group', 'model', 'origin']).agg(g14=('g14', 'mean'), within10=('within10', 'mean'), nmbe_median=('nmbe', 'median'), cv_median=('cv', 'median'))
st[['g14', 'within10']] *= 100
energy = pd.concat([bias.stack().rename('bias'), absb.stack().rename('abs_bias'), st.groupby(['scenario', 'group', 'model']).mean()], axis=1)
energy.to_csv(O / 'guard_retro_energy.csv')
for col, title in [('within10', 'Share of streams with |NMBE| <= 10 %'), ('g14', 'Share of streams inside the Guideline 14 hourly limits %'), ('nmbe_median', 'Median stream NMBE %')]:
    show(title + ' (mean of four origins)', st[col].groupby(['scenario', 'group', 'model']).mean().unstack('model')[ORDER].round(1))
# ---- forecasts above the cap ----
files = [p for p in sorted(O.glob('guard_retro_above_cap_*.csv')) if p.stat().st_size > 5]
if files:
    a = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    a['meter_type'] = np.where(a.dataset == 'bdg2017', a.meter.map({0: 'electricity', 1: 'chilled water', 2: 'steam', 3: 'hot water'}), 'COFACTOR')
    a['first_day'] = a.first_hour // 24 + 1
    counts = a.groupby(['scenario', 'dataset', 'origin', 'expert']).agg(streams=('building_id', 'size'), hours=('hours_above', 'sum'),
                                                                         median_first_day=('first_day', 'median'), median_ratio=('max_ratio', 'median'),
                                                                         max_ratio=('max_ratio', 'max'), ratio_over_10=('max_ratio', lambda v: int((v > 10).sum())),
                                                                         ratio_over_1000=('max_ratio', lambda v: int((v > 1000).sum())))
    counts.to_csv(O / 'guard_retro_above_cap_counts.csv')
    show('Streams with at least one forecast hour above the cap (twice the largest hourly value of the last 8,760 h)', counts)
    by_type = a[a.scenario == 'observed'].groupby(['dataset', 'expert', 'meter_type']).agg(stream_origins=('building_id', 'size'), median_first_day=('first_day', 'median'),
                                                                                         ratio_over_10=('max_ratio', lambda v: int((v > 10).sum())))
    show('Observed weather, by expert and meter type (stream-origins)', by_type)
    if 'hist_max' in a:
        # two different situations: a stream without any positive reading in the last 8,760 h has a cap of zero, so any
        # positive forecast is "above the cap"; for the other streams the ratio to the historical maximum is meaningful
        a['zero_history'] = a.hist_max <= 0
        a['max_forecast_native'] = np.expm1(a.max_forecast_log.clip(upper=700))
        a['true_ratio'] = np.where(a.zero_history, np.nan, a.max_forecast_native / a.hist_max.where(a.hist_max > 0))
        cls = a.groupby(['scenario', 'dataset', 'expert']).agg(
            stream_origins=('building_id', 'size'), zero_history=('zero_history', 'sum'),
            positive_history=('zero_history', lambda v: int((~v).sum())),
            ratio_2_to_10=('true_ratio', lambda v: int(((v > 2) & (v <= 10)).sum())),
            ratio_10_to_1000=('true_ratio', lambda v: int(((v > 10) & (v <= 1000)).sum())),
            ratio_over_1000=('true_ratio', lambda v: int((v > 1000).sum())),
            largest_ratio=('true_ratio', 'max'), largest_forecast_log=('max_forecast_log', 'max'))
        cls.to_csv(O / 'guard_retro_above_cap_classes.csv')
        show('Forecasts above the cap by expert: streams without positive history against streams with positive history (stream-origins)', cls)
        ex = a[(~a.zero_history) & (a.true_ratio > 1000)].sort_values('true_ratio', ascending=False)
        show('Streams with positive history and a forecast above 1,000 times the historical maximum',
             ex[['scenario', 'dataset', 'origin', 'expert', 'building_id', 'meter', 'site_id', 'hours_above', 'first_hour', 'hist_max', 'max_forecast_log', 'true_ratio']].head(40))
        z = a[a.zero_history & (a.scenario == 'observed')].groupby(['dataset', 'expert']).agg(stream_origins=('building_id', 'size'),
                                                                                           median_max_forecast=('max_forecast_native', 'median'),
                                                                                           largest_max_forecast=('max_forecast_native', 'max'))
        show('Streams without positive history (observed weather): size of the forecasts', z)
(O / 'guard_retro_summary.txt').write_text('\n'.join(lines), encoding='utf8'); print('\n'.join(lines))
