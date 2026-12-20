"""HA rule: choose the ramp length D on DEVELOPMENT data only (ASHRAE 2016, CU-BEMS 2019, COFACTOR 2020).

Candidate family (declared in CHANGES.md before this script was run):
  f(h) = a(h) * L + (1 - a(h)) * mean(S, C, T),  a(h) = 0.25 + 0.375 * min(1, h / (24 * D)),  h = 0..1487,  D in {7, 14, 28} days.
  h = 0 gives E4 (a = 0.25); h >= 24*D gives L4 (a = 0.625).
Criterion: smallest mean over the three datasets of RMSLE(HA_D) / RMSLE(E4), each RMSLE an equal-origin mean, observed weather.
No file of BDG2 2017, COFACTOR 2021/2022, BDG2 non-competition buildings or the Oslo schools is opened here.
"""
import os, sys, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]; TS = R / 'stage4_time_series'; COF = R / 'external_candidates/cofactor_drammen'
for p in [TS, TS / 'learned_hybrid_v2', TS / 'hybrid_diagnostics_v1']:
    sys.path.insert(0, str(p))
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
DS = [7, 14, 28]
BANDS = {'d1_7': (0, 168), 'd8_28': (168, 672), 'd29_62': (672, 1488)}


def fusions(p, h):
    """p: N x 4 matrix [L, S, C, T] in log space; h: horizon hour."""
    L = p[:, 0]; hist = p[:, 1:].mean(axis=1)
    out = {'L': L, 'S': p[:, 1], 'C': p[:, 2], 'T': p[:, 3], 'L+S': p[:, :2].mean(axis=1), 'E3': p[:, :3].mean(axis=1),
           'E4': p.mean(axis=1), 'L4': 0.625 * L + 0.375 * hist}
    for d in DS:
        a = 0.25 + 0.375 * np.minimum(1.0, h / (24.0 * d))
        out[f'HA{d}'] = a * L + (1 - a) * hist
    np.testing.assert_allclose(out['E4'], 0.25 * L + 0.75 * hist, atol=1e-9)
    return out


def score(dataset, origin, scenario, p, h, y, observed, rows):
    f = fusions(p, h)
    for name, v in f.items():
        e = (v[observed] - y[observed]) ** 2; hh = h[observed]
        r = dict(dataset=dataset, origin=origin, scenario=scenario, model=name, n=int(observed.sum()), rmsle=float(np.sqrt(e.mean())))
        for b, (lo, hi) in BANDS.items():
            m = (hh >= lo) & (hh < hi); r['rmsle_' + b] = float(np.sqrt(e[m].mean()))
        rows.append(r)


rows = []
# ---------- ASHRAE 2016 ("main") and CU-BEMS 2019 ("external"): existing loaders ----------
from run_gate import outer_inputs
import analyse as diag
ORIG = {'main': ['2016-06-01', '2016-07-01', '2016-08-01'], 'external': ['2019-01-01', '2019-04-01', '2019-07-01', '2019-10-01']}
for ds, origins in ORIG.items():
    for origin in origins:
        base, key, mapping, loc, eligible, p, state = outer_inputs(ds, origin)
        y, native, observed, _ = diag.labels(ds, origin, base, key, mapping)
        assert np.isfinite(p).all()
        score('ashrae2016' if ds == 'main' else 'cubems2019', origin, 'observed_weather', np.asarray(p, dtype='float64'),
              mapping.horizon_hour.to_numpy(), y, observed, rows)
        print('SCORED', ds, origin, int(observed.sum()), flush=True)

# ---------- COFACTOR 2020 ----------
sys.path.insert(0, str(COF / 'panel_v1'))
import score_baselines as sb
roster = sorted(json.loads((COF / 'profile_v2/metadata.json').read_text(encoding='utf-8-sig')), key=lambda x: int(x['building_id']))
targets, _ = sb.load_targets(roster)
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
for origin in ['2020-01-01', '2020-04-01', '2020-07-01', '2020-10-01']:
    native = np.asarray(targets[origin], dtype='float64').reshape(-1)          # building-major, 45 x 1488
    observed = np.isfinite(native); y = np.zeros(len(native)); y[observed] = np.log1p(native[observed]).astype('float32').astype('float64')
    for scen in ['observed_weather', 'past_weather_proxy']:
        mapping = pd.read_parquet(COF / f'panel_v1/prepared/{origin}/{scen}/future_mapping.parquet')
        src = {'L': COF / f'tree_v1/runs/{origin}/{scen}_lgb127.parquet', 'S': COF / f'panel_v1/baseline_predictions_v1/{origin}_weekly_mean28d.parquet',
               'C': COF / f'foundation_v1/runs/{origin}_{scen}_Chronos2/predictions.parquet', 'T': COF / f'foundation_v1/runs/{origin}_{scen}_TimesFM3/predictions.parquet'}
        cols = []
        for k in 'LSCT':
            f = pd.read_parquet(src[k]); np.testing.assert_array_equal(f.original_row_id.to_numpy(), mapping.original_row_id.to_numpy())
            cols.append(f.prediction_log.to_numpy(dtype='float64'))
        p = np.column_stack(cols); assert np.isfinite(p).all()
        order = np.lexsort((mapping.horizon_hour.to_numpy(), mapping.series_index.to_numpy()))
        np.testing.assert_array_equal(order, np.arange(len(mapping)))            # building-major order matches the target array
        site = {int(m['building_id']): i for i, m in enumerate(roster)}
        np.testing.assert_array_equal(mapping.building_id.map(site).to_numpy(), np.repeat(np.arange(45), 1488))
        blend = pd.read_parquet(COF / f'foundation_v1/blends/{origin}_{scen}_equal4.parquet')
        np.testing.assert_allclose(blend.prediction_log.to_numpy(), p.mean(axis=1), atol=1e-9)   # replay of the stored E4
        score('cofactor2020', origin, scen, p, mapping.horizon_hour.to_numpy(), y, observed, rows)
        print('SCORED cofactor', origin, scen, int(observed.sum()), flush=True)

t = pd.DataFrame(rows); t.to_csv(OUT / 'ha_dev_scores_by_origin.csv', index=False)
m = t.groupby(['dataset', 'scenario', 'model'])[['rmsle', 'rmsle_d1_7', 'rmsle_d8_28', 'rmsle_d29_62']].mean().reset_index()
m.to_csv(OUT / 'ha_dev_scores_equal_origin.csv', index=False)
obs = m[m.scenario == 'observed_weather'].pivot(index='dataset', columns='model', values='rmsle')
rel = obs[[f'HA{d}' for d in DS] + ['L4']].div(obs['E4'], axis=0)
crit = rel.mean(axis=0)
best = min(DS, key=lambda d: (round(float(crit[f'HA{d}']), 6), -d))
pd.set_option('display.width', 220)
with open(OUT / 'ha_dev_selection.txt', 'w', encoding='utf8') as fh:
    for title, frame in [('Equal-origin RMSLE, observed weather', obs.round(4)), ('Ratio to E4', rel.round(4)),
                         ('Criterion (mean ratio over datasets)', crit.round(4).to_frame('mean_ratio')),
                         ('Horizon bands, observed weather', m[m.scenario == 'observed_weather'].set_index(['dataset', 'model']).loc[
                             pd.IndexSlice[:, ['L', 'E4', 'L4'] + [f'HA{d}' for d in DS]], ['rmsle_d1_7', 'rmsle_d8_28', 'rmsle_d29_62']].round(4)),
                         ('COFACTOR 2020 proxy weather (sensitivity)', m[m.scenario == 'past_weather_proxy'].pivot(index='dataset', columns='model', values='rmsle').round(4))]:
        fh.write(f'=== {title} ===\n{frame.to_string()}\n\n')
    fh.write(f'SELECTED D = {best} days\n')
print(open(OUT / 'ha_dev_selection.txt', encoding='utf8').read())
