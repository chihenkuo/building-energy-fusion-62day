"""T1-C addendum, retrospective (BDG2 2017 and COFACTOR 2021; outcomes already seen, post hoc).

(1) Guarded rules E4g and E5g exactly as registered in CHANGES.md and as written by the sealed T1-A runners:
    cap_i = log1p(2 * largest hourly value of the last 8,760 h before the origin); streams without any observation
    in that period have no cap; every member forecast is limited to the cap (W to 2 * max in native units).
(2) Characterisation of forecasts above the cap: for every expert, the number of streams with at least one forecast
    hour above the cap, the first such hour, and the largest ratio of the forecast to the largest historical value.
Sealed log-space forecasts come from the October inventory; S, C and T are recovered from the sealed fusions (not
clipped at zero here, so that the fusion algebra is exact; negative recovered values are set to zero only when a
single expert is transformed to native units, as in score_towt_retro.py).  No model is fitted.
"""
import io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]
ROOT = R / 'independent_validation_design_20261010'
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import prediction_barrier_v2 as barrier
import score_kernel_v2 as kernel
import final_score_runner_v2 as runner
from run_towt import panel
OUT = HERE / 'outputs'
datasets = sys.argv[1:] or ['cofactor2021', 'bdg2017']
release_path = ROOT / 'final_evaluation_release_v1.json'
release = json.loads(release_path.read_bytes()); specs = runner.bound_sources(release)
inv = {}
for scen, name in [('observed', 'primary_inventory.json'), ('proxy', 'proxy_inventory.json')]:
    for x in json.loads((ROOT / 'final_evaluation_inventory_v1' / name).read_bytes())['forecasts']:
        inv[(scen, x['dataset'], x['origin'], x['model'])] = x['prediction']
FOLDER = {'observed': 'observed_weather', 'proxy': 'past_weather_proxy'}
rows = []; diag = []
for w in sorted(release['windows'], key=lambda w: (w['dataset'], w['origin'])):
    ds, origin = w['dataset'], w['origin']
    if ds not in datasets:
        continue
    ledger = pd.read_parquet(io.BytesIO(barrier.blob(w['ledger'], release_path.parent)))
    truth, _ = runner.load_truth(specs[ds], ledger, dataset=ds, origin=origin, audit=[])
    meta = kernel.validate_grid(ledger, ds, origin)
    native = kernel.align(truth, meta, 'target_native'); obs = ~np.isnan(native); y = native[obs]
    ylog = kernel.primary_transform(y, ds)
    sel = meta.loc[obs, ['building_id', 'meter', 'site_id']].reset_index(drop=True)
    hour = ((meta.timestamp - pd.Timestamp(origin)) / pd.Timedelta(hours=1)).to_numpy()
    for scen in ['observed', 'proxy']:
        P = {}
        for m in ['direct_lgb127', 'half_lgb_weekly', 'equal3_chronos', 'equal4']:
            rec = inv[(scen, ds, origin, m)]
            P[m] = kernel.align(pd.read_parquet(io.BytesIO(barrier.blob(rec, Path(rec['path']).parent))), meta, 'prediction_log')
        L = P['direct_lgb127']; S = 2 * P['half_lgb_weekly'] - L
        C = np.maximum(3 * P['equal3_chronos'] - L - S, 0); T = np.maximum(4 * P['equal4'] - 3 * P['equal3_chronos'], 0)
        pan = panel(ds, origin, FOLDER[scen]); mp = pd.read_parquet(pan / 'future_mapping.parquet')
        past = np.load(pan / 'past_log.npy', mmap_mode='r'); mask = np.load(pan / 'past_mask.npy', mmap_mode='r')
        recent = np.where(mask[:, -8760:], past[:, -8760:], -np.inf).max(axis=1)              # as in the sealed runners
        cap_stream = np.where(np.isfinite(recent), np.log1p(2 * np.expm1(np.maximum(recent, 0))), np.inf)
        order = pd.Series(np.arange(len(mp)), index=mp.original_row_id.to_numpy()).loc[meta.original_row_id.to_numpy()].to_numpy()
        series = mp.series_index.to_numpy()[order]; cap = cap_stream[series]; hmax = np.expm1(np.maximum(recent, 0))[series]
        Wa = np.load(HERE / 'forecasts' / ds / origin / f'{FOLDER[scen]}_W.npy')
        wrow = Wa[series, mp.horizon_hour.to_numpy()[order]]
        nl = np.expm1(L); W = np.where(np.isfinite(wrow), wrow, nl)
        g = lambda q: np.minimum(q, cap)
        E4g = (g(L) + g(S) + g(C) + g(T)) / 4
        E5g = np.log1p((np.expm1(g(L)) + np.expm1(g(S)) + np.expm1(g(C)) + np.expm1(g(T)) + np.minimum(W, np.expm1(cap))) / 5)
        E4 = P['equal4']; E5n = np.log1p((nl + np.expm1(S) + np.expm1(C) + np.expm1(T) + W) / 5)
        for name, plog in {'E4': E4, 'E4g': E4g, 'E5n': E5n, 'E5g': E5g}.items():
            yh = np.clip(np.expm1(plog[obs]), 0, None); e2 = (np.log1p(yh) - ylog) ** 2
            t = sel.copy(); t['n'] = 1; t['sse'] = e2; t['y'] = y; t['yhat'] = yh; t['res'] = y - yh; t['res2'] = (y - yh) ** 2
            s = t.groupby(['building_id', 'meter', 'site_id'], as_index=False)[['n', 'sse', 'y', 'yhat', 'res', 'res2']].sum()
            rows.append(s.assign(scenario=scen, dataset=ds, origin=origin, model=name))
        # forecasts above the cap, per stream and expert (all forecast hours, observed or not)
        keys = meta[['building_id', 'meter', 'site_id']].reset_index(drop=True)
        for name, q in {'L': L, 'S': S, 'C': C, 'T': T, 'W': np.log1p(np.clip(W, 0, None))}.items():
            over = q > cap
            if not over.any():
                continue
            d = keys[over].copy(); d['hour'] = hour[over]; d['ratio'] = np.expm1(q[over]) / np.maximum(hmax[over], 1e-9)
            d['forecast_log'] = q[over]; d['hist_max'] = hmax[over]       # native history maximum of the stream (0 = no positive reading in 8,760 h)
            a = d.groupby(['building_id', 'meter', 'site_id'], as_index=False).agg(hours_above=('hour', 'size'), first_hour=('hour', 'min'), max_ratio=('ratio', 'max'),
                                                                                   max_forecast_log=('forecast_log', 'max'), hist_max=('hist_max', 'first'))
            diag.append(a.assign(scenario=scen, dataset=ds, origin=origin, expert=name))
        print(scen, ds, origin, {k: round(float(np.sqrt(((v[obs] - ylog) ** 2).mean())), 4) for k, v in {'E4': E4, 'E4g': E4g, 'E5n': E5n, 'E5g': E5g}.items()},
              'streams without cap', int(np.isinf(cap_stream).sum()), flush=True)
tag = '_'.join(datasets)
pd.concat(rows, ignore_index=True).to_csv(OUT / f'guard_retro_stream_{tag}.csv', index=False)
(pd.concat(diag, ignore_index=True) if diag else pd.DataFrame()).to_csv(OUT / f'guard_retro_above_cap_{tag}.csv', index=False)
print('done')
