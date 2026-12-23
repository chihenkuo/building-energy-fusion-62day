"""Retrospective scoring of BDG2 2017 and COFACTOR 2021 under the three weather settings, all rules, one file per
data set (outcomes already seen: every number from this script is retrospective / post hoc).

It supersedes score_exante_retro.py (RMSLE only) and score_towt_retro.py / score_guard_retro.py (two settings only):
the same forecasts and definitions, but every model is written with both the squared log error and the native-unit
sums, so that RMSLE, energy bias, NMBE and CV(RMSE) come from one table.

observed / proxy : sealed October forecasts; S, C, T recovered from the sealed fusions.
exante           : saved-model forecasts of L and H under scenario X (predict_cpu.py), TOWT under X and, when they
                   exist, Chronos-2 and TimesFM 3.0 under X (forecasts/<dataset>/<origin>/exante_weather_<family>.parquet).
Rules: L, H, S, L+S, C, T, E3, E4, L4, H4, HA14 (log space); W, E3w, E4n, E5n (native units); E4g, E5g (guarded).
No model is fitted here.
"""
import io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; ROOT = R / 'independent_validation_design_20261010'
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE.parent / 'T1C_towt'))
import prediction_barrier_v2 as barrier
import score_kernel_v2 as kernel
import final_score_runner_v2 as runner
from run_towt import panel
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
datasets = sys.argv[1:] or ['cofactor2021', 'bdg2017']
release_path = ROOT / 'final_evaluation_release_v1.json'
release = json.loads(release_path.read_bytes()); specs = runner.bound_sources(release); inv = {}
for scen, name in [('observed', 'primary_inventory.json'), ('proxy', 'proxy_inventory.json')]:
    for x in json.loads((ROOT / 'final_evaluation_inventory_v1' / name).read_bytes())['forecasts']:
        inv[(scen, x['dataset'], x['origin'], x['model'])] = x['prediction']
FOLDER = {'observed': 'observed_weather', 'proxy': 'past_weather_proxy', 'exante': 'exante_weather'}
for ds in datasets:
    rows = []; status = []
    for w in sorted(release['windows'], key=lambda w: (w['dataset'], w['origin'])):
        if w['dataset'] != ds:
            continue
        origin = w['origin']
        ledger = pd.read_parquet(io.BytesIO(barrier.blob(w['ledger'], release_path.parent)))
        truth, _ = runner.load_truth(specs[ds], ledger, dataset=ds, origin=origin, audit=[])
        meta = kernel.validate_grid(ledger, ds, origin); native = kernel.align(truth, meta, 'target_native'); obs = ~np.isnan(native)
        y = native[obs]; ylog = kernel.primary_transform(y, ds); sel = meta.loc[obs, ['building_id', 'meter', 'site_id']].reset_index(drop=True)
        hour = ((meta.timestamp - pd.Timestamp(origin)) / pd.Timedelta(hours=1)).to_numpy(); ha = 0.25 + 0.375 * np.minimum(1.0, hour / 336.0)
        band = np.where(hour[obs] < 168, 'd1_7', np.where(hour[obs] < 672, 'd8_28', 'd29_62'))
        pan = panel(ds, origin, 'observed_weather'); mp = pd.read_parquet(pan / 'future_mapping.parquet'); cat = pd.read_parquet(pan / 'catalog.parquet')
        order = pd.Series(np.arange(len(mp)), index=mp.original_row_id.to_numpy()).loc[meta.original_row_id.to_numpy()].to_numpy()
        series = mp.series_index.to_numpy()[order]; hh = mp.horizon_hour.to_numpy()[order]
        elig = cat.set_index('series_index').sequence_eligible.loc[series].to_numpy()
        past = np.load(pan / 'past_log.npy', mmap_mode='r'); mask = np.load(pan / 'past_mask.npy', mmap_mode='r')
        recent = np.where(mask[:, -8760:], past[:, -8760:], -np.inf).max(axis=1)                  # as in the sealed runners
        cap = np.where(np.isfinite(recent), np.log1p(2 * np.expm1(np.maximum(recent, 0))), np.inf)[series]
        S_obs = None
        for scen in ['observed', 'proxy', 'exante']:
            if scen != 'exante':
                P = {m: kernel.align(pd.read_parquet(io.BytesIO(barrier.blob(inv[(scen, ds, origin, m)], Path(inv[(scen, ds, origin, m)]['path']).parent))), meta, 'prediction_log')
                     for m in ['direct_lgb127', 'half_lgb_weekly', 'equal3_chronos', 'equal4', 'ordinary_hurdle', 'half_hurdle_equal4']}
                L = P['direct_lgb127']; S = 2 * P['half_lgb_weekly'] - L; H = P['ordinary_hurdle']
                C = np.maximum(3 * P['equal3_chronos'] - L - S, 0); T = np.maximum(4 * P['equal4'] - 3 * P['equal3_chronos'], 0)
                if scen == 'observed':
                    S_obs = S.copy()
            else:
                f = pd.read_parquet(HERE / 'forecasts' / ds / origin / 'exante_weather_L_H.parquet').set_index('original_row_id').loc[meta.original_row_id.to_numpy()]
                # like with like: the sealed BDG2 2017 forecasts use the single seed 20261009; COFACTOR uses the three-seed mean
                L = f['L_seed20261009'].to_numpy() if ds == 'bdg2017' else f['L'].to_numpy()
                H = (f['H_seed20261009'] if (ds == 'bdg2017' and 'H_seed20261009' in f) else f['H']).to_numpy()
                # S uses history only; in the BDG recipe ineligible streams take the LightGBM forecast of the same weather setting
                S = np.where(elig, S_obs, L) if ds == 'bdg2017' else S_obs.copy()
                C = T = None
                for fam in ['Chronos2', 'TimesFM3']:
                    p = HERE / 'forecasts' / ds / origin / f'exante_weather_{fam}.parquet'
                    if p.exists():
                        v = pd.read_parquet(p).set_index('original_row_id').prediction_log.loc[meta.original_row_id.to_numpy()].to_numpy()
                        C, T = (v, T) if fam == 'Chronos2' else (C, v)
            Wa = np.load(HERE.parent / 'T1C_towt/forecasts' / ds / origin / f'{FOLDER[scen]}_W.npy')[series, hh]
            nl = np.expm1(L); ns = np.expm1(S); W = np.where(np.isfinite(Wa), Wa, nl)
            M = {'L': L, 'H': H, 'S': S, 'L+S': (L + S) / 2, 'W': np.log1p(W), 'E3w': np.log1p((nl + ns + W) / 3)}
            if C is not None and T is not None:
                E4 = (L + S + C + T) / 4; nc = np.expm1(C); nt = np.expm1(T); g = lambda q: np.minimum(q, cap)
                M.update({'C': C, 'T': T, 'E3': (L + S + C) / 3, 'E4': E4, 'L4': 0.5 * L + 0.5 * E4, 'H4': 0.5 * H + 0.5 * E4,
                          'HA14': ha * L + (1 - ha) * (S + C + T) / 3, 'E4n': np.log1p((nl + ns + nc + nt) / 4), 'E5n': np.log1p((nl + ns + nc + nt + W) / 5),
                          'E4g': (g(L) + g(S) + g(C) + g(T)) / 4,
                          'E5g': np.log1p((np.expm1(g(L)) + np.expm1(g(S)) + np.expm1(g(C)) + np.expm1(g(T)) + np.minimum(W, np.expm1(cap))) / 5)})
                if scen != 'exante':            # the recomputed fusions must agree with the sealed ones
                    for a, b in [('E4', 'equal4'), ('H4', 'half_hurdle_equal4')]:
                        status.append(dict(origin=origin, scenario=scen, model=a, max_abs_diff_vs_sealed=float(np.abs(M[a] - P[b]).max())))
            for name, p in M.items():
                yh = np.clip(np.expm1(p[obs]), 0, None); t = sel.copy(); t['band'] = band; t['n'] = 1
                t['sse'] = (np.log1p(yh) - ylog) ** 2; t['y'] = y; t['yhat'] = yh; t['res'] = y - yh; t['res2'] = (y - yh) ** 2
                rows.append(t.groupby(['building_id', 'meter', 'site_id', 'band'], as_index=False)[['n', 'sse', 'y', 'yhat', 'res', 'res2']].sum().assign(scenario=scen, dataset=ds, origin=origin, model=name))
            print(scen, ds, origin, {k: round(float(np.sqrt(((np.log1p(np.clip(np.expm1(v[obs]), 0, None)) - ylog) ** 2).mean())), 4) for k, v in M.items()}, flush=True)
    pd.concat(rows, ignore_index=True).to_csv(OUT / f'retro_all_stream_{ds}.csv', index=False)
    pd.DataFrame(status).to_csv(OUT / f'retro_all_checks_{ds}.csv', index=False)
    print(ds, 'done; largest difference of recomputed E4/H4 from the sealed fusions:', max([s['max_abs_diff_vs_sealed'] for s in status], default=float('nan')), flush=True)
