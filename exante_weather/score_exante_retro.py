"""T1-B retrospective scoring (BDG2 2017, COFACTOR 2021; outcomes already seen): three weather settings side by side.

observed / proxy: sealed October forecasts (S, C, T recovered exactly from the sealed fusions).
exante: saved-model forecasts under scenario X (predict_cpu.py), TOWT under X, and, when they exist, Chronos-2 and
TimesFM 3.0 under X (`forecasts/<dataset>/<origin>/exante_weather_<family>.parquet`). No model is fitted here.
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
rows = []
for w in sorted(release['windows'], key=lambda w: (w['dataset'], w['origin'])):
    ds, origin = w['dataset'], w['origin']
    if ds not in datasets:
        continue
    ledger = pd.read_parquet(io.BytesIO(barrier.blob(w['ledger'], release_path.parent)))
    truth, _ = runner.load_truth(specs[ds], ledger, dataset=ds, origin=origin, audit=[])
    meta = kernel.validate_grid(ledger, ds, origin); native = kernel.align(truth, meta, 'target_native'); obs = ~np.isnan(native)
    ylog = kernel.primary_transform(native[obs], ds); sel = meta.loc[obs, ['building_id', 'meter', 'site_id']].reset_index(drop=True)
    el = ((meta.timestamp.to_numpy()[obs] - np.datetime64(origin)) / np.timedelta64(1, 'h')); band = np.where(el < 168, 'd1_7', np.where(el < 672, 'd8_28', 'd29_62'))
    hour = ((meta.timestamp - pd.Timestamp(origin)) / pd.Timedelta(hours=1)).to_numpy(); ha = 0.25 + 0.375 * np.minimum(1.0, hour / 336.0)
    pan = panel(ds, origin, 'observed_weather'); mp = pd.read_parquet(pan / 'future_mapping.parquet'); cat = pd.read_parquet(pan / 'catalog.parquet')
    elig = pd.Series(cat.set_index('series_index').sequence_eligible.loc[mp.series_index].to_numpy(), index=mp.original_row_id.to_numpy()).loc[meta.original_row_id.to_numpy()].to_numpy()
    def towt(folder, L):
        Wa = np.load(HERE.parent / 'T1C_towt/forecasts' / ds / origin / f'{folder}_W.npy')
        v = pd.Series(Wa[mp.series_index.to_numpy(), mp.horizon_hour.to_numpy()], index=mp.original_row_id.to_numpy()).loc[meta.original_row_id.to_numpy()].to_numpy()
        return np.log1p(np.where(np.isfinite(v), v, np.expm1(L)))
    S_obs = None
    for scen in ['observed', 'proxy', 'exante']:
        M = {}
        if scen != 'exante':
            P = {m: kernel.align(pd.read_parquet(io.BytesIO(barrier.blob(inv[(scen, ds, origin, m)], Path(inv[(scen, ds, origin, m)]['path']).parent))), meta, 'prediction_log')
                 for m in ['direct_lgb127', 'half_lgb_weekly', 'equal3_chronos', 'equal4', 'ordinary_hurdle']}
            L = P['direct_lgb127']; S = 2 * P['half_lgb_weekly'] - L; C = np.maximum(3 * P['equal3_chronos'] - L - S, 0); T = np.maximum(4 * P['equal4'] - 3 * P['equal3_chronos'], 0); H = P['ordinary_hurdle']
            if scen == 'observed':
                S_obs = S.copy(); L_obs = L.copy()
        else:
            f = pd.read_parquet(HERE / 'forecasts' / ds / origin / 'exante_weather_L_H.parquet').set_index('original_row_id').loc[meta.original_row_id.to_numpy()]
            # like with like: the sealed BDG2 2017 forecasts use the single seed 20261009; COFACTOR uses the three-seed mean
            L = f['L_seed20261009'].to_numpy() if ds == 'bdg2017' else f['L'].to_numpy(); H = (f['H_seed20261009'] if (ds == 'bdg2017' and 'H_seed20261009' in f) else f['H']).to_numpy()
            # S uses history only; in the BDG recipe ineligible streams take the LightGBM forecast of the same weather setting
            S = np.where(elig, S_obs, L) if ds == 'bdg2017' else S_obs.copy()
            C = T = None
            for fam in ['Chronos2', 'TimesFM3']:
                p = HERE / 'forecasts' / ds / origin / f'exante_weather_{fam}.parquet'
                if p.exists():
                    v = pd.read_parquet(p).set_index('original_row_id').prediction_log.loc[meta.original_row_id.to_numpy()].to_numpy()
                    if fam == 'Chronos2':
                        C = v
                    else:
                        T = v
        M.update({'L': L, 'H': H, 'S': S, 'L+S': (L + S) / 2, 'W': towt(FOLDER[scen], L)})
        M['E3w'] = np.log1p((np.expm1(L) + np.expm1(S) + np.expm1(M['W'])) / 3)
        if C is not None and T is not None:
            E4 = (L + S + C + T) / 4
            M.update({'C': C, 'T': T, 'E3': (L + S + C) / 3, 'E4': E4, 'L4': 0.5 * L + 0.5 * E4, 'H4': 0.5 * H + 0.5 * E4, 'HA14': ha * L + (1 - ha) * (S + C + T) / 3})
        for name, p in M.items():
            g = sel.copy(); g['band'] = band; g['n'] = 1; g['sse'] = (p[obs] - ylog) ** 2
            rows.append(g.groupby(['building_id', 'meter', 'site_id', 'band'], as_index=False)[['n', 'sse']].sum().assign(scenario=scen, dataset=ds, origin=origin, model=name))
        print(scen, ds, origin, {k: round(float(np.sqrt(((v[obs] - ylog) ** 2).mean())), 4) for k, v in M.items()}, flush=True)
pd.concat(rows, ignore_index=True).to_csv(OUT / f"exante_retro_stream_{'_'.join(datasets)}.csv", index=False); print('done')
