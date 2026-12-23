"""T1-C retrospective scoring on BDG2 2017 and COFACTOR 2021 (outcomes already seen; labelled retrospective).

Sealed log-space forecasts are read from the October inventory; S, C, T are recovered exactly from the sealed fusions.
W (TOWT) comes from T1C_towt/forecasts. Fusions in native units follow CHANGES.md. No model is fitted here.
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
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
datasets = sys.argv[1:] or ['cofactor2021', 'bdg2017']
release_path = ROOT / 'final_evaluation_release_v1.json'
release = json.loads(release_path.read_bytes()); specs = runner.bound_sources(release)
inv = {}
for scen, name in [('observed', 'primary_inventory.json'), ('proxy', 'proxy_inventory.json')]:
    for x in json.loads((ROOT / 'final_evaluation_inventory_v1' / name).read_bytes())['forecasts']:
        inv[(scen, x['dataset'], x['origin'], x['model'])] = x['prediction']
FOLDER = {'observed': 'observed_weather', 'proxy': 'past_weather_proxy'}
rows = []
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
    for scen in ['observed', 'proxy']:
        P = {}
        for m in ['direct_lgb127', 'half_lgb_weekly', 'equal3_chronos', 'equal4']:
            rec = inv[(scen, ds, origin, m)]
            P[m] = kernel.align(pd.read_parquet(io.BytesIO(barrier.blob(rec, Path(rec['path']).parent))), meta, 'prediction_log')
        L = P['direct_lgb127']; S = 2 * P['half_lgb_weekly'] - L
        C = np.maximum(3 * P['equal3_chronos'] - L - S, 0); T = np.maximum(4 * P['equal4'] - 3 * P['equal3_chronos'], 0)
        pan = panel(ds, origin, FOLDER[scen]); mp = pd.read_parquet(pan / 'future_mapping.parquet')
        Wa = np.load(HERE / 'forecasts' / ds / origin / f'{FOLDER[scen]}_W.npy')
        wrow = pd.Series(Wa[mp.series_index.to_numpy(), mp.horizon_hour.to_numpy()], index=mp.original_row_id.to_numpy()).loc[meta.original_row_id.to_numpy()].to_numpy()
        nl, ns, nc, nt = np.expm1(L), np.expm1(S), np.expm1(C), np.expm1(T)
        missing_w = ~np.isfinite(wrow); W = np.where(missing_w, nl, wrow)          # declared fallback: exp(L) - 1
        native_models = {'L': nl, 'E4': np.expm1(P['equal4']), 'W': W, 'E4n': (nl + ns + nc + nt) / 4, 'E5n': (nl + ns + nc + nt + W) / 5, 'E3w': (nl + ns + W) / 3}
        for name, yh_all in native_models.items():
            yh = np.clip(yh_all[obs], 0, None); e2 = (np.log1p(yh) - ylog) ** 2
            g = sel.copy(); g['n'] = 1; g['sse'] = e2; g['y'] = y; g['yhat'] = yh; g['res'] = y - yh; g['res2'] = (y - yh) ** 2
            s = g.groupby(['building_id', 'meter', 'site_id'], as_index=False)[['n', 'sse', 'y', 'yhat', 'res', 'res2']].sum()
            rows.append(s.assign(scenario=scen, dataset=ds, origin=origin, model=name))
        print(scen, ds, origin, 'W fallback rows', int(missing_w[obs].sum()), {k: round(float(np.sqrt(((np.log1p(np.clip(v[obs], 0, None)) - ylog) ** 2).mean())), 4) for k, v in native_models.items()}, flush=True)
tag = '_'.join(datasets)
pd.concat(rows, ignore_index=True).to_csv(OUT / f'towt_retro_stream_{tag}.csv', index=False)
print('done')
