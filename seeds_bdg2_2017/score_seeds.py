"""F / T2-3: seed variation of the BDG2 2017 results (retrospective; registration in CHANGES.md).

For every origin and both sealed weather settings: sealed S, C, T are reconstructed from the sealed fusions (as in
experiment I); L and H come from seed 20261009 (the sealed forecasts) and from the refits with seeds 20261010 and
20261011.  Fusions are recomputed with each single seed and with the mean of the three seeds.  Output: squared log
error per stream and horizon band (for the bootstrap) and RMSLE tables.  No model, weight or rule is chosen here.
"""
import io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]
ROOT = R / 'independent_validation_design_20261010'
sys.path.insert(0, str(ROOT))
import prediction_barrier_v2 as barrier
import score_kernel_v2 as kernel
import final_score_runner_v2 as runner
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
SEEDS = [20261009, 20261010, 20261011]; SCEN = {'observed': 'observed_weather', 'proxy': 'past_weather_proxy'}
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
release_path = ROOT / 'final_evaluation_release_v1.json'
release = json.loads(release_path.read_bytes()); specs = runner.bound_sources(release)
inv = {}
for scen, name in [('observed', 'primary_inventory.json'), ('proxy', 'proxy_inventory.json')]:
    for x in json.loads((ROOT / 'final_evaluation_inventory_v1' / name).read_bytes())['forecasts']:
        inv[(scen, x['dataset'], x['origin'], x['model'])] = x['prediction']
rows = []; checks = []
for w in sorted(release['windows'], key=lambda w: (w['dataset'], w['origin'])):
    ds, origin = w['dataset'], w['origin']
    if ds != 'bdg2017':
        continue
    ledger = pd.read_parquet(io.BytesIO(barrier.blob(w['ledger'], release_path.parent)))
    truth, _ = runner.load_truth(specs[ds], ledger, dataset=ds, origin=origin, audit=[])
    meta = kernel.validate_grid(ledger, ds, origin)
    native = kernel.align(truth, meta, 'target_native'); obs = ~np.isnan(native)
    ylog = kernel.primary_transform(native[obs], ds)
    sel = meta.loc[obs, ['building_id', 'meter', 'site_id', 'timestamp']].reset_index(drop=True)
    el = ((sel.timestamp - pd.Timestamp(origin)) / pd.Timedelta(hours=1)).to_numpy()
    band = np.where(el < 168, 'h1_7', np.where(el < 672, 'h8_28', 'h29_62'))
    ha = 0.25 + 0.375 * np.minimum(1.0, el / 336.0)              # h = 0..1487, frozen HA14 rule (H_horizon_rule/CHANGES.md)
    extra = {}
    for seed in SEEDS[1:]:
        parts = [pd.read_parquet(HERE / 'bdg2017' / origin / f'meter{m}_seed{seed}.parquet') for m in range(4)]
        extra[seed] = pd.concat(parts, ignore_index=True)
    for scen, long in SCEN.items():
        P = {}
        for m in ['direct_lgb127', 'half_lgb_weekly', 'equal3_chronos', 'equal4', 'half_hurdle_equal4', 'ordinary_hurdle']:
            rec = inv[(scen, ds, origin, m)]
            P[m] = kernel.align(pd.read_parquet(io.BytesIO(barrier.blob(rec, Path(rec['path']).parent))), meta, 'prediction_log')[obs]
        L0 = P['direct_lgb127']; S = 2 * P['half_lgb_weekly'] - L0
        C = 3 * P['equal3_chronos'] - L0 - S; T = 4 * P['equal4'] - 3 * P['equal3_chronos']
        Ls = {20261009: L0}; Hs = {20261009: P['ordinary_hurdle']}
        for seed in SEEDS[1:]:
            f = extra[seed]
            Ls[seed] = kernel.align(f[META + [f'L_{long}']].rename(columns={f'L_{long}': 'prediction_log'}), meta, 'prediction_log')[obs]
            Hs[seed] = kernel.align(f[META + [f'H_{long}']].rename(columns={f'H_{long}': 'prediction_log'}), meta, 'prediction_log')[obs]
        Ls['mean3'] = np.mean([Ls[s] for s in SEEDS], axis=0); Hs['mean3'] = np.mean([Hs[s] for s in SEEDS], axis=0)
        for variant in SEEDS + ['mean3']:
            L, H = Ls[variant], Hs[variant]; E3 = (L + S + C) / 3; E4 = (L + S + C + T) / 4
            M = {'L': L, 'H': H, 'L+S': (L + S) / 2, 'E3': E3, 'E4': E4, 'H4': 0.5 * H + 0.5 * E4, 'L4': 0.5 * L + 0.5 * E4,
                 'HA14': ha * L + (1 - ha) * (S + C + T) / 3}
            if variant == 20261009:                                    # algebra must return the sealed fusions
                for a, b in [('L+S', 'half_lgb_weekly'), ('E3', 'equal3_chronos'), ('E4', 'equal4'), ('H4', 'half_hurdle_equal4')]:
                    checks.append(dict(origin=origin, scenario=scen, model=a, max_abs_diff_vs_sealed=float(np.abs(M[a] - P[b]).max())))
            for name, p in M.items():
                g = sel[['building_id', 'meter', 'site_id']].copy(); g['band'] = band; g['n'] = 1; g['sse'] = (p - ylog) ** 2
                s = g.groupby(['building_id', 'meter', 'site_id', 'band'], as_index=False)[['n', 'sse']].sum()
                rows.append(s.assign(scenario=scen, origin=origin, variant=str(variant), model=name))
        print(origin, scen, 'done', flush=True)
pd.DataFrame(checks).to_csv(OUT / 'seed_scoring_checks.csv', index=False)
need = pd.DataFrame(checks).max_abs_diff_vs_sealed.max()
assert need < 1e-9, f'seed-20261009 fusions do not reproduce the sealed fusions: {need}'
pd.concat(rows).to_csv(OUT / 'seed_stream_band_sse.csv', index=False)
print('max difference of the seed-20261009 fusions from the sealed fusions:', need)
