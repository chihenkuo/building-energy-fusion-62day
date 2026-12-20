"""L and H forecasts under a weather scenario from the SAVED models (no refit). CPU only; reads no target.

`--check` recomputes the observed-weather forecasts and compares them with the stored ones (code check).
Portfolio recipe: cofactor2021, C22, OSL. BDG recipe: bdg2017, BNC.
"""
import os
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '2'
import sys, json, argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; A = HERE.parent / 'T1A_unseen'
J = R / 'independent_january_preparation_v1'; D = R / 'independent_validation_design_20261010'
for p in [A, HERE.parent / 'T1C_towt', J, D, R / 'stage3/forward_validation_runner']:
    sys.path.insert(0, str(p))
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']; SEEDS = [20261009, 20261010, 20261011]


def log(*a):
    print(datetime.now().strftime('%H:%M:%S'), *a, flush=True)


def scenario_panel(dataset, origin, scen):
    from run_towt import panel
    return HERE / 'panels' / dataset / origin / scen if scen == 'exante_weather' else panel(dataset, origin, scen)


def booster(path):
    import lightgbm as lgb
    return lgb.Booster(model_str=Path(path).read_text(encoding='utf8'))


def hurdle_predict(folder_of, seeds, px):
    out = []
    for seed in seeds:
        p = booster(folder_of('occurrence', seed)).predict(px, num_threads=2); mu = booster(folder_of('positive_log', seed)).predict(px, num_threads=2)
        out.append(np.maximum(p * mu, 0).astype('float32').astype('float64'))
    return out


# ------------------------------------------------------------------ portfolio recipe
def portfolio(dataset, origin, scen):
    import portfolio_runner as pr
    legacy = pr.load_legacy()
    if dataset == 'cofactor2021':
        jan = origin.endswith('01-01'); base = J / 'cofactor2021_prequential_v1' / origin
        tree = J / 'cofactor2021_01_tree_v1/fit' if jan else base / 'tree/fit'; hur = J / 'cofactor2021_01_hurdle_v1/fit' if jan else base / 'hurdle/fit'
        stored = {'L': (J / 'cofactor2021_01_tree_v1' / f'{scen}_lgb127.parquet') if jan else None, 'H': (J / 'cofactor2021_01_hurdle_v1' / f'{scen}_ordinary_hurdle.parquet') if jan else base / 'hurdle' / f'{scen}.parquet'}
    else:
        base = A / {'C22': 'cofactor', 'OSL': 'oslo'}[dataset] / f'outputs_{origin}'; tree = base / 'tree/fit'; hur = base / 'hurdle/fit'
        stored = {'L': base / 'tree' / f'{scen}_lgb127.parquet', 'H': base / 'hurdle' / f'{scen}_ordinary_hurdle.parquet'}
    P = scenario_panel(dataset, origin, scen); m = json.loads((P / 'manifest.json').read_text(encoding='utf-8-sig'))
    cat = pd.read_parquet(P / 'catalog.parquet'); mapping = pd.read_parquet(P / 'future_mapping.parquet')
    logs = np.load(P / 'past_log.npy'); mask = np.load(P / 'past_mask.npy'); exog = np.load(P / 'calendar_weather.npy', mmap_mode='r')
    px = legacy.features(cat, exog, m['sites'], mapping.series_index.to_numpy(), mapping.horizon_hour.to_numpy() + m['history_hours'], m['history_start'], m['exogenous_columns'])
    history, eligible, fallback = legacy.forecasts(logs, mask); s = mapping.series_index.to_numpy(); ok = eligible[s]; fb = fallback[s]
    Ls = [np.maximum(booster(tree / f'model_seed{seed}.txt').predict(px, num_threads=2), 0) for seed in SEEDS]
    Hs = hurdle_predict(lambda head, seed: hur / f'{head}_refit{seed}' / 'model.txt', SEEDS, px)
    f = mapping[META].copy()
    for seed, l, h in zip(SEEDS, Ls, Hs):
        f[f'L_seed{seed}'] = np.where(ok, l, fb); f[f'H_seed{seed}'] = np.where(ok, h, fb)
    f['L'] = np.where(ok, np.mean(Ls, axis=0), fb); f['H'] = np.where(ok, np.mean(Hs, axis=0), fb)
    return f, stored


# ------------------------------------------------------------------ BDG recipe
def bdg(dataset, origin, scen):
    P = scenario_panel(dataset, origin, scen); wx = pd.read_parquet(P / 'weather.parquet') if (P / 'weather.parquet').exists() else None
    if dataset == 'bdg2017':
        jan = origin == '2017-01-01'; root = J / 'bdg2017_01_pipeline_v2' if jan else J / 'bdg2017_prequential_pipeline_v2' / origin
        if wx is None:
            wx = pd.read_parquet((J / 'bdg2017_01_metadata' / scen / 'weather.parquet') if jan else (root / 'inputs' / scen / 'weather.parquet'))
        static = pd.read_parquet(J / 'bdg2017_01_metadata/building_metadata.parquet')
        if jan:
            from bdg_january_inputs_v1 import Covariates; cov = Covariates(static, wx)
        else:
            from bdg_prequential_inputs_v1 import Covariates; cov = Covariates(static, wx, origin=origin)
        ledger = pd.read_parquet(root / 'inputs/future_mapping.parquet')[META]; seeds_dir = HERE.parent / 'F_multiseed/bdg2017' / origin
        def tree_model(meter, seed):
            return root / 'tree' / f'meter{meter}' / 'model_seed20261009.txt' if seed == 20261009 else seeds_dir / f'tree_meter{meter}_seed{seed}.txt'
        def head_model(meter):
            return lambda head, seed: (root / 'hurdle' / f'meter{meter}' / f'{head}_refit{seed}' / 'model.txt') if seed == 20261009 else seeds_dir / f'hurdle_meter{meter}_{head}_seed{seed}' / 'model.txt'
        stored = lambda meter: (root / 'tree' / f'meter{meter}' / f'{scen}.parquet', root / 'hurdle' / f'meter{meter}' / f'{scen}.parquet', 'prediction_log', 'prediction_log')
        fallback_h = lambda meter: False
    else:
        import bnc_runner as br
        br.configure(origin); base = br.OUT
        static = pd.read_parquet(br.BASE / 'static.parquet')[['building_id', 'site_id', 'primary_use', 'square_feet', 'year_built', 'floor_count']]
        cov = br.Covariates(static, wx); ledger = pd.read_parquet(base / 'panel/forecast_ledger.parquet')[META]
        tree_model = lambda meter, seed: base / 'experts' / f'meter{meter}' / 'tree' / f'model_seed{seed}.txt'
        head_model = lambda meter: (lambda head, seed: base / 'experts' / f'meter{meter}' / 'hurdle' / f'{head}_refit{seed}' / 'model.txt')
        stored = lambda meter: (base / 'experts' / f'meter{meter}' / f'{scen}_tree_hurdle.parquet',) * 2 + ('L', 'H')
        fallback_h = lambda meter: 'fallback' in json.loads((base / 'experts' / f'meter{meter}' / 'receipt.json').read_text(encoding='utf8'))['hurdle']
    px = cov.features(ledger); frames = []; checks = {}
    for meter in sorted(ledger.meter.unique()):
        take = ledger.meter.eq(meter).to_numpy(); pm = px.loc[take]; f = ledger.loc[take].copy()
        seeds = [s for s in SEEDS if tree_model(meter, s).exists()]
        Ls = [np.maximum(booster(tree_model(meter, s)).predict(pm, num_threads=2), 0) for s in seeds]
        for s, l in zip(seeds, Ls):
            f[f'L_seed{s}'] = l
        f['L'] = np.mean(Ls, axis=0)
        if fallback_h(meter):
            f['H'] = f['L']; hseeds = []
        else:
            hm = head_model(meter); hseeds = [s for s in SEEDS if hm('occurrence', s).exists() and hm('positive_log', s).exists()]
            Hs = hurdle_predict(hm, hseeds, pm)
            for s, h in zip(hseeds, Hs):
                f[f'H_seed{s}'] = h
            f['H'] = np.mean(Hs, axis=0)
        f['tree_seeds'] = len(seeds); f['hurdle_seeds'] = len(hseeds); frames.append(f); checks[int(meter)] = stored(int(meter))
    return pd.concat(frames, ignore_index=True).sort_values('original_row_id').reset_index(drop=True), checks


def run(dataset, origin, check):
    scen = 'observed_weather' if check else 'exante_weather'; recipe = 'bdg' if dataset in ('bdg2017', 'BNC') else 'portfolio'
    f, stored = (bdg if recipe == 'bdg' else portfolio)(dataset, origin, scen)
    if check:
        worst = 0.0
        if recipe == 'portfolio':
            for k, p in stored.items():
                if p is None or not Path(p).exists():
                    log('CHECK', dataset, origin, k, 'no stored file to compare'); continue
                b = pd.read_parquet(p).set_index('original_row_id').prediction_log.loc[f.original_row_id].to_numpy(); d = float(np.abs(b - f[k].to_numpy()).max()); worst = max(worst, d)
                log('CHECK', dataset, origin, k, 'max abs difference', d)
        else:
            for meter, (pl, ph, cl, ch) in stored.items():
                g = f[f.meter == meter]
                # the sealed BDG2 2017 run used one seed; compare like with like
                mine_l = g['L_seed20261009'] if dataset == 'bdg2017' else g['L']; mine_h = g.get('H_seed20261009', g['H']) if dataset == 'bdg2017' else g['H']
                for name, p, c, mine in [('L', pl, cl, mine_l), ('H', ph, ch, mine_h)]:
                    b = pd.read_parquet(p).set_index('original_row_id')[c].loc[g.original_row_id].to_numpy(); d = float(np.abs(b - mine.to_numpy()).max()); worst = max(worst, d)
                    log('CHECK', dataset, origin, 'meter', meter, name, 'max abs difference', d)
        assert worst <= 1e-9, 'Saved-model path does not reproduce the stored forecasts'
        log('CHECK PASS', dataset, origin); return
    out = HERE / 'forecasts' / dataset / origin; out.mkdir(parents=True, exist_ok=True)
    f.to_parquet(out / 'exante_weather_L_H.parquet', index=False); log('WROTE', dataset, origin, len(f), 'rows; columns', [c for c in f.columns if c not in META][:10])


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('dataset'); a.add_argument('origin'); a.add_argument('--check', action='store_true'); a = a.parse_args()
    run(a.dataset, a.origin, a.check)
