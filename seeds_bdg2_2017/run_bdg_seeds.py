"""Refit the BDG2 2017 LightGBM and hurdle experts with further seeds, reusing the sealed rounds and inputs (CPU)."""
import os
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '2'
import sys, json, time, argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]
D = R / 'independent_validation_design_20261010'; J = R / 'independent_january_preparation_v1'
for p in [D, J, R / 'external_candidates/cu_bems']:
    sys.path.insert(0, str(p))
SCEN = ['observed_weather', 'past_weather_proxy']; META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']


def log(*a):
    print(datetime.now().strftime('%Y-%m-%d %H:%M:%S'), *a, flush=True)


def root_of(origin):
    return J / 'bdg2017_01_pipeline_v2' if origin == '2017-01-01' else J / 'bdg2017_prequential_pipeline_v2' / origin


def run(origin, meters, seeds, check):
    import lightgbm as lgb
    from bdg_feature_storage_v1 import read_features
    from training_population_v1 import meter_views
    from external_estimator import source_parameters
    import hurdle_training_v1 as hurdle
    root = root_of(origin); static = pd.read_parquet(J / 'bdg2017_01_metadata/building_metadata.parquet')
    pop = pd.read_parquet(root / 'inputs/training_population.parquet'); t0 = time.perf_counter()
    x = read_features(root / 'inputs/history_features.parquet', static); np.testing.assert_array_equal(x.index, pop.original_row_id)
    px = {s: read_features(root / 'inputs' / s / 'future_features.parquet', static) for s in SCEN}
    mapping = pd.read_parquet(root / 'inputs/future_mapping.parquet')[META]
    for s in SCEN:
        np.testing.assert_array_equal(px[s].index, mapping.original_row_id)
    y = pop.target_log.to_numpy(dtype='float32'); log('LOADED', origin, x.shape, 'seconds', round(time.perf_counter() - t0, 1))
    module = hurdle.load_head('bdg2017'); module.CAP = 9999; module.PATIENCE = 60
    out = HERE / 'bdg2017' / origin; out.mkdir(parents=True, exist_ok=True)
    for meter in meters:
        take = mapping.meter.eq(meter).to_numpy(); allrows = meter_views(pop, meter)['refit']
        rounds = json.loads((root / 'tree' / f'meter{meter}' / 'fit_receipt.json').read_text(encoding='utf-8-sig'))['selected_rounds']
        hrounds = json.loads((root / 'hurdle' / f'meter{meter}' / 'fit_receipt.json').read_text(encoding='utf-8-sig'))['selected_rounds']
        pcat = pd.concat([px[s].loc[take] for s in SCEN], ignore_index=True); n = int(take.sum())
        for seed in seeds:
            dest = out / f'meter{meter}_seed{seed}{"_check" if check else ""}.parquet'
            if dest.exists():
                continue
            t0 = time.perf_counter(); f = mapping.loc[take].copy()
            reg = lgb.LGBMRegressor(**source_parameters('lgb', 127, seed=seed, rounds=rounds)); reg.fit(x.iloc[allrows], y[allrows])
            model_path = out / f'tree_meter{meter}_seed{seed}.txt'
            if not check:
                model_path.write_text(reg.booster_.model_to_string(), encoding='utf8')          # kept for forecasts under further weather settings (T1-B)
            restored = lgb.Booster(model_str=reg.booster_.model_to_string())
            for s in SCEN:
                f[f'L_{s}'] = np.maximum(restored.predict(px[s].loc[take], num_threads=2), 0)
            t_tree = time.perf_counter() - t0; t0 = time.perf_counter()
            if not check:
                heads = {}
                for head in ['occurrence', 'positive_log']:
                    heads[head] = module.fit_head(head=head, phase='refit', train_features=x.iloc[allrows], train_log_target=y[allrows],
                                                  predict_features=pcat, fixed_rounds=hrounds[head], seed=seed,
                                                  destination=out / f'hurdle_meter{meter}_{head}_seed{seed}')['prediction']
                both = module.combine(heads['occurrence'], heads['positive_log']).astype('float64')
                for i, s in enumerate(SCEN):
                    f[f'H_{s}'] = both[i * n:(i + 1) * n]
            f.to_parquet(dest, index=False)
            log('DONE', origin, 'meter', meter, 'seed', seed, 'rounds', rounds, hrounds, 'tree s', round(t_tree), 'hurdle s', round(time.perf_counter() - t0))
            if check:
                for s in SCEN:
                    sealed = pd.read_parquet(root / 'tree' / f'meter{meter}' / f'{s}.parquet')
                    np.testing.assert_array_equal(sealed.original_row_id.to_numpy(), f.original_row_id.to_numpy())
                    d = float(np.abs(sealed.prediction_log.to_numpy() - f[f'L_{s}'].to_numpy()).max()); log('CHECK', s, 'max abs difference to sealed forecast', d)
                    assert d <= 1e-12, 'Refit path does not reproduce the sealed forecast'
                log('CHECK PASS')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('origin'); a.add_argument('--meters', default='0,1,2,3'); a.add_argument('--seeds', default='20261010,20261011')
    a.add_argument('--check', action='store_true'); a = a.parse_args()
    run(a.origin, [int(m) for m in a.meters.split(',')], [int(s) for s in a.seeds.split(',')], a.check)
