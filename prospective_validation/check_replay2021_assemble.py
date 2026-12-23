"""End-to-end check of the assemble stage: with the sealed 2021 foundation forecasts it must reproduce the sealed 2021 roster."""
from pathlib import Path
import numpy as np, pandas as pd
E = Path(__file__).resolve().parent; J = E.parents[1] / 'independent_january_preparation_v1'; ok = True
for scen in ['observed_weather', 'past_weather_proxy']:
    for name in ['direct_lgb127', 'half_lgb_weekly', 'equal3_chronos', 'equal4', 'half_hurdle_equal4', 'ordinary_hurdle']:
        a = pd.read_parquet(E / f'cofactor/outputs_2021-01-01/sealed/{scen}_{name}.parquet').sort_values('original_row_id')
        b = pd.read_parquet(J / f'cofactor2021_01_primary_roster_v1/{scen}_{name}.parquet').sort_values('original_row_id')
        same = np.array_equal(a.original_row_id.to_numpy(), b.original_row_id.to_numpy()); d = float(np.abs(a.prediction_log.to_numpy() - b.prediction_log.to_numpy()).max())
        print(scen, name, len(a), 'rows equal' if same else 'ROWS DIFFER', 'max abs diff', d); ok &= same and d <= 1e-12
    extra = {n: pd.read_parquet(E / f'cofactor/outputs_2021-01-01/sealed/{scen}_{n}.parquet').prediction_log.to_numpy() for n in
             ['horizon_aware14', 'half_lgb_equal4', 'equal4', 'direct_lgb127', 'towt', 'native_equal4', 'native_equal5', 'guarded_equal4', 'guarded_native_equal5', 'weekly_profile', 'chronos2', 'timesfm3']}
    L, S, C, T = extra['direct_lgb127'], extra['weekly_profile'], extra['chronos2'], extra['timesfm3']
    h = np.tile(np.arange(1488), len(L) // 1488); a = 0.25 + 0.375 * np.minimum(1, h / 336)
    ok &= np.allclose(extra['horizon_aware14'], a * L + (1 - a) * (S + C + T) / 3, atol=1e-12) and np.allclose(extra['half_lgb_equal4'], 0.5 * L + 0.5 * extra['equal4'], atol=1e-12)
    ok &= np.allclose(np.expm1(extra['native_equal4']), (np.expm1(L) + np.expm1(S) + np.expm1(C) + np.expm1(T)) / 4, rtol=1e-9)
    print(scen, 'HA14 at h=0 equals E4:', bool(np.allclose(extra['horizon_aware14'][h == 0], extra['equal4'][h == 0])), '| guarded E4 changed rows:', int((np.abs(extra['guarded_equal4'] - extra['equal4']) > 1e-12).sum()),
          '| mean native: L', round(float(np.expm1(L).mean()), 2), 'E4', round(float(np.expm1(extra['equal4']).mean()), 2), 'W', round(float(np.expm1(extra['towt']).mean()), 2), 'E5n', round(float(np.expm1(extra['native_equal5']).mean()), 2), 'E5g', round(float(np.expm1(extra['guarded_native_equal5']).mean()), 2))
print('ASSEMBLE REPLAY', 'PASS' if ok else 'FAIL')
