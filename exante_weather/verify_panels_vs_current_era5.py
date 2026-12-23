"""Rebuild every scenario-X array in a scratch folder with the CURRENT weather files and compare with the stored panels.
(The ERA5 table gained earlier decades after the panels were built; the scenario only uses 2011 .. origin year - 1.)"""
import sys, json, shutil, tempfile, hashlib
from pathlib import Path
import numpy as np, pandas as pd
sys.argv = ['x']
import exante
real = exante.HERE; tmp = Path(tempfile.mkdtemp(prefix='exante_verify_')); rows = []
plan = {'cofactor2021': ['2021-01-01', '2021-04-01', '2021-07-01', '2021-10-01'], 'bdg2017': ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01'],
        'C22': ['2022-01-01'], 'OSL': ['2022-01-01', '2022-04-01', '2022-07-01', '2022-10-01'], 'BNC': ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01']}
exante.HERE = tmp
for ds, origins in plan.items():
    for o in origins:
        exante.build(ds, o)
        a = np.load(tmp / 'panels' / ds / o / 'exante_weather/calendar_weather.npy'); b = np.load(real / 'panels' / ds / o / 'exante_weather/calendar_weather.npy')
        same = np.array_equal(a, b, equal_nan=True); d = float(np.nanmax(np.abs(a - b))) if a.shape == b.shape else np.inf
        w_same = None
        pa_, pb_ = tmp / 'panels' / ds / o / 'exante_weather/weather.parquet', real / 'panels' / ds / o / 'exante_weather/weather.parquet'
        if pa_.exists() or pb_.exists():
            w_same = pa_.exists() and pb_.exists() and pd.read_parquet(pa_).equals(pd.read_parquet(pb_))
        rows.append(dict(dataset=ds, origin=o, array_identical=same, max_abs_diff=d, weather_table_identical=w_same)); print(rows[-1], flush=True)
shutil.rmtree(tmp)
t = pd.DataFrame(rows); t['era5_sha256_now'] = hashlib.sha256((exante.W / 'era5_site_hourly.parquet').read_bytes()).hexdigest()
t.to_csv(real / 'outputs/verify_panels_vs_current_era5.csv', index=False)
print('ALL IDENTICAL' if t.array_identical.all() and t.weather_table_identical.dropna().all() else 'DIFFERENCES FOUND')
