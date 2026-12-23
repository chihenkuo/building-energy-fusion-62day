"""Plumbing test of bnc_runner.assemble in a scratch folder with FAKE foundation outputs (weekly-profile values).
Nothing is written to the real output folders; no target is read; the scratch folder is deleted afterwards."""
import sys, shutil, tempfile
from pathlib import Path
import numpy as np, pandas as pd
E = Path(__file__).resolve().parent; sys.path.insert(0, str(E))
import bnc_runner as br
origin = '2017-01-01'; br.configure(origin); real = br.OUT
tmp = Path(tempfile.mkdtemp(prefix='bnc_dryrun_')); shutil.copytree(real / 'panel', tmp / 'panel'); shutil.copytree(real / 'experts', tmp / 'experts', ignore=shutil.ignore_patterns('tree', 'hurdle'))
br.OUT = tmp
sys.path.insert(0, str(br.TS)); from history_baselines_v1 import predict_history
cat = pd.read_parquet(tmp / 'panel/observed_weather/catalog.parquet'); y = np.load(tmp / 'panel/observed_weather/past_log.npy'); mask = np.load(tmp / 'panel/observed_weather/past_mask.npy')
times = pd.date_range(br.ORIGIN, periods=1488, freq='h')
for fam, shift in [('Chronos2', 0.1), ('TimesFM3', -0.1)]:
    for scen in br.ALL_SCENARIOS:
        for meter in sorted(cat.loc[cat.sequence_eligible, 'meter'].unique()):
            sel = cat[(cat.meter == meter) & cat.sequence_eligible]; idx = sel.series_index.to_numpy()
            p = np.maximum(predict_history(y[idx, -672:], mask[idx, -672:])['weekly_mean28d'] + shift, 0)
            out = tmp / 'foundation' / scen / fam / f'meter{meter}'; out.mkdir(parents=True)
            pd.DataFrame({'unique_id': np.repeat(idx.astype(str), 1488), 'ds': np.tile(times, len(idx)), 'prediction_log': p.reshape(-1)}).to_parquet(out / 'raw_predictions.parquet', index=False)
br.assemble()
man = pd.read_csv(tmp / 'forecast_hash_manifest.csv'); print(man.groupby('weather').size().to_dict(), sorted(man.method.unique()))
g = {m: pd.read_parquet(tmp / 'sealed' / f"observed_weather_{m.replace('+', 'plus')}.parquet").prediction_log.to_numpy() for m in man.method.unique()}
elig = pd.read_parquet(tmp / 'sealed/observed_weather_L.parquet').merge(cat[['building_id', 'meter', 'sequence_eligible']], on=['building_id', 'meter']).sequence_eligible.to_numpy()
assert np.allclose(g['E4'], (g['L'] + g['S'] + g['C'] + g['T']) / 4) and np.allclose(g['E3'], (g['L'] + g['S'] + g['C']) / 3) and np.allclose(g['L4'], 0.5 * g['L'] + 0.5 * g['E4'])
assert np.allclose(g['C'][elig], np.maximum(g['S'][elig] + 0.1, 0)) and np.allclose(g['C'][~elig], g['L'][~elig]) and np.allclose(g['S'][~elig], g['L'][~elig])
assert np.allclose(g['L'], (g['L_seed20261009'] + g['L_seed20261010'] + g['L_seed20261011']) / 3)
assert np.allclose(g['E4'][~elig], g['L'][~elig]) and np.allclose(g['HA14'][~elig], g['L'][~elig])
print('eligible rows', int(elig.sum()), 'fallback rows', int((~elig).sum()), '| guarded rows changed', int((np.abs(g['E4g'] - g['E4']) > 1e-12).sum()),
      '| W finite', bool(np.isfinite(g['W']).all()), '| mean native L', round(float(np.expm1(g['L']).mean()), 1), 'W', round(float(np.expm1(g['W']).mean()), 1))
shutil.rmtree(tmp); print('BNC ASSEMBLE DRY RUN PASS (scratch folder removed)')
