"""T2-7: cost per forecast origin from the stored receipts of the sealed runs (no model is run)."""
import json
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; J = R / 'independent_january_preparation_v1'
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))
rows = []
# ---- BDG2 2017 ----
for origin in ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01']:
    root = J / 'bdg2017_01_pipeline_v2' if origin.endswith('01-01') else J / 'bdg2017_prequential_pipeline_v2' / origin
    L = sum(read(root / 'tree' / f'meter{m}' / 'fit_receipt.json')['wall_seconds'] for m in range(4))
    H = sum(read(root / 'hurdle' / f'meter{m}' / 'fit_receipt.json')['wall_seconds'] for m in range(4))
    rows += [dict(dataset='BDG2 2017', origin=origin, method='L', device='CPU, 2 threads', seconds=L, seeds=1),
             dict(dataset='BDG2 2017', origin=origin, method='H', device='CPU, 2 threads', seconds=H, seeds=1)]
    for fam, name in [('Chronos2', 'C'), ('TimesFM3', 'T')]:
        for scen in ['observed_weather', 'past_weather_proxy']:
            load = pred = 0.0
            for m in range(4):
                d = read(root / 'foundation' / scen / fam / f'meter{m}' / 'completion.json')['details']; load += d['load_seconds']; pred += d['prediction_seconds']
            rows.append(dict(dataset='BDG2 2017', origin=origin, method=name, device='GPU (RTX 3090, shared)', weather=scen, seconds=pred, load_seconds=load))
# ---- COFACTOR 2021 ----
for origin in ['2021-01-01', '2021-04-01', '2021-07-01', '2021-10-01']:
    if origin.endswith('01-01'):
        L = read(J / 'cofactor2021_01_tree_v1/fit/fit_receipt.json')['wall_seconds']; H = read(J / 'cofactor2021_01_hurdle_v1/fit/fit_receipt.json')['wall_seconds']
        f = lambda scen, fam: read(J / 'cofactor2021_01_foundation_v2' / scen / fam / 'result.json')['details']
    else:
        root = J / 'cofactor2021_prequential_v1' / origin
        L = read(root / 'tree/fit/fit_receipt.json')['wall_seconds']; H = read(root / 'hurdle/fit/fit_receipt.json')['wall_seconds']
        def f(scen, fam, root=root):
            cands = list((root / 'foundation').rglob('completion.json')) + list((root / 'foundation').rglob('result.json'))
            for c in cands:
                if scen in c.as_posix() and fam in c.as_posix():
                    return read(c)['details']
            raise FileNotFoundError((origin, scen, fam))
    rows += [dict(dataset='COFACTOR 2021', origin=origin, method='L', device='CPU, 2 threads', seconds=L, seeds=3),
             dict(dataset='COFACTOR 2021', origin=origin, method='H', device='CPU, 2 threads', seconds=H, seeds=3)]
    for fam, name in [('Chronos2', 'C'), ('TimesFM3', 'T')]:
        for scen in ['observed_weather', 'past_weather_proxy']:
            d = f(scen, fam); rows.append(dict(dataset='COFACTOR 2021', origin=origin, method=name, device='GPU (RTX 3090, shared)', weather=scen, seconds=d['prediction_seconds'], load_seconds=d['load_seconds']))
t = pd.DataFrame(rows); t.to_csv(HERE / 'cost_by_origin.csv', index=False)
obs = t[(t.weather.isna()) | (t.weather == 'observed_weather')]
piv = obs.pivot_table(index=['dataset', 'origin'], columns='method', values='seconds')[['L', 'H', 'C', 'T']]
piv['E3 = L+S+C'] = piv.L + piv.C; piv['E4 = L+S+C+T'] = piv.L + piv.C + piv['T']; piv['H4'] = piv['E4 = L+S+C+T'] + piv.H
piv.to_csv(HERE / 'cost_table_observed.csv'); pd.set_option('display.width', 200)
print(piv.round(1).to_string()); print(piv.groupby('dataset').mean().round(0).to_string())
