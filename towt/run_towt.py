"""TOWT forecasts for prepared panels (retrospective sets and the new T1-A sets). No target is read."""
import os
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, time, hashlib, argparse
from pathlib import Path
from datetime import datetime
import numpy as np
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; J = R / 'independent_january_preparation_v1'; A = HERE.parent / 'T1A_unseen'
sys.path.insert(0, str(HERE))
import towt
SCEN = ['observed_weather', 'past_weather_proxy']


def panel(dataset, origin, scen):
    if dataset == 'bdg2017':
        return (J / 'bdg2017_01_pipeline_v2/inputs' if origin.endswith('01-01') else J / 'bdg2017_prequential_pipeline_v2' / origin / 'inputs') / scen
    if dataset == 'cofactor2021':
        return (J / 'cofactor2021_01' if origin.endswith('01-01') else J / 'cofactor2021_prequential_v1' / origin / 'inputs') / scen
    return A / {'C22': 'cofactor', 'OSL': 'oslo', 'BNC': 'bnc'}[dataset] / f'outputs_{origin}' / 'panel' / scen


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('dataset'); a.add_argument('origin'); a.add_argument('--exante', action='store_true'); a = a.parse_args()
    out = HERE / 'forecasts' / a.dataset / a.origin; out.mkdir(parents=True, exist_ok=True)
    for scen in (['exante_weather'] if a.exante else SCEN):
        source = HERE.parent / 'T1B_scenario/panels' / a.dataset / a.origin / scen if a.exante else panel(a.dataset, a.origin, scen)
        t0 = time.perf_counter(); p, info = towt.forecast_panel(source); np.save(out / f'{scen}_W.npy', p)
        info.update(dataset=a.dataset, origin=a.origin, scenario=scen, seconds=round(time.perf_counter() - t0, 1),
                    sha256=hashlib.sha256((out / f'{scen}_W.npy').read_bytes()).hexdigest(), completed=datetime.now().astimezone().isoformat(),
                    towt_code_sha256=hashlib.sha256((HERE / 'towt.py').read_bytes()).hexdigest())
        (out / f'{scen}_W.json').write_text(json.dumps(info, indent=2), encoding='utf8'); print(info, flush=True)
