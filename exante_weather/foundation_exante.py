"""Chronos-2 / TimesFM 3.0 zero-shot forecasts under scenario X for the retrospective sets (bdg2017, cofactor2021). GPU.

Same call as the sealed runs (`sequence_models_v2.foundation_predict`, context 672 h, horizon 1,488 h, seed 20261009);
only the weather covariates of the forecast window differ. Ineligible streams receive the LightGBM forecast of
scenario X (BDG recipe) or the history fallback that the LightGBM file already carries (COFACTOR recipe).
"""
import os
os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1', PYTHONUTF8='1')
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '2'
import sys, json, time, argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]
for p in [R / 'stage4_time_series', R / 'independent_january_preparation_v1']:
    sys.path.insert(0, str(p))
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']


def run(dataset, origin, family):
    import torch
    from sequence_models_v2 import foundation_predict
    from cofactor_foundation_finalize_v1 import finalize
    dest = HERE / 'forecasts' / dataset / origin / f'exante_weather_{family}.parquet'
    if dest.exists():
        print('exists', dest, flush=True); return
    assert torch.cuda.is_available(), 'CUDA unavailable'
    free, _ = torch.cuda.mem_get_info(); assert free >= 12288 * 1024 ** 2, 'Less than 12 GiB GPU memory free (frozen headroom rule)'
    torch.cuda.set_per_process_memory_fraction(1 / 3); torch.set_num_threads(2); torch.manual_seed(20261009); np.random.seed(20261009)
    P = HERE / 'panels' / dataset / origin / 'exante_weather'; cat = pd.read_parquet(P / 'catalog.parquet'); mapping = pd.read_parquet(P / 'future_mapping.parquet')
    raws = []; t0 = time.perf_counter(); details = {}
    for meter in sorted(cat.loc[cat.sequence_eligible, 'meter'].unique()):
        out = HERE / 'foundation_raw' / dataset / origin / family / f'meter{int(meter)}'; out.mkdir(parents=True, exist_ok=False)
        raw, d = foundation_predict(family, P, int(meter), out); raw = raw[['unique_id', 'ds', 'prediction_log']]
        raw.to_parquet(out / 'raw_predictions.parquet', index=False); raws.append(raw); details[int(meter)] = d
    f = pd.read_parquet(HERE / 'forecasts' / dataset / origin / 'exante_weather_L_H.parquet').set_index('original_row_id').loc[mapping.original_row_id.to_numpy()]
    base = mapping[META].copy(); base['prediction_log'] = (f['L_seed20261009'] if dataset == 'bdg2017' else f['L']).to_numpy()
    frame = finalize(pd.concat(raws, ignore_index=True), mapping, cat, base, origin); frame.to_parquet(dest, index=False)
    (dest.with_suffix('.json')).write_text(json.dumps(dict(dataset=dataset, origin=origin, family=family, wall_seconds=time.perf_counter() - t0, details=details,
                                                         GPU=torch.cuda.get_device_name(0), peak_bytes=torch.cuda.max_memory_allocated(),
                                                         completed=datetime.now().astimezone().isoformat()), indent=2, default=str), encoding='utf8')
    print(datetime.now().strftime('%H:%M:%S'), 'FOUNDATION_X_DONE', dataset, origin, family, flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('dataset'); a.add_argument('origin'); a.add_argument('family'); a = a.parse_args(); run(a.dataset, a.origin, a.family)
