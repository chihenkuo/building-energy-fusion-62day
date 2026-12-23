"""Four real hurdle-backend API fits on synthetic data, only after predecessors."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
HURDLE = HERE.parent / 'matched_hurdle'
sys.path.insert(0, str(HURDLE))
import estimator
from run_control import check_predecessors
import numpy as np
import pandas as pd


def run(output, aligned_manifest, aligned_sha):
    predecessor = check_predecessors(aligned_manifest, aligned_sha)
    output = Path(output).resolve()
    if not output.is_relative_to(HURDLE):
        raise ValueError('Smoke artifacts must stay in matched_hurdle')
    output.mkdir(parents=True, exist_ok=False)
    pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), HURDLE / 'estimator.py', HURDLE / 'run_control.py')}
    rng = np.random.default_rng(20261009)
    array = rng.normal(size=(1664, 64)).astype('float32')
    features = pd.DataFrame(array, columns=[f'x{i}' for i in range(64)])
    for i in range(3):
        features[f'category{i}'] = pd.Categorical(rng.integers(0, 4, len(features)), categories=[0, 1, 2, 3])
    target = np.where(array[:, 0] + .4 * rng.normal(size=len(array)) > 0,
                      np.maximum(2 + .25 * array[:, 1] + .1 * rng.normal(size=len(array)), .1), 0).astype('float32')
    results, rounds = [], {}
    try:
        for head in ('occurrence', 'positive_log'):
            result = estimator.fit_head(head=head, phase='selector', train_features=features.iloc[:1024],
                       train_log_target=target[:1024], predict_features=features.iloc[1024:1536],
                       inner_es_log_target=target[1024:1536], destination=output / head / 'selector',
                       budget_seconds=600)
            rounds[head] = result['rounds']
            results.append(result['receipt'])
        predictions = {}
        for head in ('occurrence', 'positive_log'):
            result = estimator.fit_head(head=head, phase='refit', train_features=features.iloc[:1536],
                       train_log_target=target[:1536], predict_features=features.iloc[1536:],
                       destination=output / head / 'refit', fixed_rounds=rounds[head], budget_seconds=600)
            predictions[head] = result['prediction']
            results.append(result['receipt'])
        combined = estimator.combine(predictions['occurrence'], predictions['positive_log'])
        assert combined.shape == (128,) and np.isfinite(combined).all() and (combined >= 0).all()
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in pins.items())
        report = {'status': 'PASS_FOUR_REAL_SYNTHETIC_HURDLE_BACKEND_FITS', 'real_fits': 4,
                  'data': 'Seeded synthetic arrays only; 64 numeric and 3 categorical columns',
                  'project_energy_targets_read': False, 'scientific_performance_evaluated': False,
                  'predecessors': predecessor, 'source_sha256': pins, 'fit_receipts': results,
                  'combined_prediction_rows': len(combined)}
        with (output / 'receipt.json').open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(json.dumps({'status': report['status'], 'real_fits': 4}))
    except Exception as error:
        with (output / 'failure.json').open('x', encoding='utf-8') as stream:
            json.dump({'status': 'FAILED_NO_AUTOMATIC_RETRY', 'error': repr(error)}, stream)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--aligned-manifest', required=True)
    parser.add_argument('--aligned-sha256', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.output, args.aligned_manifest, args.aligned_sha256)
