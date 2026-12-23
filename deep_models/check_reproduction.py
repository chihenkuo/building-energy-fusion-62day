"""T2-4: compare a new run of run_deep.py with the stored ORIGINAL run of the same job.

Intended use (on the GPU, later):

    T2_4_ALLOW_GPU=1 python run_deep.py --family LSTM --dataset main --origin 2016-07-01 --meter 0 --seed 20261009
    python check_reproduction.py --family LSTM --dataset main

For every job that exists in both places it prints the maximum and mean absolute difference of the log
predictions on the sequence-eligible rows, the selected steps of both, and the development RMSLE of both (per
meter; and per origin with all meter types pooled as soon as every meter of that origin has been re-run), using
exactly the scoring functions of score_deep.py.  It selects nothing and writes only an optional CSV under
reproduction_checks/.  Bitwise equality is NOT guaranteed on a GPU (see FAMILIES.md, "Determinism").
"""
import argparse
import datetime
import sys
from pathlib import Path

import score_deep as S                     # sets CUDA_VISIBLE_DEVICES=-1; CPU only
import t24_common as C
from t24_common import log, need
import numpy as np
import pandas as pd


def compare_job(dataset, family, origin, meter, new_dir):
    old_dir = C.original_run_dir(dataset, family, origin, meter)
    need((old_dir / 'result.json').exists(), f'No stored original run at {old_dir}')
    new_receipt, new = S.read_run(new_dir, family, meter)
    old_receipt, old = S.read_run(old_dir, family, meter)
    need(np.array_equal(new.original_row_id.to_numpy(), old.original_row_id.to_numpy()), 'Row identity differs')
    e = old.sequence_eligible.to_numpy()
    need(np.array_equal(new.sequence_eligible.to_numpy(), e), 'Eligibility differs')
    d = np.abs(new.prediction_log.to_numpy(dtype='float64')[e] - old.prediction_log.to_numpy(dtype='float64')[e])
    return dict(dataset=dataset, family=family, origin=origin, meter=meter, eligible_rows=int(e.sum()),
                max_abs_diff=float(d.max()) if len(d) else 0.0, mean_abs_diff=float(d.mean()) if len(d) else 0.0,
                identical_rows=int((d == 0).sum()), steps_new=new_receipt['details']['selected_steps'],
                steps_original=old_receipt['details']['selected_steps'],
                prediction_sha256_equal=new_receipt['prediction_sha256'] == old_receipt['prediction_sha256'],
                exact_original_code_path=new_receipt.get('exact_original_code_path'), smoke=bool(new_receipt.get('smoke')))


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root', type=Path, default=C.HERE / 'runs')
    a.add_argument('--family', nargs='*', default=[]); a.add_argument('--dataset', nargs='*', default=[], choices=list(C.DATASETS))
    a.add_argument('--origin', nargs='*', default=[]); a.add_argument('--meter', nargs='*', type=int, default=[])
    a.add_argument('--seed', type=int, default=C.ORIGINAL_SEED); a.add_argument('--config', default='default')
    a.add_argument('--no-score', action='store_true', help='prediction differences only; do not open development targets')
    a.add_argument('--save', action='store_true', help='also write reproduction_checks/<timestamp>.csv')
    x = a.parse_args(argv)
    families = [C.resolve_family(f) for f in x.family]
    config = 'default' if C.config_is_default(x.config) else x.config
    if x.seed != C.ORIGINAL_SEED or config != 'default':
        log('NOTE', 'the stored originals are seed 20261009 / default configuration; differences are expected for anything else')
    jobs = [r for r in C.discover_runs(x.root.resolve())
            if r['seed'] == x.seed and r['config'] == config and (r['path'] / 'result.json').exists()
            and (not families or r['family'] in families) and (not x.dataset or r['dataset'] in x.dataset)
            and (not x.origin or r['origin'] in x.origin) and (not x.meter or r['meter'] in x.meter)]
    need(jobs, f'No complete matching runs under {x.root}')
    rows = []
    for r in jobs:
        row = compare_job(r['dataset'], r['family'], r['origin'], r['meter'], r['path'])
        rows.append(row)
    table = pd.DataFrame(rows)
    if not x.no_score:
        table['rmsle_new'] = np.nan; table['rmsle_original'] = np.nan; pooled = []
        for (dataset, family, origin), g in table.groupby(['dataset', 'family', 'origin'], sort=False):
            new_dirs = {r['meter']: r['path'] for r in jobs if (r['dataset'], r['family'], r['origin']) == (dataset, family, origin)}
            old_dirs = {m: C.original_run_dir(dataset, family, origin, m) for m in new_dirs}
            new_scores, _ = S.score_group(dataset, origin, family, new_dirs)
            old_scores, _ = S.score_group(dataset, origin, family, old_dirs)
            for i in g.index:
                table.loc[i, 'rmsle_new'] = new_scores[table.loc[i, 'meter']]['rmsle']
                table.loc[i, 'rmsle_original'] = old_scores[table.loc[i, 'meter']]['rmsle']
            if 'all' in new_scores:
                pooled.append(dict(dataset=dataset, family=family, origin=origin, meter='all', eligible_rows=int(g.eligible_rows.sum()),
                                   max_abs_diff=float(g.max_abs_diff.max()), rmsle_new=new_scores['all']['rmsle'],
                                   rmsle_original=old_scores['all']['rmsle']))
        table = pd.concat([table, pd.DataFrame(pooled)], ignore_index=True)
        table['rmsle_diff'] = table.rmsle_new - table.rmsle_original
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 1000, 'display.float_format', '{:.9g}'.format):
        print(table.to_string(index=False), flush=True)
    log('SUMMARY', {'jobs': len(rows), 'max_abs_diff_over_all_jobs': float(table.max_abs_diff.max()),
                    'bitwise_identical_jobs': int(sum(r['prediction_sha256_equal'] for r in rows)),
                    'smoke_runs_included': int(sum(r['smoke'] for r in rows))})
    if any(r['smoke'] for r in rows):
        log('WARNING', 'smoke runs are CPU plumbing tests with 2 training steps; their differences from the originals mean nothing')
    if x.save:
        out = C.HERE / 'reproduction_checks'; out.mkdir(exist_ok=True)
        path = out / (datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv')
        need(not path.exists(), 'Existing check file'); table.to_csv(path, index=False); log('WROTE', path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
