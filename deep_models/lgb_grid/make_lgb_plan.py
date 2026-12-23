"""T2-4 stage (b), LightGBM part: write the job lists for run_lgb_queue.sh.  Nothing is fitted or scored here.

    python make_lgb_plan.py --phase A
        lgb_plan_A.csv: all selectors = 8 configurations x (12 ASHRAE + 12 CU-BEMS jobs), seed 20261009.
    python make_lgb_plan.py --phase C [--selection lgb_tuning_selection.csv]
        lgb_plan_C.csv: all refits = all eight configurations at seed 20261009, plus seeds 20261010 and 20261011 for
        L0 and for the configuration that select_lgb_config.py chose for the job (phase B must be finished).
    Tests only: --root DIR --out DIR/NAME.csv [--dataset ..] [--origin ..] [--meter ..] [--config ..] [--seed ..]
        (with any of these filters the real plan names are refused; for --phase C the filters --config / --seed
        list the refits explicitly instead of using a selection file).

One row = one batch = one process of run_lgb_grid.py = one (data set, origin, meter type); the last column lists its
jobs (selector: configuration IDs; refit: CONFIG:SEED), separated by blanks.  CU-BEMS batches come first (seconds),
then ASHRAE.  An existing plan with different content is never overwritten.
"""
import sys

sys.dont_write_bytecode = True

import argparse
import csv
import datetime
import io
import json
from pathlib import Path

import lgb_common as L
from lgb_common import log, need

FILES = {'A': 'lgb_plan_A.csv', 'C': 'lgb_plan_C.csv'}
COLUMNS = ['batch_id', 'phase', 'stage', 'dataset', 'origin', 'meter', 'group', 'n_jobs', 'root', 'jobs']


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--phase', required=True, choices=list(FILES))
    a.add_argument('--selection', type=Path, default=None)
    a.add_argument('--root', type=Path, default=L.HERE / 'runs')
    a.add_argument('--out', type=Path, default=None)
    a.add_argument('--dataset', nargs='*', default=[], choices=list(L.DATASETS))
    a.add_argument('--origin', nargs='*', default=[])
    a.add_argument('--meter', nargs='*', type=int, default=[])
    a.add_argument('--config', nargs='*', default=[], choices=list(L.CONFIGS))
    a.add_argument('--seed', nargs='*', type=int, default=[])
    x = a.parse_args(argv)
    root = L.check_root(x.root)
    filtered = bool(x.dataset or x.origin or x.meter or x.config or x.seed)
    real = root == (L.HERE / 'runs').resolve() and not filtered
    if x.out is None:
        need(real, 'Test plans (another root or any filter) need an explicit --out')
        path = L.HERE / FILES[x.phase]
    else:
        path = x.out.resolve()
        need(L.HERE in path.parents and (real or path.name not in FILES.values()), 'Test plans must not use the real plan names')
    L.load_grid()
    selection, selection_sha = None, None
    explicit = x.phase == 'C' and bool(x.config or x.seed)
    if x.phase == 'C' and not explicit:
        selection = (x.selection if x.selection is not None else L.HERE / L.SELECTION_FILE).resolve()
        need(selection.is_file(), f'Phase C needs the selection file of phase B: {selection}')
        need(not real or selection == (L.HERE / L.SELECTION_FILE).resolve(), 'The real plan C uses lgb_tuning_selection.csv of this folder')
        selection_sha = L.sha256(selection)
        with selection.open(encoding='utf-8', newline='') as f:
            chosen = {(r['dataset'], r['origin'], int(r['meter'])): r for r in csv.DictReader(f)}
    if explicit:
        need(not real and x.config and x.seed and all(s in L.SEEDS for s in x.seed), 'Explicit refit lists are for tests: give --config and --seed')
    rows, total = [], 0
    for dataset in ['external', 'main']:
        d = L.DATASETS[dataset]
        if x.dataset and dataset not in x.dataset:
            continue
        for origin in d['origins']:
            if x.origin and origin not in x.origin:
                continue
            for meter in d['meters']:
                if x.meter and meter not in x.meter:
                    continue
                if x.phase == 'A':
                    jobs = list(x.config) if x.config else list(L.CONFIGS)
                    need(not x.seed, 'Selectors always use the first seed')
                elif explicit:
                    jobs = [f'{c}:{s}' for s in x.seed for c in x.config]
                else:
                    row = chosen.get((dataset, origin, meter))
                    need(row is not None and row['selected_config'] in L.CONFIGS, f'No selection for {dataset} {origin} meter {meter}')
                    need(not real or int(row['configs_available']) == len(L.CONFIGS), 'The real plan C needs a complete selection')
                    jobs = [f'{c}:{L.SELECTOR_SEED}' for c in L.CONFIGS]
                    for seed in L.SEEDS[1:]:
                        for config in dict.fromkeys([L.FROZEN_CONFIG, row['selected_config']]):
                            jobs.append(f'{config}:{seed}')
                rows.append(dict(batch_id=f'{x.phase}{len(rows) + 1:03d}', phase=x.phase, stage='selector' if x.phase == 'A' else 'refit',
                                 dataset=dataset, origin=origin, meter=meter, group=L.group_name(dataset, meter), n_jobs=len(jobs),
                                 root=L.rel(root), jobs=' '.join(jobs)))
                total += len(jobs)
    need(rows, 'Empty plan')
    need(all(',' not in str(v) for r in rows for v in r.values()), 'A plan field contains a comma')
    buffer = io.StringIO()
    w = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator=chr(10))
    w.writeheader()
    w.writerows(rows)
    text = buffer.getvalue()
    if path.exists():
        if path.read_text(encoding='utf-8') == text:
            log('UNCHANGED', path.name, f'({len(rows)} batches, {total} jobs)')
            print('SHA256', path.name, L.sha256(path), flush=True)
            return 0
        log('REFUSED: a different plan already exists, no overwrite:', path)
        return 3
    with path.open('x', encoding='utf-8', newline='') as f:
        f.write(text)
    summary = {'plan': path.name, 'phase': x.phase, 'root': L.rel(root), 'batches': len(rows), 'jobs': total,
               'jobs_by_dataset': {d: sum(r['n_jobs'] for r in rows if r['dataset'] == d) for d in L.DATASETS},
               'real_plan': real, 'grid_sha256': L.sha256(L.GRID_FILE),
               'selection_file': None if selection is None else {'path': L.rel(selection), 'sha256': selection_sha},
               'plan_sha256': L.sha256(path), 'created_at': datetime.datetime.now().astimezone().isoformat()}
    summary_path = path.with_name(path.stem + '_summary.json')
    summary_path.write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
