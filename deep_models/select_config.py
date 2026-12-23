"""T2-4 stage (b), design in TUNING_PROPOSAL.md: choose one configuration per (data set, family, origin, meter)
from the tuning grid, using ONLY the pre-origin validation loss that the original selection procedure already
computes (selected_steps.json: 'best_validation_loss' = minimum masked MSE on the 1,488-h block that precedes the
origin).  No prediction file, no target file and no score table is opened here, so the scored window cannot
influence the choice.  Selection is per origin on purpose: the validation block of a later origin overlaps the
scored window of an earlier one, so pooling validation losses across origins would leak.

    python select_config.py --family LSTM TSMixer ... [--root runs] [--seed 20261009] [--out tuning_selection.csv]

The default configuration (c0) at the selection seed is taken from the stored original run unless a T2-4 run of
it exists.  Ties go to the lower configuration index (c0 first).  A job is selected only when all configurations
of the grid are present, unless --allow-partial is given (testing only).
"""
import argparse
import csv
import sys
from pathlib import Path

import t24_common as C
from t24_common import log, need


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root', type=Path, default=C.HERE / 'runs'); a.add_argument('--family', nargs='+', required=True)
    a.add_argument('--dataset', nargs='*', default=list(C.DATASETS), choices=list(C.DATASETS))
    a.add_argument('--seed', type=int, default=C.ORIGINAL_SEED); a.add_argument('--out', type=Path, default=None)
    a.add_argument('--allow-partial', action='store_true')
    x = a.parse_args(argv)
    root = x.root.resolve(); grid = C.load_grid()
    out = (x.out if x.out is not None else root.parent / ('smoke' if root.name == 'smoke' else '') / 'tuning_selection.csv').resolve()
    need(C.HERE in out.parents and not out.exists(), f'Output must be a new file inside {C.HERE}: {out}')
    found = {}
    for r in C.discover_runs(root):
        if r['seed'] == x.seed and (r['path'] / 'result.json').exists():
            found[(r['dataset'], r['family'], r['origin'], r['meter'], r['config'])] = r['path']
    rows = []; incomplete = 0
    for family in [C.resolve_family(f) for f in x.family]:
        need(family in grid, f'No tuning grid for {family}')
        configs = ['default'] + sorted(grid[family], key=lambda c: int(c[1:]))
        for dataset in x.dataset:
            d = C.DATASETS[dataset]
            for origin in d['origins']:
                for meter in d['meters']:
                    losses = {}
                    for config in configs:
                        path = found.get((dataset, family, origin, meter, config))
                        if path is None and config == 'default' and x.seed == C.ORIGINAL_SEED and root.name != 'smoke':
                            path = C.original_run_dir(dataset, family, origin, meter)
                        if path is not None and (Path(path) / 'selected_steps.json').exists():
                            s = C.read_json(Path(path) / 'selected_steps.json')
                            need('Prior 62-day block only' in s['scope'], 'Unexpected selector scope')
                            losses[config] = (float(s['best_validation_loss']), int(s['steps']), str(path))
                    if len(losses) < len(configs):
                        incomplete += 1
                        if not x.allow_partial or not losses:
                            continue
                    best = min(losses, key=lambda c: (losses[c][0], configs.index(c)))
                    row = dict(dataset=dataset, family=family, origin=origin, meter=meter, selection_seed=x.seed,
                               selected_config=best, selected_validation_loss=losses[best][0], selected_steps=losses[best][1],
                               configs_available=len(losses), configs_expected=len(configs), selected_run=losses[best][2])
                    for config in configs:
                        row[f'val_{config}'] = losses[config][0] if config in losses else ''
                    rows.append(row)
    need(rows, 'Nothing to select (are all grid configurations present for the selection seed?)')
    with out.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator=chr(10), extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    log('SELECTED', len(rows), 'jobs;', incomplete, 'jobs lacked at least one configuration', '(partial selection allowed: testing only)' if x.allow_partial else '(skipped)')
    log('WROTE', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
