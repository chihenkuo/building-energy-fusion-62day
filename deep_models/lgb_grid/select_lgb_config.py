"""T2-4 stage (b), LightGBM part: choose ONE grid configuration per job (data set, origin, meter type).

    python select_lgb_config.py                      # real selection: root runs/, writes lgb_tuning_selection.csv
    python select_lgb_config.py --root DIR --out DIR/lgb_tuning_selection.csv [--allow-partial]     # tests only

Rule (../TUNING_PROPOSAL.md, Section 5): for every job the configuration L0..L7 with the smallest selector
validation metric is selected; ties go to the lower ID (L0 first).  The metric is the clipped RMSLE at the selected
round on the 28-day block before the origin, exactly as the original selector wrote it to training_curve.json
(element [rounds - 1] of valid_0 / rmsle_clipped, rounds from the selector's receipt.json).  Selection is per job and
per origin on purpose: the validation block of a later origin overlaps the scored window of an earlier one.

This script opens ONLY selector outputs: the files lgb_grid_result.json, training_curve.json, receipt.json and
frozen_rounds.json inside folders <root>/<dataset>/<origin>/meter<M>/<config>/selector_seed20261009/, plus the
design file lgb_grid.json.  It opens no prediction, no target and no score: it imports neither numpy, pandas nor
pyarrow, every read goes through read_selector_file(), which refuses any other folder or file name, and the list of
opened files (with SHA-256) is written next to the output.

Refusals: an existing output is never overwritten (exit 3); the real output name is refused for any root other than
runs/ and with --allow-partial; without --allow-partial every job of both data sets must have all eight selectors
(exit 1 otherwise, nothing written).  The SHA-256 of the written file is printed.
"""
import sys

sys.dont_write_bytecode = True

import argparse
import csv
import json
from pathlib import Path

import lgb_common as L
from lgb_common import log, need

ALLOWED_FILES = (L.RESULT, 'training_curve.json', 'receipt.json', 'frozen_rounds.json')
SELECTOR_FOLDER = f'selector_seed{L.SELECTOR_SEED}'
OPENED = []


def read_selector_file(path):
    """The only reader of this script: JSON files of a selector folder, nothing else."""
    path = Path(path)
    need(path.parent.name == SELECTOR_FOLDER and path.name in ALLOWED_FILES and path.suffix == '.json',
         f'Refusing to open a file that is not a selector output: {path}')
    OPENED.append((path, L.sha256(path)))
    return json.loads(path.read_text(encoding='utf-8'))


def selector_record(root, dataset, origin, meter, config, grid, grid_sha):
    """(metric, rounds, evaluated_rounds, reached_cap) of one finished selector, or None if it is not finished."""
    folder = L.job_dir(root, dataset, origin, meter, config, 'selector', L.SELECTOR_SEED)
    if not (folder / L.RESULT).exists():
        return None
    result = read_selector_file(folder / L.RESULT)
    need(result['status'] == L.SELECTOR_STATUS and result['phase'] == 'selector' and result['seed'] == L.SELECTOR_SEED
         and (result['dataset'], result['origin'], result['meter'], result['config']) == (dataset, origin, meter, config),
         f'Wrong selector identity in {folder}')
    need(result['grid_sha256'] == grid_sha and result['grid_values'] == grid[config],
         f'{folder} was produced with another lgb_grid.json')
    need(result['cap'] == L.CAP and result['patience'] == L.PATIENCE, f'Unexpected cap/patience in {folder}')
    receipt = read_selector_file(folder / 'receipt.json')
    need(receipt['status'] == 'COMPLETED_SELECTOR' and receipt['seed'] == L.SELECTOR_SEED, f'Incomplete selector {folder}')
    rounds = receipt['rounds']
    if dataset == 'main':
        frozen = read_selector_file(folder / 'frozen_rounds.json')
        need(frozen['rounds'] == rounds and frozen['source'] == 'earliest_minimum_ES60_cap9999'
             and (frozen['meter'], frozen['origin']) == (meter, origin), f'Frozen rounds differ in {folder}')
    curve = read_selector_file(folder / 'training_curve.json')
    need(list(curve) == ['valid_0'] and list(curve['valid_0']) == ['rmsle_clipped'], f'Unexpected curve layout in {folder}')
    history = curve['valid_0']['rmsle_clipped']
    need(isinstance(rounds, int) and 1 <= rounds <= len(history) <= L.CAP, f'Rounds outside the curve in {folder}')
    need(all(isinstance(v, float) and v == v and v >= 0 for v in history), f'Invalid curve in {folder}')
    best = min(range(len(history)), key=history.__getitem__) + 1              # earliest minimum
    need(best == rounds and (len(history) == L.CAP or len(history) == rounds + L.PATIENCE),
         f'Rounds are not the early-stopping choice of the curve in {folder}')
    metric = history[rounds - 1]
    need(metric == result['validation_rmsle_clipped_at_selected_round'] and rounds == result['selected_rounds'],
         f'Wrapper result and original selector files disagree in {folder}')
    for name in ('training_curve.json', 'receipt.json') + (('frozen_rounds.json',) if dataset == 'main' else ()):
        need(result['files'][name] == L.sha256(folder / name), f'{name} changed after the selector finished: {folder}')
    return metric, rounds, len(history), len(history) == L.CAP


def choose(metrics):
    """Smallest metric; ties go to the lower ID.  metrics: {config: float} with any subset of L0..L7."""
    return min(metrics, key=lambda c: (metrics[c], L.CONFIGS.index(c)))


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root', type=Path, default=L.HERE / 'runs')
    a.add_argument('--out', type=Path, default=None)
    a.add_argument('--dataset', nargs='*', default=list(L.DATASETS), choices=list(L.DATASETS))
    a.add_argument('--allow-partial', action='store_true', help='tests only: select among the configurations that exist')
    x = a.parse_args(argv)
    root = L.check_root(x.root)
    real_root, real_out = (L.HERE / 'runs').resolve(), (L.HERE / L.SELECTION_FILE).resolve()
    if x.out is None:
        need(root == real_root, 'A root other than runs/ needs an explicit --out inside that root')
        out = real_out
    else:
        out = x.out.resolve()
    if out == real_out:
        need(root == real_root and not x.allow_partial and list(x.dataset) == list(L.DATASETS),
             f'{L.SELECTION_FILE} in this folder can only be written from runs/, for both data sets, without --allow-partial')
    else:
        need(root in out.parents and root != real_root, 'A test selection must be written inside its own (non-runs) root')
    opened_path = out.with_name(out.stem + '_opened_files.csv')
    if out.exists() or opened_path.exists():
        log('REFUSED: output exists, no overwrite:', out)
        return 3
    grid = L.load_grid()
    grid_sha = L.sha256(L.GRID_FILE)
    rows, missing = [], []
    for dataset in x.dataset:
        d = L.DATASETS[dataset]
        for origin in d['origins']:
            for meter in d['meters']:
                records = {}
                for config in L.CONFIGS:
                    record = selector_record(root, dataset, origin, meter, config, grid, grid_sha)
                    if record is None:
                        missing.append(f'{dataset}/{origin}/meter{meter}/{config}')
                    else:
                        records[config] = record
                if not records or (len(records) < len(L.CONFIGS) and not x.allow_partial):
                    continue
                metrics = {c: r[0] for c, r in records.items()}
                best = choose(metrics)
                row = dict(dataset=dataset, origin=origin, meter=meter, group=L.group_name(dataset, meter),
                           selection_seed=L.SELECTOR_SEED, selected_config=best, selected_validation_rmsle=metrics[best],
                           selected_rounds=records[best][1], configs_available=len(records), configs_expected=len(L.CONFIGS),
                           configs_at_minimum=sum(v == metrics[best] for v in metrics.values()))
                for label, index in (('val', 0), ('rounds', 1), ('evaluated_rounds', 2), ('reached_cap', 3)):
                    for config in L.CONFIGS:
                        row[f'{label}_{config}'] = records[config][index] if config in records else ''
                rows.append(row)
    if missing and not x.allow_partial:
        log('REFUSED:', len(missing), 'selector(s) not finished, e.g.', missing[:5], '- nothing written')
        return 1
    need(rows, 'Nothing to select')
    with out.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator=chr(10))
        w.writeheader()
        w.writerows(rows)
    with opened_path.open('x', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator=chr(10))
        w.writerow(['file_relative_to_root', 'sha256'])
        for path, digest in OPENED:
            w.writerow([path.resolve().relative_to(root).as_posix(), digest])
    need(all(p.parent.name == SELECTOR_FOLDER for p, _ in OPENED), 'A non-selector file was opened')
    for dataset in x.dataset:
        chosen = [r['selected_config'] for r in rows if r['dataset'] == dataset]
        log('SELECTED', dataset, len(chosen), 'jobs;', {c: chosen.count(c) for c in L.CONFIGS})
    log('OPENED', len(OPENED), 'selector files and nothing else; list:', opened_path.name)
    if x.allow_partial:
        log('PARTIAL selection allowed (', len(missing), 'selectors missing ): TEST ONLY, not the real selection')
    log('WROTE', out)
    print('SHA256', out.name, L.sha256(out), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
