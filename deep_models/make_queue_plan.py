"""T2-4: build a job list (plan CSV) for run_queue.sh.  Nothing is executed here.

    python make_queue_plan.py
        stage (a), the default: queue_plan.csv = seeds 20261010 and 20261011, default configuration, all sixteen
        families, both development data sets (the original seed 20261009 already exists and is not re-run).

    python make_queue_plan.py --stage repro
        reproduction check, recommended FIRST on the GPU: queue_plan_repro.csv = the original seed 20261009, default
        configuration, all sixteen families, one origin per data set (ASHRAE 2016-07-01, CU-BEMS 2019-01-01, all
        meter types, so that the pooled origin RMSLE can be compared).  Follow with check_reproduction.py.

    python make_queue_plan.py --stage grid --family LSTM TSMixer xLSTM_mLSTM
        stage (b1), only after TUNING_PROPOSAL.md is approved: queue_plan_grid.csv = the seven non-default grid
        configurations (c1..c7) at the selection seed 20261009.

    python make_queue_plan.py --stage tuned_seeds --selection tuning_selection.csv
        stage (b2): queue_plan_tuned_seeds.csv = seeds 20261010 and 20261011 of the configuration that
        select_config.py chose for each job (jobs whose choice is the default configuration are already in stage a).

Estimated seconds per job = the controller-level seconds recorded for the ORIGINAL job with the same data set,
family, origin and meter (family_facts_jobs.csv, written by collect_family_facts.py from the original controller
summaries; shared RTX 3090).  A different seed can select a different number of steps.  For grid configurations
this number is only a LOWER reference: the 1,000-step and width-128 configurations are slower (bounds in
tuning_cost_estimate.json).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import t24_common as C

FILES = {'extra_seeds': 'queue_plan.csv', 'repro': 'queue_plan_repro.csv', 'grid': 'queue_plan_grid.csv',
         'tuned_seeds': 'queue_plan_tuned_seeds.csv'}
REPRO_ORIGINS = {'main': '2016-07-01', 'external': '2019-01-01'}


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--stage', choices=list(FILES), default='extra_seeds')
    a.add_argument('--family', nargs='*', default=[]); a.add_argument('--selection', type=Path, default=None)
    a.add_argument('--out', type=Path, default=None)
    x = a.parse_args(argv)
    with (C.HERE / 'family_facts_jobs.csv').open(encoding='utf-8', newline='') as f:
        original = {(r['dataset'], r['family'], r['origin'], int(r['meter'])): r for r in csv.DictReader(f)}
    per_family = defaultdict(float)
    for (dataset, family, _, _), r in original.items():
        per_family[family] += float(r['controller_seconds'])
    families = [C.resolve_family(f) for f in x.family] or list(C.FAMILIES)
    order = sorted(families, key=lambda fam: per_family[fam])           # cheap families first
    todo = []                                                           # (seed, family, dataset, origin, meter, config)
    if x.stage == 'extra_seeds':
        todo = [(seed, family, dataset, origin, meter, 'default') for seed in C.EXTRA_SEEDS for family in order
                for dataset, d in C.DATASETS.items() for origin in d['origins'] for meter in d['meters']]
    elif x.stage == 'repro':
        todo = [(C.ORIGINAL_SEED, family, dataset, REPRO_ORIGINS[dataset], meter, 'default') for family in order
                for dataset, d in C.DATASETS.items() for meter in d['meters']]
    elif x.stage == 'grid':
        grid = C.load_grid()
        C.need(x.family and all(f in grid for f in families), f'--stage grid needs --family from {sorted(grid)}')
        todo = [(C.ORIGINAL_SEED, family, dataset, origin, meter, config) for family in order
                for config in sorted(grid[family], key=lambda c: int(c[1:]))
                for dataset, d in C.DATASETS.items() for origin in d['origins'] for meter in d['meters']]
    else:
        C.need(x.selection is not None and x.selection.exists(), '--stage tuned_seeds needs --selection tuning_selection.csv')
        with x.selection.open(encoding='utf-8', newline='') as f:
            chosen = [r for r in csv.DictReader(f) if not C.config_is_default(r['selected_config'])]
        todo = [(seed, C.resolve_family(r['family']), r['dataset'], r['origin'], int(r['meter']), r['selected_config'])
                for seed in C.EXTRA_SEEDS for r in chosen]
    rows = []; totals = defaultdict(float)
    for seed, family, dataset, origin, meter, config in todo:
        C.check_job(dataset, family, origin, meter); C.config_spec(family, config)
        src = original[(dataset, family, origin, meter)]
        est = float(src['controller_seconds'])
        out = C.new_run_dir(C.HERE / 'runs', dataset, family, origin, meter, seed, config).relative_to(C.HERE).as_posix()
        rows.append(dict(job_id=f'{len(rows) + 1:04d}', stage=x.stage, seed=seed, dataset=dataset, family=family, origin=origin,
                         meter=meter, config=config, est_seconds=f'{est:.1f}', output_dir=out,
                         est_source=src['result_json'].rsplit('/', 1)[0]))
        totals[('seed', seed)] += est; totals[('family', family)] += est; totals[('dataset', dataset)] += est
    C.need(rows, 'Empty plan')
    path = (x.out if x.out is not None else C.HERE / FILES[x.stage]).resolve()
    C.need(C.HERE in path.parents, f'Plan must be written inside {C.HERE}')
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator=chr(10)); w.writeheader(); w.writerows(rows)
    total = sum(float(r['est_seconds']) for r in rows)
    summary = {'plan': path.name, 'stage': x.stage, 'jobs': len(rows), 'seeds': sorted({r['seed'] for r in rows}),
               'families': len({r['family'] for r in rows}), 'family_order': order,
               'estimated_seconds_total': round(total, 1), 'estimated_gpu_hours_total': round(total / 3600, 2),
               'estimated_seconds_by_seed': {str(k[1]): round(v, 1) for k, v in totals.items() if k[0] == 'seed'},
               'estimated_seconds_by_dataset': {k[1]: round(v, 1) for k, v in totals.items() if k[0] == 'dataset'},
               'estimated_seconds_by_family': {k[1]: round(v, 1) for k, v in totals.items() if k[0] == 'family'},
               'basis': 'controller-level seconds of the original job (interpreter start, imports, selection, refit, prediction, '
                        'checkpoint reload where the batch has one); shared RTX 3090, single serial worker; not a benchmark'
                        + ('' if x.stage in ('extra_seeds', 'repro') else '; LOWER reference only for non-default configurations'),
               'sources': ['family_facts_jobs.csv', 'R/stage4_time_series/summary_v2.json', 'R/stage4_time_series/external_v1/summary_v1.json',
                           'R/stage4_time_series/<batch>/predictions_summary_v1.json']}
    path.with_name(path.stem + '_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
