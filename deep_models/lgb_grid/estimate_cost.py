"""Time projection for phases A and C of the LightGBM grid, from stored L0 timings and the smoke timings.

    python estimate_cost.py [--l0-root smoke] [--grid-root smoke_grid_admission] [--out cost_estimate.json]

Inputs (timing files only; no prediction, target or score is opened)
  stored L0 seconds per job  ASHRAE : file-time difference receipt.json - fit_spec.json of the stored LGB127 selector /
                                      refit (no timer was recorded; this is the method of ../TUNING_PROPOSAL.md, Section 9)
                             CU-BEMS: 'elapsed_seconds' of the stored LGB127 receipts (refit: mean of the three seeds)
  stored 255-leaf seconds    the same for the stored 255-leaf fits (frozen other parameters): a measured 127 -> 255 factor
  smoke timings              lgb_grid_result.json of the smoke jobs: L0 under --l0-root, a non-L0 configuration under
                             --grid-root (same job); ratio non-L0 / L0 of CPU seconds and of wall seconds, and the ratio
                             smoke L0 wall / stored L0 wall (= how much slower the machine was during the smoke test)
Projection (seconds of a machine as free as it was for the stored runs; wall clock with 2 threads, one process)
  phase A  = sum over jobs of the stored L0 selector seconds x (1 + 7 r)
  phase C  = sum over jobs of the stored L0 refit seconds x (1 + 7 r)            all eight configurations, seed 20261009
             + 2 x stored L0 refit seconds                                        L0, seeds 20261010 and 20261011
             + 2 x r x stored L0 refit seconds x (share of jobs that select a non-L0 configuration: 0 .. 1)
  with r = 1 (low: every configuration as fast as L0) and r = the smoke ratio of that data set and phase (high: every
  non-L0 configuration as slow as the timed one).  Data loading is added per batch from the smoke load seconds.
This is an estimate, not a measurement: the timed non-L0 configuration is one design point on one small job.
"""
import sys

sys.dont_write_bytecode = True

import argparse
import datetime
import json
import os
from pathlib import Path

import lgb_common as L
from lgb_common import log, need

MAIN_INVENTORY = L.RESEARCH / 'stage3' / 'local_calendar_temperature' / 'release_v1.json'


def stored_main(origin, meter, family):
    item = [r for r in L.read_json(MAIN_INVENTORY)['references'] if r['origin'] == origin and r['meter'] == meter][0]
    fits = Path(item['path']).parents[3] / family / f'meter{meter}'
    out = {}
    for phase, name in (('selector', f'round_selector_{L.SELECTOR_SEED}'), ('refit', f'full_refit_{L.SELECTOR_SEED}')):
        folder = fits / name
        out[phase] = os.path.getmtime(folder / 'receipt.json') - os.path.getmtime(folder / 'fit_spec.json')
    return out


def stored_external(origin, meter, family):
    folder = L.EXT_RUN / origin / family
    group = L.EXT_GROUPS[meter]
    refits = [L.read_json(folder / f'{group}_seed{s}' / 'receipt.json')['elapsed_seconds'] for s in L.SEEDS]
    return {'selector': L.read_json(folder / f'{group}_selector' / 'receipt.json')['elapsed_seconds'], 'refit': sum(refits) / len(refits)}


def smoke_timings(root):
    out = {}
    for j in L.discover(root):
        if j['finished']:
            r = L.read_json(j['path'] / L.RESULT)
            out[(j['dataset'], j['origin'], j['meter'], j['config'], j['phase'], j['seed'])] = dict(
                wall=r['timings']['fit_call_seconds'], cpu=r['timings'].get('fit_call_cpu_seconds_all_threads'),
                load=r['timings']['data_load_seconds_shared_by_this_process'],
                rounds=r.get('selected_rounds', r.get('frozen_rounds')), peak_gb=r.get('peak_working_set_gb_of_process_so_far'))
    return out


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--l0-root', type=Path, default=L.HERE / 'smoke')
    a.add_argument('--grid-root', type=Path, default=L.HERE / 'smoke_grid_admission')
    a.add_argument('--out', type=Path, default=L.HERE / 'cost_estimate.json')
    x = a.parse_args(argv)
    out_path = x.out.resolve()
    need(L.HERE in out_path.parents and not out_path.exists(), f'Output must be a new file inside {L.HERE}')
    l0, other = smoke_timings(L.check_root(x.l0_root)), smoke_timings(L.check_root(x.grid_root))
    report = {'created_at': datetime.datetime.now().astimezone().isoformat(), 'unit': 'seconds', 'datasets': {}}
    for dataset, d in L.DATASETS.items():
        stored = stored_main if dataset == 'main' else stored_external
        names = (L.MAIN_ANCHOR, 'full_clock_lgb255') if dataset == 'main' else (L.EXT_REFERENCE, 'lgb_255_context')
        jobs = [(o, m) for o in d['origins'] for m in d['meters']]
        base = {job: stored(*job, names[0]) for job in jobs}
        leaves = {job: stored(*job, names[1]) for job in jobs}
        total = {p: sum(v[p] for v in base.values()) for p in L.PHASES}
        total255 = {p: sum(v[p] for v in leaves.values()) for p in L.PHASES}
        entry = {'jobs': len(jobs), 'stored_L0_seconds_sum': {p: round(total[p], 1) for p in L.PHASES},
                 'stored_255_leaf_seconds_sum': {p: round(total255[p], 1) for p in L.PHASES},
                 'stored_ratio_255_over_127': {p: round(total255[p] / total[p], 3) for p in L.PHASES}, 'smoke_pairs': []}
        ratios = {p: [] for p in L.PHASES}
        loads, slowdowns, peaks = [], [], []
        for key, t0 in sorted(l0.items()):
            if key[0] != dataset or key[3] != L.FROZEN_CONFIG:
                continue
            origin, meter, phase, seed = key[1], key[2], key[4], key[5]
            loads.append(t0['load'])
            peaks.append(t0['peak_gb'])
            if seed == L.SELECTOR_SEED:
                slowdowns.append(t0['wall'] / base[(origin, meter)][phase])
            for config in L.CONFIGS[1:]:
                t1 = other.get((dataset, origin, meter, config, phase, seed))
                if t1 is None:
                    continue
                pair = dict(origin=origin, meter=meter, phase=phase, seed=seed, config=config, rounds_L0=t0['rounds'], rounds_config=t1['rounds'],
                            wall_L0=t0['wall'], wall_config=t1['wall'], cpu_L0=t0['cpu'], cpu_config=t1['cpu'],
                            stored_L0_wall=round(base[(origin, meter)][phase], 1),
                            ratio_wall=round(t1['wall'] / t0['wall'], 3), ratio_cpu=None if not t0['cpu'] else round(t1['cpu'] / t0['cpu'], 3))
                entry['smoke_pairs'].append(pair)
                ratios[phase].append(pair['ratio_cpu'] if pair['ratio_cpu'] is not None else pair['ratio_wall'])
        need(all(ratios[p] for p in L.PHASES), f'No smoke pair (L0 and a non-L0 configuration of the same job) for {dataset}')
        r = {p: max(ratios[p]) for p in L.PHASES}
        load = sum(loads) / len(loads)
        entry['ratio_used_high'] = {p: round(r[p], 3) for p in L.PHASES}
        entry['smoke_L0_wall_over_stored_L0_wall'] = [round(v, 2) for v in slowdowns]
        entry['smoke_load_seconds_per_process_mean'] = round(load, 1)
        entry['smoke_peak_working_set_gb_max'] = max(p for p in peaks if p is not None) if any(p is not None for p in peaks) else None
        a_low, a_high = 8 * total['selector'], total['selector'] * (1 + 7 * r['selector'])
        c_low = total['refit'] * 8 + 2 * total['refit']
        c_high = total['refit'] * (1 + 7 * r['refit']) + 2 * total['refit'] + 2 * r['refit'] * total['refit']
        entry['phase_A_fit_seconds'] = {'low_all_as_L0': round(a_low, 0), 'high_all_nonL0_as_timed_config': round(a_high, 0), 'fits': 8 * len(jobs)}
        entry['phase_C_fit_seconds'] = {'low_all_as_L0_selected_is_L0': round(c_low, 0), 'high_all_nonL0_as_timed_config_selected_is_nonL0': round(c_high, 0),
                                        'fits_min': 10 * len(jobs), 'fits_max': 12 * len(jobs)}
        entry['data_load_seconds_per_phase_at_smoke_speed'] = round(load * len(jobs), 0)
        report['datasets'][dataset] = entry
    for phase, key in (('A', 'phase_A_fit_seconds'), ('C', 'phase_C_fit_seconds')):
        lows = [list(e[key].values())[0] for e in report['datasets'].values()]
        highs = [list(e[key].values())[1] for e in report['datasets'].values()]
        loads = sum(e['data_load_seconds_per_phase_at_smoke_speed'] for e in report['datasets'].values())
        report[f'phase_{phase}_total'] = {
            'fit_wall_hours_one_process_low': round(sum(lows) / 3600, 2), 'fit_wall_hours_one_process_high': round(sum(highs) / 3600, 2),
            'cpu_core_hours_low_2_threads': round(2 * sum(lows) / 3600, 2), 'cpu_core_hours_high_2_threads': round(2 * sum(highs) / 3600, 2),
            'data_load_wall_hours_at_smoke_speed_24_processes': round(loads / 3600, 2)}
    report['notes'] = ['Fit seconds are at the speed of the stored runs (machine as free as on 2026-10-09).',
                       'The smoke test ran on a machine at full CPU load; see smoke_L0_wall_over_stored_L0_wall for the slowdown observed.',
                       'With PARALLEL=2 the wall clock is roughly half of the one-process figure if two cores are free per process.',
                       'High bound = every non-L0 configuration costs as much, relative to L0, as the one timed configuration on one small job.']
    L.write_json_new(out_path, report)
    print(json.dumps(report, indent=1), flush=True)
    log('WROTE', out_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
