"""Tables behind TUNING_PROPOSAL.md, computed from files only (no fit, no target read).

  tuning_family_ranking.csv  - the sixteen families ranked by the development scores reported in the manuscript
  tuning_cost_estimate.json  - GPU-time bounds of the deep grid and CPU-time reference numbers for LightGBM

    python tuning_tables.py        # rewrites both derived tables
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import t24_common as C

COMPARISON = C.STAGE4 / 'two_dataset_comparisons_v1' / '20261009_225342' / 'comparison.csv'
FORWARD = C.RESEARCH / 'stage3' / 'forward_validation_runner' / 'runs' / 'run_v1'
LGB_FAMILY = 'full_meter_lgb_standard_clock_context_cap9999'
LGB_ORIGINS = {'2016-06-01': 'first_seed', '2016-07-01': 'pilot_july', '2016-08-01': 'first_seed'}
CU_RUN = C.RESEARCH / 'external_candidates' / 'cu_bems' / 'external_runs' / 'run_v1'
REL = lambda p: str(p).replace(str(C.RESEARCH), 'R').replace(chr(92), '/')


def ranking():
    facts = C.read_json(C.HERE / 'family_facts.json')['families']
    with COMPARISON.open(encoding='utf-8-sig', newline='') as f:
        lgb = next(r for r in csv.DictReader(f) if r['method'] == 'LGB127')
    ref = {'main': float(lgb['main_rmsle']), 'external': float(lgb['external_rmsle'])}
    rows = [dict(family=k, paper_name=v['paper_name'], ashrae_rmsle=v['reported_equal_origin_rmsle']['main'],
                 cubems_rmsle=v['reported_equal_origin_rmsle']['external']) for k, v in facts.items()]
    for key, rank in [('ashrae_rmsle', 'ashrae_rank'), ('cubems_rmsle', 'cubems_rank')]:
        for i, r in enumerate(sorted(rows, key=lambda r: r[key]), 1):
            r[rank] = i
    for r in rows:
        r['ashrae_gain_pct_vs_LGB127'] = 100 * (ref['main'] - r['ashrae_rmsle']) / ref['main']
        r['cubems_gain_pct_vs_LGB127'] = 100 * (ref['external'] - r['cubems_rmsle']) / ref['external']
        r['mean_rank'] = (r['ashrae_rank'] + r['cubems_rank']) / 2
        r['mean_gain_pct_vs_LGB127'] = (r['ashrae_gain_pct_vs_LGB127'] + r['cubems_gain_pct_vs_LGB127']) / 2
    rows.sort(key=lambda r: (r['mean_rank'], -r['mean_gain_pct_vs_LGB127']))
    with (C.HERE / 'tuning_family_ranking.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator=chr(10)); w.writeheader(); w.writerows(rows)
    return rows, ref


def deep_cost():
    with (C.HERE / 'family_facts_jobs.csv').open(encoding='utf-8', newline='') as f:
        jobs = list(csv.DictReader(f))
    out = {}
    for family in C.load_grid():
        agg = defaultdict(float)
        for r in jobs:
            if r['family'] != family:
                continue
            ctrl, sel, refit = float(r['controller_seconds']), float(r['selection_seconds']), float(r['refit_seconds'])
            executed, chosen = int(r['selection_final_step']), int(r['selected_steps'])
            agg['jobs'] += 1; agg['recorded_seconds_one_config'] += ctrl
            # every selection fit and every refit executes all 1,000 steps at the recorded per-step speed
            agg['upper_bound_seconds_one_long_config'] += ctrl + (1000 / executed - 1) * sel + (1000 / chosen - 1) * refit
        low, high = agg['recorded_seconds_one_config'], agg['upper_bound_seconds_one_long_config']
        out[family] = {'jobs_per_config': int(agg['jobs']), 'recorded_seconds_one_config_cap200': round(low, 1),
                       'upper_bound_seconds_one_config_cap1000': round(high, 1),
                       'grid_7_new_configs_seconds': [round(7 * low, 1), round(3 * low + 4 * high, 1)],
                       'two_extra_seeds_selected_config_seconds': [round(2 * low, 1), round(2 * high, 1)]}
    return out


def lightgbm_reference():
    ashrae = {}
    for origin, stage in LGB_ORIGINS.items():
        phases = defaultdict(float)
        for meter in range(4):
            for phase in ['round_selector_20261009', 'full_refit_20261009']:
                d = FORWARD / stage / origin / 'fits' / LGB_FAMILY / f'meter{meter}' / phase
                phases[phase.rsplit('_', 1)[0]] += (d / 'receipt.json').stat().st_mtime - (d / 'fit_spec.json').stat().st_mtime
        ashrae[origin] = {k: round(v, 1) for k, v in phases.items()}
    cu = {o: C.read_json(CU_RUN / o / 'manifest.json')['elapsed_seconds'] for o in C.DATASETS['external']['origins']}
    plan = C.read_json(CU_RUN / 'manifest.json')['execution_plan']
    return {'ASHRAE_LGB127_seconds_by_origin': ashrae,
            'ASHRAE_basis': 'receipt.json mtime minus fit_spec.json mtime of each stored fit, 4 meter types summed, 2 CPU threads; '
                            'file-system timestamps, not a recorded timer: ' + REL(FORWARD) + '/<stage>/<origin>/fits/' + LGB_FAMILY,
            'ASHRAE_selector_seconds_three_origins': round(sum(v['round_selector'] for v in ashrae.values()), 1),
            'ASHRAE_refit_seconds_three_origins': round(sum(v['full_refit'] for v in ashrae.values()), 1),
            'CU_BEMS_elapsed_seconds_by_origin': cu, 'CU_BEMS_fits_per_origin': plan['fits_per_origin'],
            'CU_BEMS_basis': 'elapsed_seconds of ' + REL(CU_RUN) + '/<origin>/manifest.json; covers ' + str(plan['fits_per_origin'])
                             + ' fits per origin (5 LightGBM/XGBoost configurations x 3 load types x (1 selector + 3 seeds))'}


def main():
    rows, ref = ranking()
    deep = deep_cost(); lgb = lightgbm_reference()
    def total(families):
        g = [sum(deep[f]['grid_7_new_configs_seconds'][i] for f in families) for i in (0, 1)]
        s = [sum(deep[f]['two_extra_seeds_selected_config_seconds'][i] for f in families) for i in (0, 1)]
        return {'families': list(families), 'grid_gpu_hours_low_high': [round(v / 3600, 2) for v in g],
                'extra_seed_gpu_hours_low_high': [round(v / 3600, 2) for v in s],
                'total_gpu_hours_low_high': [round((g[i] + s[i]) / 3600, 2) for i in (0, 1)]}
    doc = {'note': 'low = every new job takes the seconds recorded for the original job of the same family, data set, origin and meter; '
                   'high = the four long-budget configurations execute all 1,000 steps in selection and refit at the recorded per-step '
                   'speed. Neither bound accounts for the slower steps of the width-128 configurations (not measurable without a GPU).',
           'LGB127_reference_rmsle': ref, 'LGB127_reference_source': REL(COMPARISON), 'deep_families': deep,
           'scenario_expected_by_revision_plan': total(['LSTM', 'TSMixer', 'PatchTST']),
           'scenario_score_based_top3': total(['LSTM', 'TSMixer', 'xLSTM_mLSTM']),
           'scenario_four_families': total(['LSTM', 'TSMixer', 'xLSTM_mLSTM', 'PatchTST']),
           'lightgbm_cpu_reference': lgb}
    (C.HERE / 'tuning_cost_estimate.json').write_text(json.dumps(doc, indent=1), encoding='utf-8')
    print('| family | ASHRAE | rank | CU-BEMS | rank | mean rank | gain vs LGB127 ASHRAE % | CU-BEMS % | mean % |')
    print('|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['family']} | {r['ashrae_rmsle']:.4f} | {r['ashrae_rank']} | {r['cubems_rmsle']:.4f} | {r['cubems_rank']} | {r['mean_rank']:.1f} | "
              f"{r['ashrae_gain_pct_vs_LGB127']:+.2f} | {r['cubems_gain_pct_vs_LGB127']:+.2f} | {r['mean_gain_pct_vs_LGB127']:+.2f} |")
    print(json.dumps({k: v for k, v in doc.items() if k.startswith('scenario') or k == 'lightgbm_cpu_reference'}, indent=1))
    print(json.dumps(deep, indent=1))


if __name__ == '__main__':
    main()
