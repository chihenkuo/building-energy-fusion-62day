"""Assemble CHANGES.md from CHANGES_template.md: insert the date, the generated tables and numbers copied from files.

    python assemble_changes.py --date "$(date '+%F %T %z')"

Sources of the inserted values: verification/smoke_summary.md (tables), smoke/replay_check/final/replay_check.json,
cost_estimate.json, the lgb_grid_result.json files of the smoke trees, and sha256 of the delivered files.
CHANGES.md is a document, not a result: it is rewritten on every call.
"""
import sys

sys.dont_write_bytecode = True

import argparse

import lgb_common as L


def span(values, digits=0):
    return f'{min(values):.{digits}f} to {max(values):.{digits}f}'


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--date', required=True, help='output of the shell command date')
    x = a.parse_args(argv)
    text = (L.HERE / 'CHANGES_template.md').read_text(encoding='utf-8')
    replay = L.read_json(L.HERE / 'smoke' / 'replay_check' / 'final' / 'replay_check.json')
    cost = L.read_json(L.HERE / 'cost_estimate.json')
    main_cost, ext_cost = cost['datasets']['main'], cost['datasets']['external']
    results = [L.read_json(j['path'] / L.RESULT) for root in ('smoke', 'smoke_grid_admission') for j in L.discover(L.HERE / root) if j['finished']]
    models = sum((j['path'] / 'model.txt').stat().st_size for root in ('smoke', 'smoke_grid_admission')
                 for j in L.discover(L.HERE / root) if j['finished'])
    delivered = sorted(p for p in L.HERE.iterdir() if p.is_file() and p.name != 'CHANGES.md') + \
        sorted(p for p in (L.HERE / 'verification').iterdir() if p.is_file())
    hashes = ['| file | sha256 |', '|---|---|'] + [f'| `{L.rel(p)}` | `{L.sha256(p)}` |' for p in delivered]
    values = {
        'DATE': x.date,
        'SUMMARY': (L.HERE / 'verification' / 'smoke_summary.md').read_text(encoding='utf-8').rstrip(),
        'N_REPLAY': replay['comparisons'], 'VERDICTS': replay['verdicts'], 'MAXDIFF': replay['largest_abs_difference_overall'],
        'SLOW_MAIN': span(main_cost['smoke_L0_wall_over_stored_L0_wall']), 'SLOW_EXT': span(ext_cost['smoke_L0_wall_over_stored_L0_wall']),
        'PEAK_GB': max(r['peak_working_set_gb_of_process_so_far'] for r in results if r['dataset'] == 'main'),
        'N_SMOKE': len(results), 'MODEL_MB': round(models / 1e6),
        'A_LOW': cost['phase_A_total']['fit_wall_hours_one_process_low'], 'A_HIGH': cost['phase_A_total']['fit_wall_hours_one_process_high'],
        'A_CPU_LOW': cost['phase_A_total']['cpu_core_hours_low_2_threads'], 'A_CPU_HIGH': cost['phase_A_total']['cpu_core_hours_high_2_threads'],
        'C_LOW': cost['phase_C_total']['fit_wall_hours_one_process_low'], 'C_HIGH': cost['phase_C_total']['fit_wall_hours_one_process_high'],
        'C_CPU_LOW': cost['phase_C_total']['cpu_core_hours_low_2_threads'], 'C_CPU_HIGH': cost['phase_C_total']['cpu_core_hours_high_2_threads'],
        'LOAD_A': cost['phase_A_total']['data_load_wall_hours_at_smoke_speed_24_processes'],
        'R_MAIN_SEL': main_cost['ratio_used_high']['selector'], 'R_MAIN_REF': main_cost['ratio_used_high']['refit'],
        'R_EXT_SEL': ext_cost['ratio_used_high']['selector'], 'R_EXT_REF': ext_cost['ratio_used_high']['refit'],
        'R255_SEL': main_cost['stored_ratio_255_over_127']['selector'], 'R255_REF': main_cost['stored_ratio_255_over_127']['refit'],
        'HASHES': chr(10).join(hashes)}
    for key, value in values.items():
        token = f'@@{key}@@'
        L.need(token in text, f'Template has no {token}')
        text = text.replace(token, str(value))
    L.need('@@' not in text, 'Unfilled placeholder left in the template')
    (L.HERE / 'CHANGES.md').write_text(text, encoding='utf-8', newline=chr(10))
    L.log('WROTE CHANGES.md', len(text), 'characters;', len(delivered), 'files hashed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
