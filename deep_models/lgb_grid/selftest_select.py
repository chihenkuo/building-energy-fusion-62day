"""Self-test of select_lgb_config.py on SYNTHETIC selector outputs.

    python selftest_select.py

Every number in the trees written here is fabricated by this script (a formula of the configuration and job index
plus planted special cases).  No real selector output, prediction, target or score is opened.  The test writes
selftest/select_<stamp>/ with
  case_rules/     all 24 jobs x 8 configurations with planted cases: a strict non-L0 minimum, a tie between two non-L0
                  configurations, a tie that includes L0, all eight equal, a minimum by one unit in the last place,
                  a selector that reached the round cap
  case_missing/   one selector absent: the selection must be refused, and be possible only with --allow-partial
  case_all_L0/    L0 smallest everywhere: its selection file is the test input of score_lgb_grid.py --test-mode
  selftest_result.json    every check with PASS / FAIL
Exit code 0 only if every check passes.
"""
import sys

sys.dont_write_bytecode = True

import csv
import datetime
import json
import math
from pathlib import Path

import lgb_common as L
import select_lgb_config as S

GRID = L.load_grid()
GRID_SHA = L.sha256(L.GRID_FILE)
JOBS = [(d, o, m) for d, v in L.DATASETS.items() for o in v['origins'] for m in v['meters']]


def fake_selector(root, dataset, origin, meter, config, metric, rounds, capped=False):
    folder = L.job_dir(root, dataset, origin, meter, config, 'selector', L.SELECTOR_SEED)
    folder.mkdir(parents=True)
    length = L.CAP if capped else rounds + L.PATIENCE
    history = [metric + 0.5 / (i + 1) if i < rounds - 1 else metric if i == rounds - 1 else metric + 0.001 for i in range(length)]
    (folder / 'training_curve.json').write_text(json.dumps({'valid_0': {'rmsle_clipped': history}}), encoding='utf-8')
    (folder / 'receipt.json').write_text(json.dumps({'status': 'COMPLETED_SELECTOR', 'seed': L.SELECTOR_SEED, 'rounds': rounds}), encoding='utf-8')
    names = ['training_curve.json', 'receipt.json']
    if dataset == 'main':
        (folder / 'frozen_rounds.json').write_text(json.dumps({'family': L.family_name(config), 'meter': meter, 'origin': origin,
                                                              'rounds': rounds, 'evaluated_rounds': length,
                                                              'source': 'earliest_minimum_ES60_cap9999', 'prior_origins': []}), encoding='utf-8')
        names.append('frozen_rounds.json')
    result = dict(status=L.SELECTOR_STATUS, SYNTHETIC=True, dataset=dataset, origin=origin, meter=meter, config=config, phase='selector',
                  seed=L.SELECTOR_SEED, grid_values=GRID[config], grid_sha256=GRID_SHA, cap=L.CAP, patience=L.PATIENCE,
                  selected_rounds=rounds, evaluated_rounds=length, reached_cap=capped,
                  validation_rmsle_clipped_at_selected_round=metric, files={n: L.sha256(folder / n) for n in names})
    L.write_json_new(folder / L.RESULT, result)


def build(root, planted, skip=(), capped=()):
    """planted: {job: {config: metric}} overriding the default formula (default: L0 smallest, strictly increasing)."""
    root.mkdir(parents=True)
    (root / 'SYNTHETIC_NOT_A_RESULT.txt').write_text('Fabricated selector outputs for selftest_select.py.' + chr(10), encoding='utf-8')
    expected = {}
    for j, job in enumerate(JOBS):
        metrics = {c: 1.0 + 0.01 * i + 0.001 * j for i, c in enumerate(L.CONFIGS)}
        metrics.update(planted.get(job, {}))
        for i, config in enumerate(L.CONFIGS):
            if (job, config) in skip:
                continue
            fake_selector(root, *job, config, metrics[config], rounds=9990 if (job, config) in capped else 50 + 7 * i + j,
                          capped=(job, config) in capped)
        present = {c: v for c, v in metrics.items() if (job, c) not in skip}
        best = None
        for config in L.CONFIGS:                      # independent statement of the rule: strictly smaller wins, first wins ties
            if config in present and (best is None or present[config] < present[best]):
                best = config
        expected[job] = best
    return expected


def read_selection(path):
    with path.open(encoding='utf-8', newline='') as f:
        return {(r['dataset'], r['origin'], int(r['meter'])): r for r in csv.DictReader(f)}


def main():
    base = L.HERE / 'selftest' / ('select_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    checks = []

    def check(name, ok, detail=''):
        checks.append({'check': name, 'result': 'PASS' if ok else 'FAIL', 'detail': str(detail)})
        L.log('PASS' if ok else 'FAIL', name, detail)

    def raises(function):
        try:
            function()
        except ValueError as exc:
            return str(exc)
        return None

    a, b, c, d, e, f = (('main', '2016-06-01', 0), ('main', '2016-07-01', 1), ('external', '2019-04-01', 2),
                        ('external', '2019-10-01', 0), ('main', '2016-08-01', 3), ('external', '2019-01-01', 1))
    low = 0.5
    planted = {a: {'L5': low},                                   # strict non-L0 minimum
               b: {'L2': low, 'L5': low},                        # tie between two non-L0 configurations -> L2
               c: {'L0': low, 'L7': low},                        # tie that includes L0 -> L0
               d: {k: low for k in L.CONFIGS},                   # all equal -> L0
               e: {'L0': low, 'L7': math.nextafter(low, 0.0)},   # L7 smaller by one unit in the last place -> L7
               f: {'L3': low}}                                   # the selected selector reached the cap
    # ---- case_rules -----------------------------------------------------------------------------------------
    root = base / 'case_rules'
    expected = build(root, planted, capped={(f, 'L3')})
    out = root / L.SELECTION_FILE
    S.OPENED.clear()
    code = S.main(['--root', str(root), '--out', str(out)])
    got = read_selection(out) if out.exists() else {}
    check('rules: exit code 0 and one row per job', code == 0 and len(got) == len(JOBS), f'code {code}, rows {len(got)}')
    check('rules: every job selects the configuration of the independent rule',
          all(got[j]['selected_config'] == expected[j] for j in JOBS) if got else False,
          {'/'.join(map(str, j)): (got[j]['selected_config'], expected[j]) for j in (a, b, c, d, e, f)} if got else '')
    check('rules: planted cases give L5, L2, L0, L0, L7, L3',
          bool(got) and [got[j]['selected_config'] for j in (a, b, c, d, e, f)] == ['L5', 'L2', 'L0', 'L0', 'L7', 'L3'])
    check('rules: tie counts and cap flag are reported',
          bool(got) and [got[j]['configs_at_minimum'] for j in (a, b, c, d, e)] == ['1', '2', '2', '8', '1']
          and got[f]['reached_cap_L3'] == 'True' and got[f]['reached_cap_L0'] == 'False' and got[f]['selected_rounds'] == '9990')
    check('rules: metric written without rounding', bool(got) and float(got[e]['selected_validation_rmsle']) == math.nextafter(low, 0.0))
    opened = root / (out.stem + '_opened_files.csv')
    listed = [r for r in csv.DictReader(opened.open(encoding='utf-8', newline=''))] if opened.exists() else []
    files_expected = sum(4 if j[0] == 'main' else 3 for j in JOBS) * len(L.CONFIGS)
    check('rules: only selector files were opened', len(listed) == files_expected
          and all(r['file_relative_to_root'].split('/')[-2] == S.SELECTOR_FOLDER for r in listed), f'{len(listed)} files, expected {files_expected}')
    digest = L.sha256(out) if out.exists() else ''
    S.OPENED.clear()
    check('rules: a second run refuses to overwrite (exit 3) and leaves the file unchanged',
          S.main(['--root', str(root), '--out', str(out)]) == 3 and L.sha256(out) == digest)
    # ---- refusals ------------------------------------------------------------------------------------------
    check('refusal: real output name from a test root', raises(lambda: S.main(['--root', str(root), '--out', str(L.HERE / L.SELECTION_FILE)])) is not None)
    check('refusal: test root without --out', raises(lambda: S.main(['--root', str(root)])) is not None)
    check('refusal: output outside the test root', raises(lambda: S.main(['--root', str(root), '--out', str(base / 'x.csv')])) is not None)
    refit_file = L.job_dir(root, *a, 'L0', 'refit', L.SELECTOR_SEED) / L.RESULT
    prediction = L.job_dir(root, *a, 'L0', 'selector', L.SELECTOR_SEED) / 'predictions.parquet'
    check('refusal: reader rejects a refit folder', raises(lambda: S.read_selector_file(refit_file)) is not None)
    check('refusal: reader rejects a prediction file name', raises(lambda: S.read_selector_file(prediction)) is not None)
    # ---- case_missing ---------------------------------------------------------------------------------------
    root2 = base / 'case_missing'
    expected2 = build(root2, {a: {'L5': low}}, skip={(a, 'L5')})
    out2 = root2 / L.SELECTION_FILE
    S.OPENED.clear()
    check('missing selector: selection refused (exit 1), nothing written', S.main(['--root', str(root2), '--out', str(out2)]) == 1 and not out2.exists())
    S.OPENED.clear()
    code = S.main(['--root', str(root2), '--out', str(out2), '--allow-partial'])
    got2 = read_selection(out2) if out2.exists() else {}
    check('missing selector: --allow-partial selects among the seven that exist', code == 0 and bool(got2)
          and got2[a]['selected_config'] == expected2[a] == 'L0' and got2[a]['configs_available'] == '7' and got2[a]['val_L5'] == '')
    # ---- case_all_L0 (input of the scorer plumbing test) ------------------------------------------------------
    root3 = base / 'case_all_L0'
    expected3 = build(root3, {})
    out3 = root3 / L.SELECTION_FILE
    S.OPENED.clear()
    code = S.main(['--root', str(root3), '--out', str(out3)])
    got3 = read_selection(out3) if out3.exists() else {}
    check('all-L0 case: every job selects L0', code == 0 and len(got3) == len(JOBS) and all(r['selected_config'] == 'L0' for r in got3.values())
          and set(expected3.values()) == {'L0'})
    passed = all(x['result'] == 'PASS' for x in checks)
    L.write_json_new(base / 'selftest_result.json', {'status': 'ALL_PASS' if passed else 'FAILED', 'synthetic_numbers_only': True,
                                                     'checks': checks, 'select_lgb_config_sha256': L.sha256(L.HERE / 'select_lgb_config.py'),
                                                     'all_L0_selection_for_scorer_test': L.rel(out3),
                                                     'created_at': datetime.datetime.now().astimezone().isoformat()})
    L.log('SELFTEST', 'ALL_PASS' if passed else 'FAILED', len(checks), 'checks;', L.rel(base))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
