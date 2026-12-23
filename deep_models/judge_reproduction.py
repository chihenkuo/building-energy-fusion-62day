"""T2-4: apply the reproduction rule that was written in CHANGES.md (addendum of 2026-12-20, before any GPU run)
to the table saved by `check_reproduction.py --save`.

    python judge_reproduction.py reproduction_checks/<timestamp>.csv [--expected-jobs 112]

Writes reproduction_verdict.json next to the table.  Exit code 0 = the chain may continue, 1 = stop and inspect.
Nothing is trained or scored here; the script only reads the saved comparison table.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

EXACT_EVIDENCE = ['DLinear', 'LSTM', 'PatchTST', 'TFT']     # same-seed GPU repeats were identical (FAMILIES.md, Section 6)
KNOWN_NOT_REPEATABLE = ['NHITS', 'TCN']                     # same-seed GPU repeats differed (same source)
EXACT_ABS = 1e-6            # largest absolute difference of log predictions that still counts as "exact"
CLOSE_REL = 0.005           # pooled-origin RMSLE within 0.5% = "close"
NOISE_REL = 0.02            # within 2% = "run-to-run noise"; above = "differs"


def classify(max_abs, rel):
    if max_abs <= EXACT_ABS:
        return 'exact'
    if rel <= CLOSE_REL:
        return 'close'
    if rel <= NOISE_REL:
        return 'noise'
    return 'differs'


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('table', type=Path); a.add_argument('--expected-jobs', type=int, default=112)
    x = a.parse_args(argv)
    t = pd.read_csv(x.table)
    jobs = t[t.meter.astype(str) != 'all']; pooled = t[t.meter.astype(str) == 'all']
    problems = []
    if len(jobs) != x.expected_jobs:
        problems.append(f'{len(jobs)} job rows, expected {x.expected_jobs}')
    if 'smoke' in jobs and jobs.smoke.astype(str).str.lower().eq('true').any():
        problems.append('smoke runs present')
    rows = []
    for (dataset, family), g in pooled.groupby(['dataset', 'family'], sort=False):
        j = jobs[(jobs.dataset == dataset) & (jobs.family == family)]
        r = g.iloc[0]
        rel = abs(float(r.rmsle_new) - float(r.rmsle_original)) / float(r.rmsle_original)
        rows.append(dict(dataset=dataset, family=family, jobs=int(len(j)), max_abs_diff=float(j.max_abs_diff.max()),
                         bitwise_identical_jobs=int(j.prediction_sha256_equal.astype(str).str.lower().eq('true').sum()),
                         same_selected_steps_jobs=int((j.steps_new == j.steps_original).sum()),
                         rmsle_original=float(r.rmsle_original), rmsle_new=float(r.rmsle_new), relative_difference=rel,
                         cls=classify(float(j.max_abs_diff.max()), rel)))
    v = pd.DataFrame(rows)
    families = sorted(set(jobs.family))
    for (dataset, family) in [(d, f) for d in sorted(set(jobs.dataset)) for f in families]:
        if not ((v.dataset == dataset) & (v.family == family)).any():
            problems.append(f'no pooled-origin row for {dataset}/{family} (a meter type is missing)')
    for r in v.itertuples():
        if r.family in EXACT_EVIDENCE and r.cls not in ('exact', 'close'):
            problems.append(f'{r.dataset}/{r.family}: class {r.cls} (relative difference {r.relative_difference:.4%}); '
                            'this family repeated exactly before, so the wrapper is suspect')
        elif r.family not in KNOWN_NOT_REPEATABLE and r.cls == 'differs':
            problems.append(f'{r.dataset}/{r.family}: pooled-origin RMSLE differs by {r.relative_difference:.4%} (> 2%)')
    verdict = {'table': x.table.name, 'rule': {'exact_abs': EXACT_ABS, 'close_rel': CLOSE_REL, 'noise_rel': NOISE_REL,
                                               'exact_evidence_families': EXACT_EVIDENCE,
                                               'known_not_repeatable_families': KNOWN_NOT_REPEATABLE},
               'passed': not problems, 'problems': problems, 'families': v.to_dict('records')}
    out = x.table.with_name('reproduction_verdict.json')
    out.write_text(json.dumps(verdict, indent=1), encoding='utf-8')
    with pd.option_context('display.width', 220, 'display.max_columns', 20, 'display.float_format', '{:.6g}'.format):
        print(v.to_string(index=False))
    print('REPRODUCTION_PASSED' if not problems else 'REPRODUCTION_NEEDS_INSPECTION: ' + ' | '.join(problems), flush=True)
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
