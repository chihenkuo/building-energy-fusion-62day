"""T2-4: run the unchanged scorer score_deep.py once per (data set, family), several processes at a time, and
concatenate the parts.

    python score_all_parts.py --workers 6

Order of operations of TUNING_PROPOSAL.md, section 5: this script refuses to start without tuning_selection.csv and
without a passed reproduction verdict, and it scores every complete run (default seeds, all eight configurations of
the grid, the selected configurations), so nothing is left out.  Scoring logic is entirely in score_deep.py.
Outputs: scores/<stamp>/parts/<dataset>_<family>/ (the scorer's own outputs) and scores/<stamp>/*.csv (concatenated).
"""
import argparse
import datetime
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import t24_common as C
from t24_common import need

HERE = C.HERE


def main():
    a = argparse.ArgumentParser(); a.add_argument('--workers', type=int, default=6); x = a.parse_args()
    selection = HERE / 'tuning_selection.csv'; verdict = HERE / 'reproduction_checks' / 'reproduction_verdict.json'
    need(selection.exists(), 'No tuning_selection.csv: the selection has to exist before any grid run is scored')
    need(C.read_json(verdict)['passed'] is True, 'The reproduction rule was not passed')
    out = HERE / 'scores' / datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    (out / 'parts').mkdir(parents=True); (out / 'part_logs').mkdir()
    # slow data set first, so that the last processes to finish are short ones
    jobs = [(d, f) for d in C.DATASETS for f in sorted(C.FAMILIES, key=lambda f: f not in ('LSTM', 'TSMixer', 'xLSTM_mLSTM', 'PatchTST'))]

    def one(job):
        dataset, family = job; name = f'{dataset}_{family}'
        with (out / 'part_logs' / f'{name}.log').open('w', encoding='utf-8') as log:
            r = subprocess.run([sys.executable, '-X', 'utf8', '-u', str(HERE / 'score_deep.py'), '--include-original',
                                '--selection', str(selection), '--dataset', dataset, '--family', family,
                                '--out', str(out / 'parts' / name)], stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
        print(datetime.datetime.now().strftime('%H:%M:%S'), name, 'exit', r.returncode, flush=True)
        return name, r.returncode

    with ThreadPoolExecutor(x.workers) as pool:
        codes = dict(pool.map(one, jobs))
    bad = [k for k, v in codes.items() if v]
    need(not bad, f'Scorer failed for {bad}')
    import pandas as pd
    for name in ['scores_tidy.csv', 'scores_equal_origin.csv', 'scores_seed_summary.csv']:
        pd.concat([pd.read_csv(out / 'parts' / f'{d}_{f}' / name) for d, f in jobs], ignore_index=True).to_csv(out / name, index=False)
    receipts = [C.read_json(out / 'parts' / f'{d}_{f}' / 'score_receipt.json') for d, f in jobs]
    need({r['status'] for r in receipts} == {'COMPLETE_T2_4_DEVELOPMENT_SCORING'}, 'A part is not a complete development scoring')
    need(len({r['scorer_sha256'] for r in receipts}) == 1 and len({r['selection_file']['sha256'] for r in receipts}) == 1, 'Parts differ')
    (out / 'score_receipt.json').write_text(json.dumps({
        'status': receipts[0]['status'], 'parts': len(receipts), 'groups_scored': sum(r['groups_scored'] for r in receipts),
        'scorer_sha256': receipts[0]['scorer_sha256'], 'selection_file': receipts[0]['selection_file'],
        'incomplete_run_folders_ignored': sorted({p for r in receipts for p in r['incomplete_run_folders_ignored']}),
        'created_at': datetime.datetime.now().astimezone().isoformat(), 'launcher': Path(__file__).name,
        'launcher_sha256': C.sha256(Path(__file__)), 'development_data_only': True, 'final_test_read': False}, indent=1, ensure_ascii=False), encoding='utf-8')
    print('WROTE', out, flush=True)


if __name__ == '__main__':
    main()
