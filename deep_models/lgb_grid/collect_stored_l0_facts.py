"""Facts of the stored LGB127 (= L0) development fits, read from their receipts (no prediction, target or score).

    python collect_stored_l0_facts.py        # writes verification/stored_L0_facts.csv (new file, never overwritten)

One row per job: fit rows and early-stopping rows of the round selector, selected and evaluated rounds, fit rows of the
refit.  For ASHRAE the row counts of the whole 28-day block and of the jointly sampled early-stopping set are added
(parquet metadata of the stored prepared origin).  These are the numbers behind the remark in CHANGES.md that the
ASHRAE validation metric of one meter type rests on a sample of the 28-day block.
"""
import sys

sys.dont_write_bytecode = True

import csv
from pathlib import Path

import pyarrow.parquet as pq

import lgb_common as L

MAIN_INVENTORY = L.RESEARCH / 'stage3' / 'local_calendar_temperature' / 'release_v1.json'


def main():
    out = L.HERE / 'verification' / 'stored_L0_facts.csv'
    L.need(not out.exists(), 'Existing output; no overwrite')
    rows = []
    references = L.read_json(MAIN_INVENTORY)['references']
    for origin in L.DATASETS['main']['origins']:
        for meter in L.DATASETS['main']['meters']:
            item = [r for r in references if r['origin'] == origin and r['meter'] == meter][0]
            refit = Path(item['path']).parent
            selector = refit.parent / f'round_selector_{L.SELECTOR_SEED}'
            prepared = refit.parents[3] / 'prepared'
            s, f, r = (L.read_json(selector / 'fit_spec.json'), L.read_json(selector / 'frozen_rounds.json'),
                       L.read_json(refit / 'fit_spec.json'))
            rows.append(dict(dataset='main', origin=origin, meter=meter, group=f'meter{meter}', selector_fit_rows=s['train_rows'],
                             selector_early_stopping_rows=s['inner_es_rows'], selected_rounds=f['rounds'],
                             evaluated_rounds=f['evaluated_rounds'], refit_fit_rows=r['train_rows'],
                             rows_28day_block_all_meter_types=pq.ParquetFile(prepared / 'inner_es_raw_metadata.parquet').metadata.num_rows,
                             rows_sampled_block_all_meter_types=pq.ParquetFile(prepared / 'inner_es_metadata.parquet').metadata.num_rows,
                             num_leaves=s['parameters']['num_leaves'], learning_rate=s['parameters']['learning_rate'],
                             selector_seed=s['parameters']['random_state']))
    for origin in L.DATASETS['external']['origins']:
        for meter in L.DATASETS['external']['meters']:
            group = L.EXT_GROUPS[meter]
            folder = L.EXT_RUN / origin / L.EXT_REFERENCE
            s, c = L.read_json(folder / f'{group}_selector' / 'fit_spec.json'), L.read_json(folder / f'{group}_selector' / 'receipt.json')
            r = L.read_json(folder / f'{group}_seed{L.SELECTOR_SEED}' / 'fit_spec.json')
            rows.append(dict(dataset='external', origin=origin, meter=meter, group=group, selector_fit_rows=s['train_rows'],
                             selector_early_stopping_rows=s['evaluation_rows'], selected_rounds=c['rounds'],
                             evaluated_rounds=c['evaluated_rounds'], refit_fit_rows=r['train_rows'],
                             rows_28day_block_all_meter_types='', rows_sampled_block_all_meter_types='',
                             num_leaves=s['parameters']['num_leaves'], learning_rate=s['parameters']['learning_rate'],
                             selector_seed=s['parameters']['random_state']))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator=chr(10))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row, flush=True)
    L.log('WROTE', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
