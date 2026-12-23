"""Replay check of the LightGBM grid wrapper: configuration L0 must reproduce the stored LGB127 development fits.

    python check_replay.py [--root smoke] [--out DIR]

For every finished L0 job below the root the new files are compared with the stored originals:
  selector (seed 20261009)  selected rounds, evaluated rounds, the whole validation curve, SHA-256 of model.txt
  refit                     log predictions of the same seed (largest absolute difference, number of differing rows),
                            SHA-256 of model.txt (and, ASHRAE, of the prediction file)
  CU-BEMS, when the three seeds of a load type exist: mean of the three seeds against reference.csv.gz (the stored
  LGB127 'reference' of CU-BEMS is that mean, run_external.py l. 177-190).
Stored originals
  ASHRAE   one seed only (20261009): the files listed in R/stage3/local_calendar_temperature/release_v1.json, i.e.
           R/stage3/forward_validation_runner/runs/run_v1/{pilot_july,first_seed}/<origin>/fits/<ANCHOR>/meter<M>/
           {round_selector,full_refit}_20261009/.  Seeds 20261010 / 20261011 have no stored counterpart.
  CU-BEMS  R/external_candidates/cu_bems/external_runs/run_v1/<origin>/lgb_127_context/: <Group>_selector/,
           <Group>_seed<S>/ (models and receipts), seed<S>.csv.gz (predictions of all load types), fixed_rounds.json.
Only prediction, model, curve and receipt files are opened; no target.

Outputs in a new folder (default <root>/replay_check/<stamp>/): replay_check.csv, replay_check.json.
Exit code 0 if every comparison has identical rounds and a largest absolute difference of at most 1e-9
(verdict 'exact' = 0.0 and identical model file, 'float_noise' otherwise), 1 if anything differs, 2 if nothing to check.
"""
import sys

sys.dont_write_bytecode = True

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

import lgb_common as L
from lgb_common import log, need

TOLERANCE = 1e-9
MAIN_INVENTORY = L.RESEARCH / 'stage3' / 'local_calendar_temperature' / 'release_v1.json'
MAIN_INVENTORY_SHA = '3a2893455653cfbc35e9d5387990fdf26bfe5467a84be2bbcd95d3f700fe8f7d'   # same pin as ../score_deep.py
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']


def curve_of(folder):
    return json.loads((folder / 'training_curve.json').read_text(encoding='utf-8'))['valid_0']['rmsle_clipped']


def verdict(rounds_equal, diff, model_equal):
    if not rounds_equal or diff is None or not diff <= TOLERANCE:
        return 'DIFFERS'
    return 'exact' if diff == 0.0 and model_equal else 'float_noise'


def stored_main(origin, meter):
    need(L.sha256(MAIN_INVENTORY) == MAIN_INVENTORY_SHA, 'Changed reference inventory')
    item = [r for r in L.read_json(MAIN_INVENTORY)['references'] if r['origin'] == origin and r['meter'] == meter]
    need(len(item) == 1, 'No single stored LGB127 forecast')
    prediction = Path(item[0]['path'])
    need(L.sha256(prediction) == item[0]['sha256'] and prediction.parent.name == f'full_refit_{L.SELECTOR_SEED}', 'Changed stored forecast')
    return prediction.parent.parent / f'round_selector_{L.SELECTOR_SEED}', prediction.parent, prediction


def compare_selector(new, old_rounds, old_evaluated, old_curve, old_model_sha):
    result = L.read_json(new / L.RESULT)
    curve = curve_of(new)
    same_length = len(curve) == len(old_curve)
    diff = float(np.max(np.abs(np.asarray(curve) - np.asarray(old_curve)))) if same_length else None
    model_equal = L.sha256(new / 'model.txt') == old_model_sha
    rounds_equal = result['selected_rounds'] == old_rounds and result['evaluated_rounds'] == old_evaluated
    return dict(check='selector', rounds_new=result['selected_rounds'], rounds_stored=old_rounds, rounds_equal=rounds_equal,
                evaluated_rounds_new=result['evaluated_rounds'], evaluated_rounds_stored=old_evaluated, rows=len(curve),
                max_abs_diff=diff, rows_differing=int(np.sum(np.asarray(curve) != np.asarray(old_curve))) if same_length else None,
                model_sha256_equal=model_equal, file_sha256_equal=None,       # curve file identity is filled in by the caller
                verdict=verdict(rounds_equal, diff, model_equal))


def compare_values(check, new_values, old_values, rounds_new, rounds_stored, model_equal, file_equal):
    need(len(new_values) == len(old_values), 'Row counts differ')
    d = np.abs(np.asarray(new_values, dtype='float64') - np.asarray(old_values, dtype='float64'))
    diff = float(d.max())
    rounds_equal = rounds_new == rounds_stored
    return dict(check=check, rounds_new=rounds_new, rounds_stored=rounds_stored, rounds_equal=rounds_equal,
                evaluated_rounds_new=None, evaluated_rounds_stored=None, rows=len(d), max_abs_diff=diff,
                rows_differing=int((d != 0).sum()), model_sha256_equal=model_equal, file_sha256_equal=file_equal,
                verdict=verdict(rounds_equal, diff, model_equal))


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root', type=Path, default=L.HERE / 'smoke')
    a.add_argument('--out', type=Path, default=None)
    x = a.parse_args(argv)
    root = L.check_root(x.root)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out = (x.out if x.out is not None else root / 'replay_check' / stamp).resolve()
    need(L.HERE in out.parents and not out.exists(), f'Output must be a new folder inside {L.HERE}')
    jobs = [j for j in L.discover(root) if j['config'] == L.FROZEN_CONFIG and j['finished']]
    rows, external_seeds = [], {}
    for j in jobs:
        dataset, origin, meter, seed, new = j['dataset'], j['origin'], j['meter'], j['seed'], j['path']
        base = dict(dataset=dataset, origin=origin, meter=meter, group=L.group_name(dataset, meter), phase=j['phase'], seed=seed)
        result = L.read_json(new / L.RESULT)
        need(result['is_frozen_configuration'] is True and result['parameters_changed_vs_frozen_LGB127'] == [], 'Not an L0 job')
        if dataset == 'main':
            old_selector, old_refit, old_prediction = stored_main(origin, meter)
            old_frozen = L.read_json(old_selector / 'frozen_rounds.json')
            if j['phase'] == 'selector':
                rows.append({**base, **compare_selector(new, old_frozen['rounds'], old_frozen['evaluated_rounds'], curve_of(old_selector),
                                                         L.sha256(old_selector / 'model.txt'))})
                rows[-1]['file_sha256_equal'] = L.sha256(new / 'training_curve.json') == L.sha256(old_selector / 'training_curve.json')
            elif seed == L.SELECTOR_SEED:
                mine = pd.read_parquet(new / L.PREDICTIONS['main'])
                stored = pd.read_parquet(old_prediction)
                need(list(mine.columns) == META + ['prediction_log'] and list(stored.columns) == list(mine.columns), 'Schema differs')
                pd.testing.assert_frame_equal(mine[META], stored[META], check_exact=True)
                need(mine.prediction_log.dtype == stored.prediction_log.dtype, 'Prediction dtype differs')
                rows.append({**base, **compare_values('refit', mine.prediction_log.to_numpy(), stored.prediction_log.to_numpy(),
                                                      result['frozen_rounds'], L.read_json(old_refit / 'receipt.json')['rounds'],
                                                      L.sha256(new / 'model.txt') == L.sha256(old_refit / 'model.txt'),
                                                      L.sha256(new / L.PREDICTIONS['main']) == L.sha256(old_prediction))})
            else:
                rows.append({**base, 'check': 'refit', 'verdict': 'no_stored_counterpart_for_this_seed'})
        else:
            group = L.EXT_GROUPS[meter]
            family = L.EXT_RUN / origin / L.EXT_REFERENCE
            old_rounds = L.read_json(family / 'fixed_rounds.json')[group]
            if j['phase'] == 'selector':
                old = family / f'{group}_selector'
                receipt = L.read_json(old / 'receipt.json')
                need(receipt['rounds'] == old_rounds and L.sha256(old / 'model.txt') == receipt['model_sha256'], 'Stored selector inconsistent')
                rows.append({**base, **compare_selector(new, old_rounds, receipt['evaluated_rounds'], curve_of(old), receipt['model_sha256'])})
                rows[-1]['file_sha256_equal'] = L.sha256(new / 'training_curve.json') == L.sha256(old / 'training_curve.json')
            else:
                old = family / f'{group}_seed{seed}'
                receipt = L.read_json(old / 'receipt.json')
                mine = pd.read_csv(new / L.PREDICTIONS['external'], float_precision='round_trip')
                stored = pd.read_csv(family / f'seed{seed}.csv.gz', float_precision='round_trip').set_index('row_id')
                need(list(mine.columns) == ['row_id', 'prediction_log'] and mine.row_id.is_unique, 'Schema differs')
                old_values = stored.loc[mine.row_id, 'prediction_log'].to_numpy()
                rows.append({**base, **compare_values('refit', mine.prediction_log.to_numpy(), old_values, result['frozen_rounds'],
                                                      receipt['rounds'], L.sha256(new / 'model.txt') == receipt['model_sha256'], None)})
                external_seeds.setdefault((origin, meter), {})[seed] = mine
    for (origin, meter), per_seed in sorted(external_seeds.items()):
        if sorted(per_seed) != list(L.SEEDS):
            continue
        ids = per_seed[L.SEEDS[0]].row_id.to_numpy()
        need(all(np.array_equal(per_seed[s].row_id.to_numpy(), ids) for s in L.SEEDS), 'Seed files cover different rows')
        mean = np.mean([per_seed[s].prediction_log.to_numpy(np.float64) for s in L.SEEDS], axis=0)     # as run_external.py l. 189-190
        reference = pd.read_csv(L.EXT_RUN / origin / 'reference.csv.gz', float_precision='round_trip').set_index('row_id')
        row = compare_values('mean_of_3_seeds_vs_reference.csv.gz', mean, reference.loc[ids, 'prediction_log'].to_numpy(), None, None, True, None)
        row['verdict'] = 'exact' if row['max_abs_diff'] == 0.0 else ('float_noise' if row['max_abs_diff'] <= TOLERANCE else 'DIFFERS')
        row['rounds_equal'] = row['model_sha256_equal'] = None           # not applicable to a mean of three forecasts
        rows.append({'dataset': 'external', 'origin': origin, 'meter': meter, 'group': L.EXT_GROUPS[meter], 'phase': 'refit',
                     'seed': 'mean_of_3_seeds', **row})
    if not rows:
        log('Nothing to check: no finished L0 job under', root)
        return 2
    table = pd.DataFrame(rows, columns=['dataset', 'origin', 'meter', 'group', 'phase', 'seed', 'check', 'rounds_new', 'rounds_stored',
                                        'rounds_equal', 'evaluated_rounds_new', 'evaluated_rounds_stored', 'rows', 'max_abs_diff',
                                        'rows_differing', 'model_sha256_equal', 'file_sha256_equal', 'verdict'])
    out.mkdir(parents=True)
    table.to_csv(out / 'replay_check.csv', index=False)
    compared = table[table.verdict != 'no_stored_counterpart_for_this_seed']
    summary = {'root': L.rel(root), 'comparisons': len(compared), 'verdicts': compared.verdict.value_counts().to_dict(),
               'largest_abs_difference_overall': None if compared.max_abs_diff.dropna().empty else float(compared.max_abs_diff.max()),
               'jobs_without_stored_counterpart': int((table.verdict == 'no_stored_counterpart_for_this_seed').sum()),
               'by_dataset': {d: {'comparisons': int((compared.dataset == d).sum()),
                                  'largest_abs_difference': None if not (compared.dataset == d).any() else float(compared[compared.dataset == d].max_abs_diff.max()),
                                  'all_rounds_equal': bool(compared[(compared.dataset == d) & compared.rounds_equal.notna()].rounds_equal.all()),
                                  'all_model_files_identical': bool(compared[(compared.dataset == d) & compared.model_sha256_equal.notna()].model_sha256_equal.all())}
                              for d in L.DATASETS if (compared.dataset == d).any()},
               'tolerance': TOLERANCE, 'targets_opened': False, 'checker_sha256': L.sha256(Path(__file__)),
               'created_at': datetime.datetime.now().astimezone().isoformat()}
    L.write_json_new(out / 'replay_check.json', summary)
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 500):
        print(table.drop(columns=['group']).to_string(index=False), flush=True)
    print(json.dumps(summary, indent=1), flush=True)
    log('WROTE', out)
    return 0 if (compared.verdict.isin(['exact', 'float_noise'])).all() else 1


if __name__ == '__main__':
    sys.exit(main())
