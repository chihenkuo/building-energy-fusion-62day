"""Prepare development rolling-origin IDs using metadata only; fit no model."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
SEED = 20261009


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def summarize(df, fit_keys):
    keys = df.building_id.astype('int64') * 4 + df.meter.astype('int64')
    cold = ~keys.isin(fit_keys)
    return dict(rows=len(df), first=str(df.timestamp.min()), last=str(df.timestamp.max()),
                building_meter_pairs=int(keys.nunique()),
                cold_start_rows=int(cold.sum()), cold_start_pairs=int(keys[cold].nunique()),
                meter_counts={str(k): int(v) for k, v in df.meter.value_counts().sort_index().items()},
                cold_start_meter_counts={str(k): int(v) for k, v in df.loc[cold, 'meter'].value_counts().sort_index().items()})


def main():
    destination = HERE / 'origins_v1'
    if destination.exists():
        raise RuntimeError('Refusing to overwrite existing split directory')
    protocol = {
        'purpose': 'Training-period rolling-origin DEVELOPMENT robustness and honest future-block base predictions; not untouched testing.',
        'proposed_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'context': 'Method design has already used July-August and stage1 September-October. These earlier-month backtests are retrospective development evidence; they cannot restore an untouched confirmation.',
        'origin_definitions': [
            {'name': 'fit_01_02_es_03_score_04', 'fit_months': [1, 2], 'early_stop_month': 3, 'score_month': 4},
            {'name': 'fit_01_03_es_04_score_05', 'fit_months': [1, 2, 3], 'early_stop_month': 4, 'score_month': 5},
            {'name': 'fit_01_04_es_05_score_06', 'fit_months': [1, 2, 3, 4], 'early_stop_month': 5, 'score_month': 6}
        ],
        'fit_rows': 'Exact subset by month of immutable stage1 cleaned training IDs. No extra labels for profiles or encodings.',
        'early_stop_rows': 'Up to 300000 rows drawn without replacement from the entire raw early-stop month, fixed seed 20261009 + score month, then sorted by original_row_id. Identical IDs for every model at an origin.',
        'score_rows': 'Every raw row of the score month, retaining zeros, legacy bad-building rows and unseen pairs.',
        'availability': 'Parameter fitting uses only fit months; early stopping uses only the following month; score month is strictly later than both. Observed weather up to each prediction timestamp is allowed; no score target feedback.',
        'refitting': 'Rebuild all target-derived statistics, ridge priors, encodings, imputers and model coefficients for each origin. Inner cross-fitting excludes each encoding month across the complete hierarchy.',
        'known_limitation': 'Legacy cleaning removes site0 electricity history before May20; this deliberately produces cold starts at these early origins. Report support strata and retain these evaluation rows.',
        'candidate_selection': 'Candidate/configuration registry must be separately frozen before any rolling fits; no automatic training in this split preparation.',
        'descriptive_admission_gate': 'Mean of relative RMSLE improvement within each of three origins >=1%; at least two origins improve; no origin and no pooled meter degrade >2%. Also inspect macro building scores and site-cluster uncertainty. A gate pass only warrants further development, not novelty or superiority over literature.',
        'metric': 'RMSLE = RMSE(log1p(observed native-unit reading), nonnegative clipped predicted log); pooled rows and per-meter scores, plus equal-origin relative improvements. No averaging of row RMSLE.',
        'future_tests': 'November-December2016 and2017 targets remain sealed from model performance evaluation.',
        'io_scope_of_this_script': 'Read only original_row_id,timestamp,building_id,meter,site_id from January-June cache; never read target columns or future caches.',
        'random_seed': SEED
    }
    destination.mkdir(parents=True)
    dump(destination / 'protocol.json', protocol)
    columns = ['original_row_id', 'timestamp', 'building_id', 'meter', 'site_id']
    cache = RESEARCH / 'data_cache/train_month01_06.parquet'
    metadata = pd.read_parquet(cache, columns=columns).sort_values('original_row_id').reset_index(drop=True)
    assert metadata.original_row_id.is_unique
    assert metadata.timestamp.min() >= pd.Timestamp('2016-01-01')
    assert metadata.timestamp.max() < pd.Timestamp('2016-07-01')
    clean_ids_path = RESEARCH / 'experiments/meter_models_v1/train_row_ids.npy'
    clean_ids = np.load(clean_ids_path)
    assert np.isin(clean_ids, metadata.original_row_id).all()
    month = metadata.timestamp.dt.month
    summaries = []
    for origin in protocol['origin_definitions']:
        folder = destination / origin['name']
        folder.mkdir()
        train = metadata.loc[month.isin(origin['fit_months']) & metadata.original_row_id.isin(clean_ids)]
        es_all = metadata.loc[month.eq(origin['early_stop_month'])]
        es_ids = np.random.default_rng(SEED + origin['score_month']).choice(
            es_all.original_row_id.to_numpy(), size=min(300000, len(es_all)), replace=False)
        es = es_all.loc[es_all.original_row_id.isin(es_ids)]
        score = metadata.loc[month.eq(origin['score_month'])]
        assert train.timestamp.max() < es.timestamp.min() < score.timestamp.min()
        assert es.timestamp.max() < score.timestamp.min()
        fit_keys = train.building_id.astype('int64') * 4 + train.meter.astype('int64')
        arrays = {}
        item = {'name': origin['name'], 'effective_label_availability_through': str(es_all.timestamp.max())}
        for name, frame in [('train', train), ('early_stop', es), ('score', score)]:
            ids = frame.original_row_id.to_numpy(dtype='int64')
            assert len(ids) == len(np.unique(ids))
            assert np.all(ids[:-1] < ids[1:])
            arrays[name] = ids
            path = folder / (name + '_row_ids.npy')
            np.save(path, ids)
            item[name] = summarize(frame, fit_keys)
            item[name]['id_file_sha256'] = sha(path)
        assert not np.intersect1d(arrays['train'], arrays['early_stop']).size
        assert not np.intersect1d(arrays['train'], arrays['score']).size
        assert not np.intersect1d(arrays['early_stop'], arrays['score']).size
        assert np.isin(arrays['train'], clean_ids).all()
        dump(folder / 'summary.json', item)
        summaries.append(item)
    result = {'status': 'prepared_no_models_fitted', 'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
              'metadata_columns_read': columns, 'target_columns_read': [],
              'protocol_sha256': sha(destination / 'protocol.json'), 'script_sha256': sha(Path(__file__)),
              'source_clean_id_file_sha256': sha(clean_ids_path),
              'source_metadata_cache_sha256': sha(cache), 'folds': summaries,
              'invariants': {'disjoint_within_origin': True, 'strict_time_order': True,
                             'fit_ids_subset_original_clean_sample': True, 'all_raw_score_rows_retained': True}}
    dump(destination / 'manifest.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
