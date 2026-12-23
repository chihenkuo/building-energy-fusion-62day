"""Frozen metadata-only cutoff assignment. No targets, predictions or models."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
sys.dont_write_bytecode = True
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
PRIOR = RESEARCH / 'stage3/preparation'
CONFIG = HERE / 'preparation_config.json'
FREEZE = HERE / 'preparation_freeze_v2.json'
OUT = HERE / 'run_v2'
COLUMNS = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
TRAIN = RESEARCH / 'data_cache/train_month01_06.parquet'
DEV = RESEARCH / 'data_cache/dev_month07_08.parquet'
NS_HOUR = 3600000000000
EPOCH = pd.Timestamp('2016-01-01').value
READS = []


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def stat(path):
    s = Path(path).stat()
    return {'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}


def log(message):
    print(pd.Timestamp.now().isoformat(), message, flush=True)


def versions():
    return {'numpy': np.__version__, 'pandas': pd.__version__, 'pyarrow': pa.__version__,
            'python': sys.version, 'executable': sys.executable}


def freeze():
    assert not FREEZE.exists() and not OUT.exists(), 'Refusing overwrite'
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    assert config['read_columns'] == COLUMNS and config['threads'] == 1
    protected = [CONFIG, Path(__file__), PRIOR/'manifest.json',
                 PRIOR/'prepare_full_train_ids.py', PRIOR/'full_clean_train_row_ids.npy']
    frozen = {'status': 'frozen_before_assignment_or_support_results',
        'created_utc': pd.Timestamp.now(tz='UTC').isoformat(),
        'source_sha256': {str(p.relative_to(RESEARCH)): sha(p) for p in protected},
        'metadata_cache_stat': {str(p.relative_to(RESEARCH)): stat(p) for p in [TRAIN, DEV]},
        'metadata_cache_whole_file_hash_computed': False, 'versions': versions(),
        'target_values_or_predictions_decoded': False}
    dump(FREEZE, frozen)
    print(json.dumps({'status': frozen['status'], 'freeze_sha256': sha(FREEZE)}, indent=2), flush=True)


def verify(frozen, freeze_sha):
    assert sha(FREEZE) == freeze_sha
    assert versions() == frozen['versions']
    for relative, digest in frozen['source_sha256'].items():
        assert sha(RESEARCH/relative) == digest, relative
    for relative, expected in frozen['metadata_cache_stat'].items():
        assert stat(RESEARCH/relative) == expected, relative


def read_metadata(path):
    path = Path(path).resolve()
    assert path in [TRAIN.resolve(), DEV.resolve()], 'Only two authorized metadata projections'
    table = pq.read_table(path, columns=COLUMNS, use_threads=False)
    assert table.column_names == COLUMNS
    assert not set(table.column_names) & {'meter_reading', 'target_log', 'prediction'}
    READS.append({'path': str(path), 'columns': list(table.column_names), 'rows': table.num_rows})
    frame = table.to_pandas()
    assert not frame.isna().any().any()
    frame = frame.sort_values('original_row_id').reset_index(drop=True)
    assert frame.original_row_id.is_unique
    assert np.all(np.diff(frame.original_row_id.to_numpy(dtype='int64')) > 0)
    assert frame.meter.between(0, 3).all() and frame.building_id.ge(0).all()
    return frame


def hours(frame):
    ns = frame.timestamp.to_numpy(dtype='datetime64[ns]').view('int64')
    assert np.all((ns-EPOCH) % NS_HOUR == 0), 'Require exact hourly timestamps'
    return ((ns-EPOCH)//NS_HOUR).astype('int32')


def origin_hours(config):
    return np.array([(pd.Timestamp(x).value-EPOCH)//NS_HOUR
                     for x in config['train_origin_timestamps']], dtype='int32')


def assign(row_hours, origins, seed):
    counts = np.zeros(len(row_hours), dtype='uint8')
    for origin in origins:
        counts += ((row_hours >= origin) & (row_hours-origin < 1488)).astype('uint8')
    assert (counts > 0).all()
    # Integer rejection sampling; not floating-point floor or modulo sampling.
    rng = np.random.Generator(np.random.PCG64(seed))
    rank = rng.integers(low=0, high=counts.astype('int64'), dtype='int64')
    original_rank = rank.copy()
    selected = np.full(len(row_hours), -1, dtype='int8')
    for index, origin in enumerate(origins):
        valid = (row_hours >= origin) & (row_hours-origin < 1488)
        take = valid & (rank == 0) & (selected == -1)
        selected[take] = index
        rank[valid] -= 1
    assert (selected >= 0).all()
    lead = row_hours - origins[selected]
    assert (lead >= 0).all() and (lead < 1488).all()
    return selected, lead.astype('uint16'), counts, original_rank


def metadata_hash(frame):
    h = hashlib.sha256(b'metadata-v1:ordered-columns-int64le;timestamp-nanoseconds;row-id-sorted\n')
    column_hashes = {}
    for column in COLUMNS:
        values = (frame[column].to_numpy(dtype='datetime64[ns]').view('int64')
                  if column == 'timestamp' else frame[column].to_numpy(dtype='int64'))
        blob = np.ascontiguousarray(values, dtype='<i8').tobytes()
        h.update(column.encode('utf-8') + b'\0' + blob)
        column_hashes[column] = hashlib.sha256(blob).hexdigest()
    return {'sha256': h.hexdigest(), 'column_sha256_int64le': column_hashes}


def history_support(train, row_hours, origins):
    pairs = train.building_id.to_numpy(dtype='int32')*4 + train.meter.to_numpy(dtype='int32')
    width = int(pairs.max()) + 1
    unique = np.unique(pairs)
    counts = np.zeros((len(origins), width), dtype='uint32')
    first = np.full((len(origins), width), -1, dtype='int32')
    last = np.full((len(origins), width), -1, dtype='int32')
    records = []
    for index, cutoff in enumerate(origins):
        mask = row_hours < cutoff  # STRICT. No at-origin row can enter history.
        p, t = pairs[mask], row_hours[mask]
        counts[index] = np.bincount(p, minlength=width).astype('uint32')
        low = np.full(width, np.iinfo('int32').max, dtype='int32')
        high = np.full(width, -1, dtype='int32')
        np.minimum.at(low, p, t)
        np.maximum.at(high, p, t)
        supported = counts[index] > 0
        first[index, supported] = low[supported]
        last[index, supported] = high[supported]
        assert np.all(last[index, supported] < cutoff)
        assert int(counts[index].sum()) == int(mask.sum())
        for pair in unique:
            records.append({'origin_index': index, 'origin_hours_since_jan1': int(cutoff),
                'building_id': int(pair)//4, 'meter': int(pair)%4,
                'eligible_prior_rows': int(counts[index, pair]),
                'first_prior_hour_since_jan1': int(first[index, pair]),
                'last_prior_hour_since_jan1': int(last[index, pair]),
                'history_nonempty': bool(supported[pair])})
    return pairs, counts, first, last, records


def support_tables(label, origin_index, lead, meter, history_n, pairs, origins):
    day = lead.astype('int32')//24
    idx = (origin_index.astype('int32')*62 + day)*4 + meter
    total = np.bincount(idx, minlength=7*62*4)
    nonempty = np.bincount(idx, weights=(history_n > 0), minlength=7*62*4).astype('int64')
    calendar = np.bincount(idx, weights=(origin_index > 0), minlength=7*62*4).astype('int64')
    records = []
    for o in range(7):
        for d in range(62):
            for m in range(4):
                k = (o*62+d)*4+m
                records.append({'origin_index': o, 'horizon_day': d+1, 'meter': m,
                    'rows': int(total[k]), 'origin_after_jan1_rows': int(calendar[k]),
                    'actual_pair_history_nonempty_rows': int(nonempty[k]),
                    'actual_pair_history_empty_rows': int(total[k]-nonempty[k])})
    pd.DataFrame(records).to_csv(OUT/f'{label}_origin_day_meter_support.csv', index=False)
    hourly = pd.DataFrame({'hour': lead.astype('int32')*4+meter,
                          'has_history': history_n > 0}).groupby('hour').has_history.agg(['size','sum']).reset_index()
    hourly['meter'] = hourly.hour%4
    hourly['horizon_hours'] = hourly.hour//4
    hourly.rename(columns={'size':'rows','sum':'actual_pair_history_nonempty_rows'}).drop(columns='hour').to_csv(
        OUT/f'{label}_hour_meter_support.csv', index=False)
    tail = {}
    for daynum in (61, 62):
        mask = day == daynum-1
        tail[str(daynum)] = {'rows': int(mask.sum()),
            'origin_after_jan1_rows': int(np.count_nonzero(mask & (origin_index > 0))),
            'actual_pair_history_nonempty_rows': int(np.count_nonzero(mask & (history_n > 0))),
            'actual_pair_history_empty_rows': int(np.count_nonzero(mask & (history_n == 0))),
            'building_meter_pairs': int(np.unique(pairs[mask]).size),
            'supported_building_meter_pairs': int(np.unique(pairs[mask & (history_n > 0)]).size),
            'per_meter_rows': {str(m): int(np.count_nonzero(mask & (meter == m))) for m in range(4)}}
    return {'rows': len(lead), 'minimum_lead_hours': int(lead.min()), 'maximum_lead_hours': int(lead.max()),
        'distinct_lead_hours': int(np.unique(lead).size), 'origin_after_jan1_rows': int(np.count_nonzero(origin_index > 0)),
        'actual_pair_history_nonempty_rows': int(np.count_nonzero(history_n > 0)),
        'actual_pair_history_empty_rows': int(np.count_nonzero(history_n == 0)),
        'origin_counts': {str(o): int(np.count_nonzero(origin_index == o)) for o in range(7)},
        'day61_day62': tail}


def synthetic_checks(config):
    origins = origin_hours(config)
    t = np.array([0, 743, 744, 1439, 1440, 1487, 1488, 2184, 2904, 3648, 3660, 4367], dtype='int32')
    selected, lead, counts, rank = assign(t, origins, config['seed'])
    for i, hour in enumerate(t):
        valid = [j for j, origin in enumerate(origins) if 0 <= hour-origin < 1488]
        assert counts[i] == len(valid) and selected[i] == valid[rank[i]]
        assert lead[i] == hour-origins[selected[i]]
    other = assign(t, origins, config['seed'])
    for a, b in zip((selected, lead, counts, rank), other):
        np.testing.assert_array_equal(a, b)
    # Exact boundary: at-cutoff and later rows excluded from historical support.
    tiny = pd.DataFrame({'building_id':[10,10,10,11], 'meter':[0,0,0,0]})
    p,c,first,last,_ = history_support(tiny, np.array([743,744,745,744], dtype='int32'),
                                      np.array([0,744,746], dtype='int32'))
    assert c[1,40] == 1 and c[1,44] == 0 and last[1,40] == 743
    assert c[2,40] == 3 and c[2,44] == 1
    poison = tiny.copy(); poison['target_log'] = [1e10, np.nan, -1e10, 42]
    pp,cc,ff,ll,_ = history_support(poison, np.array([743,744,745,744], dtype='int32'),
                                     np.array([0,744,746], dtype='int32'))
    for a,b in [(p,pp),(c,cc),(first,ff),(last,ll)]: np.testing.assert_array_equal(a,b)
    assert not (0 <= 1488-origins[0] < 1488) and 0 <= 1487-origins[0] < 1488
    return {'status':'passed', 'manual_valid_origin_and_selected_rank_oracle':True,
        'same_seed_repeat_exact':True, 'hour1487_allowed_1488_excluded':True,
        'strict_before_cutoff_not_at_or_later':True, 'different_pairs_separated':True,
        'synthetic_target_poison_irrelevant_to_metadata_support':True}


def run():
    assert FREEZE.exists() and not OUT.exists(), 'Freeze first; preserve existing outputs'
    freeze_blob = FREEZE.read_bytes(); freeze_sha = hashlib.sha256(freeze_blob).hexdigest()
    frozen = json.loads(freeze_blob)
    verify(frozen, freeze_sha)
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    assert config['seed'] == 20261009 and config['read_columns'] == COLUMNS
    OUT.mkdir()
    started = time.perf_counter()
    try:
        checks = {'synthetic': synthetic_checks(config)}
        dump(OUT/'synthetic_checks.json', checks['synthetic'])
        log('Load exact fullclean IDs, then five-column Jan-Jun metadata projection')
        prior_manifest = json.loads((PRIOR/'manifest.json').read_text(encoding='utf-8'))
        ids = np.load(PRIOR/'full_clean_train_row_ids.npy', allow_pickle=False)
        assert len(ids) == config['expected_full_clean_train_rows'] and np.all(np.diff(ids)>0)
        assert sha(PRIOR/'full_clean_train_row_ids.npy') == prior_manifest['artifacts_sha256']['full_clean_train_row_ids.npy']
        raw = read_metadata(TRAIN)
        assert len(raw) == config['expected_raw_train_rows']
        assert raw.timestamp.min() == pd.Timestamp('2016-01-01') and raw.timestamp.max() == pd.Timestamp('2016-06-30 23:00')
        raw_projection = metadata_hash(raw)
        assert raw_projection['sha256'] == prior_manifest['raw_metadata_projection_sha256']
        raw_ids = raw.original_row_id.to_numpy(dtype='int64')
        positions = np.searchsorted(raw_ids, ids)
        assert np.array_equal(raw_ids[positions], ids)
        train = raw.iloc[positions].reset_index(drop=True)
        assert np.array_equal(train.original_row_id.to_numpy(dtype='int64'), ids)
        del raw, raw_ids, positions
        gc.collect()
        train_projection = metadata_hash(train)
        rh = hours(train); origins = origin_hours(config)
        assert (rh >= 0).all() and (rh < (pd.Timestamp('2016-07-01').value-EPOCH)//NS_HOUR).all()
        log('Assign one uniformly selected valid monthly origin per sorted original ID')
        chosen, lead, candidate_n, rank = assign(rh, origins, config['seed'])
        replay = np.random.Generator(np.random.PCG64(config['seed'])).integers(0, candidate_n.astype('int64'), dtype='int64')
        assert np.array_equal(replay, rank)
        del replay, rank
        all_origins = np.append(origins, int((pd.Timestamp('2016-07-01').value-EPOCH)//NS_HOUR)).astype('int32')
        pairs, history_n, history_first, history_last, pair_records = history_support(train, rh, all_origins)
        assigned_history_n = history_n[chosen, pairs]
        active = assigned_history_n > 0
        assert np.all(history_last[chosen[active], pairs[active]] < origins[chosen[active]])
        np.save(OUT/'train_row_ids.npy', ids)
        np.save(OUT/'train_origin_index.npy', chosen)
        np.save(OUT/'train_horizon_hours.npy', lead)
        np.save(OUT/'train_valid_origin_count.npy', candidate_n)
        np.save(OUT/'train_eligible_prior_row_count.npy', assigned_history_n)
        pd.DataFrame(pair_records).to_csv(OUT/'pair_cutoff_metadata_history_support.csv', index=False)
        train_stats = support_tables('train', chosen, lead, train.meter.to_numpy(dtype='int32'),
                                     assigned_history_n, pairs, origins)
        joint = pd.DataFrame({'origin_index':chosen,'target_month':train.timestamp.dt.month.to_numpy(),
            'meter':train.meter.to_numpy(), 'has_history':active})
        joint.groupby(['origin_index','target_month','meter']).has_history.agg(['size','sum']).rename(
            columns={'size':'rows','sum':'actual_pair_history_nonempty_rows'}).to_csv(OUT/'train_origin_targetmonth_meter_support.csv')
        counts_by_n = {str(k):int(np.count_nonzero(candidate_n==k)) for k in np.unique(candidate_n)}
        del train, rh, chosen, lead, candidate_n, assigned_history_n, pairs, active, joint, pair_records
        gc.collect()
        verify(frozen, freeze_sha)
        log('Read five-column Jul-Aug metadata projection; assign fixed July 1 cutoff')
        dev = read_metadata(DEV)
        assert dev.timestamp.min() == pd.Timestamp('2016-07-01') and dev.timestamp.max() == pd.Timestamp('2016-08-31 23:00')
        dh = hours(dev); dev_lead = dh-all_origins[6]
        assert (dev_lead>=0).all() and (dev_lead<1488).all()
        dev_ids = dev.original_row_id.to_numpy(dtype='int64')
        assert np.intersect1d(ids, dev_ids, assume_unique=True).size == 0
        dev_pairs = dev.building_id.to_numpy(dtype='int32')*4 + dev.meter.to_numpy(dtype='int32')
        # Unknown dev pairs receive zero support; no dev target/history is consulted.
        dev_history_n = np.zeros(len(dev), dtype='uint32')
        known = dev_pairs < history_n.shape[1]
        dev_history_n[known] = history_n[6,dev_pairs[known]]
        active = dev_history_n > 0
        assert np.all(history_last[6,dev_pairs[active]] < all_origins[6])
        dev_origin = np.full(len(dev), 6, dtype='int8')
        np.save(OUT/'dev_row_ids.npy', dev_ids)
        np.save(OUT/'dev_origin_index.npy', dev_origin)
        np.save(OUT/'dev_horizon_hours.npy', dev_lead.astype('uint16'))
        np.save(OUT/'dev_eligible_prior_row_count.npy', dev_history_n)
        dev_stats = support_tables('dev', dev_origin, dev_lead.astype('uint16'),
            dev.meter.to_numpy(dtype='int32'), dev_history_n, dev_pairs, all_origins)
        dev_projection = metadata_hash(dev)
        # Reload compact outputs; correspondence to immutable original IDs is exact.
        np.testing.assert_array_equal(np.load(OUT/'train_row_ids.npy'), ids)
        np.testing.assert_array_equal(np.load(OUT/'dev_row_ids.npy'), dev_ids)
        checks['real_metadata'] = {'exact_fullclean_ids_once_in_original_id_order':True,
            'raw_train_metadata_projection_matches_prior_frozen_preparation':True,
            'uniform_integer_rank_sampling_and_seed_replay_exact':True,
            'all_training_horizons_0_through_1487_and_origins_no_later_than_target':True,
            'strict_past_same_pair_clean_history_counts_only':True,
            'actual_history_support_distinguished_from_origin_after_jan1':True,
            'development_fixed_july1_all_raw_rows_retained':True,
            'train_dev_ids_disjoint':True, 'target_columns_decoded':[], 'base_models_fitted':0,
            'only_whitelisted_two_cache_projections_read':READS}
        dump(OUT/'audit_invariants.json', checks)
        dump(OUT/'support_summary.json', {'train':train_stats,'dev':dev_stats,
             'training_valid_origin_count_distribution':counts_by_n})
        verify(frozen, freeze_sha)
        artifacts = {p.name:sha(p) for p in OUT.iterdir() if p.is_file()}
        manifest = {'status':'completed_metadata_only', 'created_utc':pd.Timestamp.now(tz='UTC').isoformat(),
            'freeze_sha256':freeze_sha, 'config_sha256':sha(CONFIG), 'script_sha256':sha(Path(__file__)),
            'versions':versions(), 'source_sha256':frozen['source_sha256'],
            'cache_stat_before_after':frozen['metadata_cache_stat'],
            'metadata_projection_hashes':{'raw_train':raw_projection, 'clean_train':train_projection,'dev':dev_projection},
            'columns_decoded':COLUMNS, 'target_columns_decoded':[], 'predictions_read':False,
            'train_rows':len(ids), 'dev_rows':len(dev), 'seed':config['seed'],
            'origin_index_to_timestamp':config['train_origin_timestamps']+[config['development_origin_timestamp']],
            'row_array_contract':'Arrays are position-aligned to corresponding row_ids.npy sorted ascending. Horizon is zero-based integer hours. History counts are eligible same-pair metadata counts strictly before assigned cutoff.',
            'history_target_features_implemented':False, 'base_models_fitted':0,
            'sealed_or_2017_sources_accessed':False, 'whole_cache_file_hash_computed':False,
            'artifacts_sha256':artifacts, 'elapsed_seconds':time.perf_counter()-started,
            'interpretation':'Feasible metadata design only. Sparse horizon/history support is not predictive evidence or novelty.'}
        dump(OUT/'manifest.json',manifest)
        log('COMPLETE metadata-only preparation')
        print(json.dumps({'train':train_stats,'dev':dev_stats,'manifest_sha256':sha(OUT/'manifest.json')},indent=2),flush=True)
    except Exception as error:
        dump(OUT/'failure.json', {'error':repr(error),'traceback':traceback.format_exc(),'read_log':READS})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    freeze() if args.freeze_only else run()
