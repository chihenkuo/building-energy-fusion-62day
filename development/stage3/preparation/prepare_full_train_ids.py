"""Metadata-only full Jan-Jun fit-ID preparation; no targets or model fitting."""
from pathlib import Path
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'

import ast
import hashlib
import json
import platform
import sys
import time
import traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
CACHE = RESEARCH / 'data_cache/train_month01_06.parquet'
LEGACY = RESEARCH / 'experiments/run_meter_models.py'
BASE = RESEARCH / 'experiments/meter_models_v1'
STAGE1_CLEAN = BASE / 'train_row_ids.npy'
STAGE1_SAMPLE = BASE / 'sampled_train_row_ids_before_cleaning.npy'
COLUMNS = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
EXPECTED_RAW_ROWS = 9898185


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2),
                             encoding='utf-8')


def ids_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def masks(frame):
    bad = frame.building_id.eq(1099)
    early = (frame.building_id.le(104) & frame.meter.eq(0)
             & frame.timestamp.lt(pd.Timestamp('2016-05-20')))
    return bad, early


def legacy_expressions(source):
    """Read two audited predicate expressions only; never import/run training code."""
    tree = ast.parse(source)
    run = next(node for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name == 'run')
    result = {}
    for node in run.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in ('bad_building', 'early_rule'):
                result[target.id] = node.value
    assert set(result) == {'bad_building', 'early_rule'}
    return result


def legacy_eval(expressions, frame):
    return tuple(eval(compile(ast.Expression(expressions[key]), str(LEGACY), 'eval'),
                      {'__builtins__': {}, 'pd': pd}, {'train': frame})
                 for key in ('bad_building', 'early_rule'))


def synthetic_boundary_check(expressions):
    frame = pd.DataFrame({
        'building_id': [104, 104, 104, 105, 104, 1099, 1099, 0],
        'meter': [0, 0, 0, 0, 1, 0, 3, 0],
        'site_id': [0, 0, 0, 0, 0, 12, 12, 999],
        'timestamp': pd.to_datetime([
            '2016-05-19 23:00', '2016-05-20 00:00', '2016-05-20 23:00',
            '2016-01-01 00:00', '2016-01-01 00:00', '2016-01-01 00:00',
            '2016-06-30 00:00', '2016-01-01 00:00'])})
    actual = masks(frame)
    reference = legacy_eval(expressions, frame)
    for a, b in zip(actual, reference):
        assert np.array_equal(a, b)
    excluded = (actual[0] | actual[1]).to_numpy()
    assert np.array_equal(excluded, [True, False, False, False, False, True, True, True])
    return {'status': 'passed', 'rows': len(frame),
            'may20_midnight_and_later_retained_unless_building1099': True,
            'no_extra_site_id_filter_added': True,
            'building105_and_non_electric_early_rows_retained': True,
            'building1099_removed_all_meters_and_dates': True,
            'exact_legacy_ast_predicates_match': True}


def support(frame, keys, prefix):
    table = frame.groupby(keys, observed=True, sort=True).agg(
        rows=('original_row_id', 'size'),
        first_timestamp=('timestamp', 'min'),
        last_timestamp=('timestamp', 'max'),
        n_buildings=('building_id', 'nunique'),
        n_meters=('meter', 'nunique'),
        n_sites=('site_id', 'nunique'))
    return table.rename(columns=lambda name: prefix + '_' + name)


def summary(frame):
    return {'rows': int(len(frame)),
            'first_timestamp': frame.timestamp.min().isoformat(),
            'last_timestamp': frame.timestamp.max().isoformat(),
            'buildings': int(frame.building_id.nunique()),
            'meters': int(frame.meter.nunique()),
            'sites': int(frame.site_id.nunique()),
            'building_meter_pairs': int(frame[['building_id', 'meter']].drop_duplicates().shape[0])}


def main():
    started = time.perf_counter()
    protected_outputs = ['full_clean_train_row_ids.npy', 'manifest.json', 'audit_invariants.json']
    if any((HERE / name).exists() for name in protected_outputs):
        raise RuntimeError('Refusing to overwrite an existing preparation result.')
    input_hashes = {str(p.relative_to(RESEARCH)): sha(p)
                    for p in (LEGACY, STAGE1_CLEAN, STAGE1_SAMPLE, Path(__file__))}
    cache_stat = {'bytes': CACHE.stat().st_size, 'mtime_ns': CACHE.stat().st_mtime_ns}
    source = LEGACY.read_text(encoding='utf-8')
    expressions = legacy_expressions(source)
    synthetic = synthetic_boundary_check(expressions)
    print('Read exactly five Jan-Jun metadata columns; target column excluded.', flush=True)
    table = pq.read_table(CACHE, columns=COLUMNS, use_threads=False)
    assert table.column_names == COLUMNS
    assert 'meter_reading' not in table.column_names
    assert table.num_rows == EXPECTED_RAW_ROWS
    frame = table.to_pandas()
    del table
    assert list(frame.columns) == COLUMNS and not frame.isna().any().any()
    assert frame.timestamp.min() == pd.Timestamp('2016-01-01 00:00')
    assert frame.timestamp.max() == pd.Timestamp('2016-06-30 23:00')
    assert set(frame.timestamp.dt.month.unique()) == set(range(1, 7))
    frame = frame.sort_values('original_row_id').reset_index(drop=True)
    raw_ids = frame.original_row_id.to_numpy(dtype='int64')
    assert np.all(np.diff(raw_ids) > 0)
    assert set(frame.meter.unique()) == set(range(4))
    assert int(frame.groupby('building_id', observed=True).site_id.nunique().max()) == 1

    # Projection digest deliberately excludes all non-authorized Parquet columns.
    projection_sha = hashlib.sha256()
    projection_sha.update(b'metadata-v1:ordered-columns-int64le;timestamp-nanoseconds;row-id-sorted\n')
    projection_columns = {}
    for column in COLUMNS:
        values = (frame[column].to_numpy(dtype='datetime64[ns]').view('int64')
                  if column == 'timestamp' else frame[column].to_numpy(dtype='int64'))
        data = np.asarray(values, dtype='<i8').tobytes()
        projection_sha.update(column.encode('utf-8') + b'\0' + data)
        projection_columns[column] = hashlib.sha256(data).hexdigest()
        del data, values

    bad, early = masks(frame)
    reference_bad, reference_early = legacy_eval(expressions, frame)
    assert np.array_equal(bad, reference_bad) and np.array_equal(early, reference_early)
    discarded = bad | early
    clean = frame.loc[~discarded].copy()
    clean_ids = clean.original_row_id.to_numpy(dtype='int64')
    assert len(clean_ids) and np.all(np.diff(clean_ids) > 0)
    assert not clean.building_id.eq(1099).any()
    assert not (clean.building_id.le(104) & clean.meter.eq(0)
                & clean.timestamp.lt(pd.Timestamp('2016-05-20'))).any()
    assert len(clean) + int(discarded.sum()) == len(frame)
    assert int((bad & early).sum()) == 0

    stage1_clean = np.load(STAGE1_CLEAN, allow_pickle=False)
    stage1_sample = np.load(STAGE1_SAMPLE, allow_pickle=False)
    assert stage1_sample.dtype.kind == stage1_clean.dtype.kind == 'i'
    assert len(stage1_sample) == 1200000
    assert np.all(np.diff(stage1_sample) > 0) and np.all(np.diff(stage1_clean) > 0)
    sample_positions = np.searchsorted(raw_ids, stage1_sample)
    assert np.all(sample_positions < len(raw_ids))
    assert np.array_equal(raw_ids[sample_positions], stage1_sample)
    reconstructed_clean = stage1_sample[~discarded.to_numpy()[sample_positions]]
    assert np.array_equal(reconstructed_clean, stage1_clean)
    clean_positions = np.searchsorted(clean_ids, stage1_clean)
    assert np.all(clean_positions < len(clean_ids))
    assert np.array_equal(clean_ids[clean_positions], stage1_clean)
    stage1_frame = frame.iloc[sample_positions].loc[
        ~discarded.to_numpy()[sample_positions]].copy()
    assert np.array_equal(stage1_frame.original_row_id.to_numpy(), stage1_clean)
    print(f'Raw={len(frame):,}; clean={len(clean):,}; original clean sample={len(stage1_clean):,}.', flush=True)

    np.save(HERE / 'full_clean_train_row_ids.npy', clean_ids.astype('<i8', copy=False), allow_pickle=False)
    saved_ids = np.load(HERE / 'full_clean_train_row_ids.npy', allow_pickle=False)
    assert np.array_equal(saved_ids, clean_ids)
    cleaning = {'raw_rows': len(frame), 'retained_rows': len(clean),
                'building_1099': int(bad.sum()),
                'early_building_le104_meter0_before2016_05_20': int(early.sum()),
                'overlap_between_reasons': int((bad & early).sum()),
                'union_discarded': int(discarded.sum()),
                'building_1099_only': int((bad & ~early).sum()),
                'early_rule_only': int((early & ~bad).sum()),
                'original_clean_sample_rows': len(stage1_clean),
                'additional_retained_rows_vs_original_sample': len(clean) - len(stage1_clean)}
    dump('cleaning_counts.json', cleaning)
    for keys, name in [(['meter'], 'meter_support.csv'),
                       (['building_id'], 'building_support.csv'),
                       (['building_id', 'meter'], 'building_meter_support.csv'),
                       (['site_id', 'meter'], 'site_meter_support.csv')]:
        result = support(frame, keys, 'raw').join(support(clean, keys, 'clean'), how='left')
        result = result.join(support(stage1_frame, keys, 'stage1_clean_sample'), how='left')
        for column in result:
            if column.endswith('_rows') or '_n_' in column:
                result[column] = result[column].fillna(0).astype('int64')
        assert int(result.raw_rows.sum()) == len(frame)
        assert int(result.clean_rows.sum()) == len(clean)
        assert int(result.stage1_clean_sample_rows.sum()) == len(stage1_clean)
        result.reset_index().to_csv(HERE / name, index=False, encoding='utf-8')
    monthly = pd.DataFrame({'month': frame.timestamp.dt.month.to_numpy(),
                            'meter': frame.meter.to_numpy(),
                            'raw_rows': np.ones(len(frame), dtype='int8'),
                            'clean_rows': (~discarded).to_numpy(dtype='int8'),
                            'building_1099': bad.to_numpy(dtype='int8'),
                            'early_rule': early.to_numpy(dtype='int8')})
    monthly.groupby(['month', 'meter'], sort=True).sum().reset_index().to_csv(
        HERE / 'month_meter_cleaning_counts.csv', index=False, encoding='utf-8')

    audit = {'status': 'passed', 'expected_raw_rows': EXPECTED_RAW_ROWS,
             'actual_columns_read': COLUMNS, 'energy_target_columns_read': [],
             'cache_reads': ['data_cache/train_month01_06.parquet'],
             'dev_or_sealed_caches_read': [], 'models_fitted': 0,
             'raw_ids_unique_sorted': True, 'clean_ids_unique_sorted': True,
             'full_january_through_june_only': True,
             'original_stage1_clean_ids_exact_subset': True,
             'original_stage1_clean_ids_reconstructed_from_preclean_sample': True,
             'metadata_predicates_equal_legacy_ast_on_all_rows': True,
             'clean_and_discarded_partition_all_rows': True,
             'support_tables_reconcile_to_all_three_row_totals': True,
             'saved_numpy_ids_roundtrip_exact': True,
             'one_site_per_building': True,
             'synthetic_boundary_tests': synthetic}
    for relative, digest in input_hashes.items():
        assert sha(RESEARCH / relative) == digest, relative
    assert CACHE.stat().st_size == cache_stat['bytes']
    assert CACHE.stat().st_mtime_ns == cache_stat['mtime_ns']
    audit['source_scripts_id_files_and_cache_stat_unchanged'] = True
    dump('audit_invariants.json', audit)
    manifest = {'status': 'completed', 'created_utc': pd.Timestamp.now(tz='UTC').isoformat(),
                'purpose': 'Metadata-only split preparation for later registered learning-curve experiments.',
                'no_model_fits_no_target_access': True,
                'training_interval': '[2016-01-01 00:00, 2016-07-01 00:00)',
                'cleaning_boundary': 'Remove building 1099 OR (building <=104 AND meter==0 AND timestamp<2016-05-20). No site filter. May20 midnight is retained.',
                'legacy_ast_predicates': {key: ast.unparse(expr) for key, expr in expressions.items()},
                'raw': summary(frame), 'clean': summary(clean),
                'original_stage1_clean_sample': summary(stage1_frame),
                'cleaning_counts': cleaning,
                'clean_id_values_sha256_int64le': ids_sha(clean_ids),
                'raw_metadata_projection_sha256': projection_sha.hexdigest(),
                'projection_column_sha256_int64le': projection_columns,
                'projection_hash_encoding': 'original_row_id sorted; COLUMNS order; each column name plus NUL then contiguous little-endian int64; timestamp nanoseconds. Prefix recorded in script.',
                'cache': {'path': str(CACHE), **cache_stat,
                          'read_columns': COLUMNS,
                          'full_file_sha256': None,
                          'full_file_hash_omitted_reason': 'Strict metadata-column-only access; do not read target bytes merely for a whole-file digest.'},
                'read_only_source_sha256': input_hashes,
                'versions': {'python': sys.version, 'numpy': np.__version__,
                             'pandas': pd.__version__, 'pyarrow': pa.__version__},
                'python_executable': sys.executable, 'platform': platform.platform(),
                'seconds': time.perf_counter() - started,
                'artifacts_sha256': {p.name: sha(p) for p in HERE.iterdir()
                                    if p.is_file() and p.name not in ('manifest.json', 'run.log')}}
    dump('manifest.json', manifest)
    print(json.dumps({'status': 'completed', **cleaning,
                      'clean_id_values_sha256_int64le': manifest['clean_id_values_sha256_int64le'],
                      'seconds': manifest['seconds']}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        dump('failure.json', {'error': repr(error), 'traceback': traceback.format_exc(),
                              'utc': pd.Timestamp.now(tz='UTC').isoformat()})
        raise
