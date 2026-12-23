"""Source-formula/category/Parquet fixtures only; zero real rows and zero fits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import run_rank1_categorical as runner
from categorical_features import CATS, decode_categories, fit_global_vocabulary, apply_global_vocabulary

HERE = Path(__file__).resolve().parent


def encoded_fixture(meta, primary_codes):
    b = meta.building_id.to_numpy(dtype='int64'); meter = meta.meter.to_numpy(dtype='int64')
    h = meta.timestamp.dt.hour.to_numpy(); w = meta.timestamp.dt.dayofweek.to_numpy(); bm = b * 4 + meter
    x = pd.DataFrame({c: np.linspace(.1, .9, len(meta), dtype='float32') for c in runner.FEATURES}, index=meta.index)
    mapping = {'building_id': b, 'site_id': meta.site_id.to_numpy(), 'primary_use': primary_codes,
        'hour': h, 'weekday': w, 'weekday_hour': w * 24 + h,
        'building_weekday_hour': bm * 168 + w * 24 + h,
        'building_weekday': bm * 7 + w, 'building_hour': bm * 24 + h}
    for c, values in mapping.items(): x[c] = np.asarray(values, dtype='int32')
    x.loc[x.index == 5, 'air_temperature'] = np.nan
    return x


def main():
    output = HERE / 'synthetic_checks.json'
    if output.exists(): raise FileExistsError('Preserve prior receipt; use explicit new version after review')
    primary = ['Education', 'Office', 'Lodging']
    meta = pd.DataFrame({'building_id': [10, 2, 2, 10], 'site_id': [2, 0, 0, 2], 'meter': [3, 0, 1, 0],
        'timestamp': pd.to_datetime(['2016-01-04 02:00', '2016-01-04 10:00', '2016-01-05 02:00', '2016-01-04 10:00'])}, index=[3, 1, 3, 5])
    encoded = encoded_fixture(meta, [0, 1, 1, 0]); decoded = decode_categories(encoded, primary, meta)
    # Literal pinned-source formulas, independently formed from raw metadata.
    weekday = meta.timestamp.dt.weekday.astype(str); hour = meta.timestamp.dt.hour.astype(str)
    bm_prefix = meta.building_id.astype(str) + '-' + meta.meter.astype(str) + '-'
    expected = {'weekday_hour': weekday + '-' + hour,
        'building_weekday_hour': bm_prefix + weekday + '-' + hour,
        'building_weekday': bm_prefix + weekday, 'building_hour': bm_prefix + hour}
    for c, values in expected.items(): np.testing.assert_array_equal(decoded[c].to_numpy(), values.to_numpy())
    parts = [decoded.iloc[np.flatnonzero(meta.meter.to_numpy() == meter)] for meter in range(4)]
    vocab = fit_global_vocabulary(iter(parts))
    for c in CATS:
        expected_categories = pd.Categorical(decoded[c]).categories
        assert vocab[c]['values'] == expected_categories.tolist() and vocab[c]['dtype'] == str(expected_categories.dtype)
    assert vocab['weekday_hour']['values'].index('0-10') < vocab['weekday_hour']['values'].index('0-2')
    assert vocab['building_weekday_hour']['values'][0].startswith('10-')
    assert vocab['primary_use']['values'] == ['Education', 'Office']  # metadata-only Lodging is not a fitted level.
    converted, unknown = apply_global_vocabulary(encoded, primary, vocab, meta)
    assert all(v['unknown_nonmissing'] == 0 for v in unknown.values())
    assert converted.index.equals(encoded.index)
    pd.testing.assert_frame_equal(converted[runner.NUMERIC], encoded[runner.NUMERIC], check_exact=True)
    meter3 = converted.iloc[np.flatnonzero(meta.meter.to_numpy() == 3)]
    assert meter3.building_id.cat.categories.tolist() == [2, 10]
    assert meter3.building_id.cat.codes.tolist() == [1]  # globally coded, not locally recoded to0.
    corrupted = encoded.copy(); corrupted.iloc[0, corrupted.columns.get_loc('building_hour')] += 1
    try: decode_categories(corrupted, primary, meta)
    except AssertionError: pass
    else: raise AssertionError('Inconsistent arithmetic inverse admitted')
    future = pd.DataFrame({'building_id': [999, 2], 'site_id': [15, 0], 'meter': [2, 0],
        'timestamp': pd.to_datetime(['2016-07-04 03:00', '2016-07-04 10:00'])}, index=[9, 9])
    future_encoded = encoded_fixture(future, [2, -1])
    future_converted, future_unknown = apply_global_vocabulary(future_encoded, primary, vocab, future)
    assert future_converted.building_id.cat.codes.tolist() == [-1, 0]
    assert future_converted.primary_use.cat.codes.tolist() == [-1, -1]
    assert future_unknown['primary_use'] == {'unknown_nonmissing': 1, 'original_missing': 1, 'total_encoded_missing': 2}
    assert future_converted.building_weekday_hour.cat.codes.iloc[0] == -1
    pd.testing.assert_frame_equal(future_converted[runner.NUMERIC], future_encoded[runner.NUMERIC], check_exact=True)
    folder = HERE / 'synthetic_fixture_v1'
    if folder.exists(): raise FileExistsError(folder)
    folder.mkdir()
    for name, frame in [('train', converted), ('dev', future_converted), ('meter3_unused_global', meter3)]:
        path = folder / f'{name}.parquet'; runner.storage.write_matrix(frame, path)
        restored = runner.storage.read_matrix(path)
        pd.testing.assert_frame_equal(restored, frame.reset_index(drop=True), check_exact=True)
        assert runner.storage.matrix_sha(restored) == runner.storage.matrix_sha(frame)
        for c in CATS: assert restored[c].cat.categories.tolist() == vocab[c]['values']
    try: runner.admission_check(None)
    except PermissionError: pass
    else: raise AssertionError('Unauthorized reconstruction admitted')
    receipt = {'status': 'PASS_SYNTHETIC_ONLY', 'checks': {
        'all_four_original_interaction_string_formulas': True, 'all_arithmetic_inverse_consistency_and_corruption_rejection': True,
        'global_union_matches_full_training_pandas_category_order': True, 'lexical_string_order_not_arithmetic_order': True,
        'global_unused_levels_preserved_in_meter_subset': True, 'primary_strings_and_unseen_or_missing_dev_mapping': True,
        'all19_numeric_columns_bitwise_and_dtype_unchanged': True, 'duplicate_index_positional_order_preserved': True,
        'numeric_string_categories_and_missing_parquet_roundtrip': True, 'missing_admission_blocks_reconstruction': True},
        'real_data_reads': False, 'model_fits': 0, 'source_sha256': {str(p.resolve()): runner.sha(p) for p in [
            Path(__file__), HERE / 'categorical_features.py', HERE / 'run_rank1_categorical.py', HERE / 'protocol.json', Path(runner.storage.__file__)]},
        'artifacts_sha256': {str(p.resolve()): runner.sha(p) for p in folder.iterdir()}}
    runner.dump(output, receipt)
    print(json.dumps({'status': receipt['status'], 'checks': receipt['checks'], 'model_fits': 0}))


if __name__ == '__main__': main()
