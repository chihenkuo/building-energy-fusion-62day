"""Independent synthetic numerical oracle; no real targets, caches, or model fits."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import math
import sys
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'calibration/calibration.py'
PROTOCOL = HERE.parent / 'calibration/protocol.md'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fail_io(*args, **kwargs):
    raise AssertionError('Real dataset I/O is prohibited in this synthetic check.')


def manual_hierarchy(rows, asof):
    """Plain scalar sums provide a separate oracle from implementation groupbys."""
    meter, site, pair = {}, {}, {}
    for row in rows:
        age = (pd.Timestamp(asof) - row['timestamp']).total_seconds() / 86400.
        w = 2. ** (-age / 45.)
        r = row['target_log'] - row['meter_lgb_forward_baseline']
        for table, key in [(meter, row['meter']),
                           (site, (row['site_id'], row['meter'])),
                           (pair, (row['building_id'], row['meter']))]:
            sums = table.setdefault(key, [0., 0., 0., 0.])
            sums[0] += 1.; sums[1] += r; sums[2] += w; sums[3] += w * r
    m1 = {k: x[1] / (x[0] + 5000.) for k, x in meter.items()}
    m2 = {k: x[3] / (x[2] + 5000.) for k, x in meter.items()}
    s2 = {k: (x[3] + 2000. * m2[k[1]]) / (x[2] + 2000.) for k, x in site.items()}
    parent = {(r['building_id'], r['meter']): (r['site_id'], r['meter']) for r in rows}
    b2 = {k: (x[3] + 200. * s2[parent[k]]) / (x[2] + 200.) for k, x in pair.items()}
    return m1, m2, s2, b2


def main():
    frozen = {str(p): sha(p) for p in [SOURCE, PROTOCOL]}
    pd.read_parquet = pd.read_csv = np.load = fail_io
    spec = importlib.util.spec_from_file_location('calibration_under_review', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = []
    def add(idx, month, building, meter, site, residual):
        rows.append({'original_row_id': idx, 'origin_month': month,
                     'timestamp': pd.Timestamp(2016, month, 28, 12),
                     'building_id': building, 'meter': meter, 'site_id': site,
                     'target_log': 10. + residual,
                     module.BASE_COLUMN: 10.})
    add(10, 4, 10, 0, 0, 1.); add(11, 4, 10, 0, 0, 3.)
    add(12, 4, 11, 0, 0, 2.); add(13, 4, 10, 1, 0, -2.)
    add(14, 4, 12, 0, 1, 4.)  # Clean, but old-origin cold pair.
    add(15, 4, 13, 0, 1, 5.)  # Old-origin seen, but excluded by cleaning.
    add(20, 5, 10, 0, 0, 3.); add(21, 5, 10, 0, 0, 5.)
    add(22, 5, 11, 0, 0, -2.); add(23, 5, 10, 1, 0, -4.)
    add(24, 5, 14, 0, 1, 8.)  # One genuine prior origin only.
    add(30, 6, 10, 0, 0, 7.)
    history = pd.DataFrame(rows)
    full_clean = np.array([10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30], dtype='int64')
    fit_seen = {4: [40, 41, 44, 52], 5: [40, 41, 44, 56], 6: [40, 41, 44, 56]}
    history['eligible'] = False
    for month in (4, 5, 6):
        mask = history.origin_month.eq(month)
        eligible, clean, seen = module.mark_eligible(history.loc[mask], full_clean,
                                                    np.array(fit_seen[month]))
        history.loc[mask, 'eligible'] = eligible
    expected_eligible_ids = [10, 11, 12, 13, 20, 21, 22, 23, 24, 30]
    assert history.loc[history.eligible, 'original_row_id'].tolist() == expected_eligible_ids
    may, may_ids = module.fit_state(history, '2016-05-01')
    june, june_ids = module.fit_state(history, '2016-06-01')
    assert may_ids.tolist() == [10, 11, 12, 13]
    assert june_ids.tolist() == [10, 11, 12, 13, 20, 21, 22, 23, 24]
    assert may['fit_origins'] == [4] and june['fit_origins'] == [4, 5]
    for state, ids in [(may, may_ids), (june, june_ids)]:
        chosen = history.loc[history.original_row_id.isin(ids)].to_dict('records')
        m1, m2, s2, b2 = manual_hierarchy(chosen, state['asof'])
        for a, expected in [('c1_meter', {str(k): v for k, v in m1.items()}),
                            ('c2_meter', {str(k): v for k, v in m2.items()}),
                            ('c2_site_meter', {str(s*4+m): v for (s,m),v in s2.items()}),
                            ('c2_building_meter', {str(b*4+m): v for (b,m),v in b2.items()})]:
            assert set(state[a]) == set(expected)
            for key, value in expected.items():
                assert math.isclose(state[a][key], value, rel_tol=1e-13, abs_tol=1e-15)
    assert may['c1_meter']['0'] == 6. / 5003.
    assert may['c1_meter']['1'] == -2. / 5001.
    assert may['stability']['40']['factor'] == 0.
    for key in ['40', '41']:
        assert june['stability'][key]['n_origins'] == 2
        assert june['stability'][key]['std_of_origin_means_ddof0'] == 1.
        assert math.isclose(june['stability'][key]['factor'], 3. / 4.05, rel_tol=1e-13)
    assert june['stability']['44']['factor'] == 0.  # Opposite signs.
    assert june['stability']['56']['factor'] == 0.  # One prior month.

    changed = history.copy()
    changed.loc[~changed.eligible | changed.origin_month.ge(5), 'target_log'] = np.nan
    assert module.digest(module.fit_state(changed, '2016-05-01')[0]) == module.digest(may)
    changed = history.copy()
    changed.loc[~changed.eligible | changed.origin_month.eq(6), 'target_log'] = np.nan
    assert module.digest(module.fit_state(changed, '2016-06-01')[0]) == module.digest(june)
    changed = history.copy()
    changed.loc[changed.original_row_id.eq(10), 'target_log'] += 1.
    assert module.digest(module.fit_state(changed, '2016-05-01')[0]) != module.digest(may)

    evaluation = pd.DataFrame({
        'original_row_id': np.arange(100, 106),
        'building_id': [10, 99, 99, 99, 14, 10], 'meter': [0, 0, 0, 2, 0, 1],
        'site_id': [0, 0, 9, 9, 1, 0], 'timestamp': [pd.Timestamp('2016-06-01')] * 6,
        'target_log': [np.nan] * 6, module.BASE_COLUMN: [3.] * 6})
    before = evaluation.copy(deep=True)
    corrections = module.corrections(june, evaluation)
    np.testing.assert_allclose(corrections[:, 1], [june['c2_building_meter']['40'],
        june['c2_site_meter']['0'], june['c2_meter']['0'], 0.,
        june['c2_building_meter']['56'], june['c2_building_meter']['41']], rtol=0, atol=0)
    assert np.all(corrections[[1, 2, 3, 4], 2] == 0.)
    assert np.all(corrections[3] == 0.)
    pd.testing.assert_frame_equal(evaluation, before)
    poisoned = evaluation.copy()
    poisoned['target_log'] = -1e10; poisoned[module.BASE_COLUMN] = 1e10
    np.testing.assert_array_equal(corrections, module.corrections(june, poisoned))
    np.testing.assert_array_equal(corrections,
        module.corrections(json.loads(module.canonical(june)), evaluation))
    august = evaluation.copy(); august.timestamp = pd.Timestamp('2016-08-31')
    np.testing.assert_array_equal(corrections, module.corrections(june, august))
    cap_state = copy.deepcopy(june)
    cap_state['c1_meter']['0'] = 2.; cap_state['c1_meter']['1'] = -3.
    cap_state['c2_building_meter']['40'] = 2.
    cap_state['stability']['40']['factor'] = .3
    capped = module.corrections(cap_state, evaluation)
    assert capped[0, 0] == capped[0, 1] == .5 and capped[-1, 0] == -.5
    assert capped[0, 2] == .15
    earlier = evaluation.copy(); earlier.timestamp = pd.Timestamp('2016-05-31 23:00')
    try:
        module.corrections(june, earlier)
    except AssertionError:
        pass
    else:
        raise AssertionError('Applying a state before its asof must fail.')
    weights = module.half_life_weights(pd.Series(pd.to_datetime([
        '2016-04-30 12:00', '2016-03-16 12:00'])), '2016-05-01')
    assert math.isclose(weights[1] / weights[0], .5, rel_tol=1e-13)
    assert math.isclose(weights[0], 2. ** (-.5 / 45.), rel_tol=1e-13)
    for p, digest in frozen.items():
        assert sha(Path(p)) == digest, p
    result = {'status': 'passed', 'reviewed_source_sha256': frozen,
              'synthetic_history_rows': len(history), 'synthetic_eval_rows': len(evaluation),
              'actual_data_files_read': [], 'base_models_fitted': 0,
              'calibration_states_computed_on_synthetic_only': True,
              'checks': {
                  'independent_oldorigin_clean_and_fit_seen_intersection': True,
                  'may_april_only_june_april_may_only_exact_ids': True,
                  'c1_c2_scalar_formula_oracle': True,
                  'same_building_different_meters_separate': True,
                  'strict_sign_distinct_months_population_std_and_factor': True,
                  'future_and_ineligible_nan_targets_ignored': True,
                  'eligible_past_target_negative_control_changes_state': True,
                  'hierarchical_fallback_pair_site_meter_zero': True,
                  'c3_requires_real_pair_month_support': True,
                  'correction_lookup_ignores_target_and_base_columns': True,
                  'state_json_roundtrip': True,
                  'frozen_lookup_does_not_decay_again_within_application_block': True,
                  'cap_before_attenuation_positive_and_negative': True,
                  'application_before_asof_rejected': True,
                  '45_day_half_life_fractional_day_formula': True,
                  'source_hashes_unchanged': True}}
    (HERE / 'core_synthetic_check.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
