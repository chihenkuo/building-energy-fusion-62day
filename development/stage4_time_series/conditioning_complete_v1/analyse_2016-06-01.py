"""Read-only single-origin factorial review within the completed three-origin study.

No labels or new predictions are read. Existing group SSE/counts are replayed;
this individual file is not a fresh prediction-to-label audit or the combined three-origin result.
"""
import os
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
import hashlib, json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TS = HERE.parent
FAMILIES = ['DLinear', 'LSTM', 'TCN', 'NHITS', 'PatchTST', 'TFT']
ARMS = ['native', 'mask_fill', 'target_floor', 'mask_fill_target_floor']
ORIGIN = '2016-06-01'
OUT = HERE / '2016-06-01'
assert not OUT.exists(), 'Immutable snapshot already exists'
pins = {}
def read_json(path):
    pins[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding='utf-8'))
def read_csv(path):
    pins[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)
def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-8)

all_rows, strata_rows, contrasts, factorial, selection_rows = [], [], [], [], []
for family in FAMILIES:
    groups, scores, strata = {}, {}, {}
    for arm in ARMS:
        directory = (TS / 'scoring_v2' / f'{ORIGIN}_{family}' if arm == 'native' else
                     TS / 'conditioning_v1' / 'scoring_v1' / arm / f'{ORIGIN}_{family}')
        summary = read_json(directory / 'summary.json')
        assert summary['status'] == 'COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING'
        assert summary['family'] == family and summary['origin'] == ORIGIN
        if arm != 'native':
            assert summary['conditioning_arm'] == arm
            assert all(x['checkpoint_reload_prediction_verified'] for x in summary['fit_details'])
        g = read_csv(directory / 'sequence_plus_fixed_fallback_groups.csv')
        baseline = read_csv(directory / 'fixed_LGB127_groups.csv')
        keys = ['building_id', 'meter', 'site_id']
        g = g.sort_values(keys).reset_index(drop=True)
        baseline = baseline.sort_values(keys).reset_index(drop=True)
        assert not g.duplicated(keys).any()
        pd.testing.assert_frame_equal(g[keys + ['n']], baseline[keys + ['n']])
        for label, frame in [('sequence_plus_fixed_fallback', g), ('fixed_LGB127', baseline)]:
            m = summary['metrics'][label]
            assert int(frame.n.sum()) == m['rows']
            close(frame.sse.sum(), m['sse'])
            close(np.sqrt(frame.sse.sum()/frame.n.sum()), m['rmsle'])
            close(np.sqrt(frame.sse/frame.n).mean(), m['macro_stream_rmsle'])
        s = read_csv(directory / 'strata.csv')
        for row in s.itertuples():
            if row.rows:
                close(np.sqrt(row.sse/row.rows), row.rmsle)
        s = s[s.system.eq('sequence_plus_fixed_fallback')].set_index('stratum')
        for partition in [['zero', 'positive'], ['sequence_eligible', 'fallback'],
                          ['meter0', 'meter1', 'meter2', 'meter3'],
                          ['horizon_days1_7', 'horizon_days8_28', 'horizon_days29_62']]:
            close(s.loc[partition, 'sse'].sum(), s.loc['all', 'sse'])
            assert s.loc[partition, 'rows'].sum() == s.loc['all', 'rows']
        groups[arm], scores[arm], strata[arm] = g, summary, s
        all_rows.append({'family': family, 'arm': arm, 'origin': ORIGIN,
                         **summary['metrics']['sequence_plus_fixed_fallback'],
                         'gain_vs_LGB_percent': 100*summary['relative_rmsle_gain_vs_LGB127']})
        for meter, detail in enumerate(summary['fit_details']):
            selection_rows.append({'family': family, 'arm': arm, 'meter': meter,
                                   'selected_steps': detail['selected_steps'],
                                   'reload_verified_in_this_receipt': detail['checkpoint_reload_prediction_verified']})
        if arm == 'native':
            reference_baseline = baseline
        else:
            pd.testing.assert_frame_equal(baseline[keys+['n']], reference_baseline[keys+['n']])
            close(baseline.sse, reference_baseline.sse)
            pd.testing.assert_frame_equal(g[keys+['n']], groups['native'][keys+['n']])
            close(s.loc['fallback', 'sse'], strata['native'].loc['fallback', 'sse'])
    native_site = groups['native'].groupby('site_id')[['n', 'sse']].sum()
    rng = np.random.default_rng(20261010)
    boot_indices = rng.integers(0, len(native_site), size=(2000, len(native_site)))
    native_boot_sse = native_site.sse.to_numpy()[boot_indices].sum(axis=1)
    for arm in ARMS:
        for label, row in strata[arm].iterrows():
            native = strata['native'].loc[label]
            assert row['rows'] == native['rows']
            strata_rows.append({'family': family, 'arm': arm, 'stratum': label,
                                **row.to_dict(),
                                'gain_vs_native_percent': 100*(1-row.rmsle/native.rmsle)})
        if arm != 'native':
            site = groups[arm].groupby('site_id')[['n', 'sse']].sum()
            pd.testing.assert_series_equal(site.n, native_site.n)
            gains = 100*(1-np.sqrt(site.sse.to_numpy()[boot_indices].sum(axis=1)/native_boot_sse))
            ref = scores['native']['metrics']['sequence_plus_fixed_fallback']['rmsle']
            new = scores[arm]['metrics']['sequence_plus_fixed_fallback']['rmsle']
            contrasts.append({'family': family, 'arm': arm,
                              'gain_vs_native_percent': 100*(1-new/ref),
                              'site_bootstrap_ci_low': float(np.quantile(gains,.025)),
                              'site_bootstrap_ci_high': float(np.quantile(gains,.975)),
                              'sites': len(site), 'replicates': 2000})
    for label in strata['native'].index:
        mse = {a: strata[a].loc[label,'sse']/strata[a].loc[label,'rows'] for a in ARMS}
        a,b,c,d = [mse[arm] for arm in ARMS]
        factorial.append({'family': family, 'stratum': label,
                          'mask_fill_average_delta_mse': ((b-a)+(d-c))/2,
                          'target_floor_average_delta_mse': ((c-a)+(d-b))/2,
                          'interaction_delta_mse': d-c-b+a,
                          'interpretation': 'Positive delta means increased error; descriptive fitted-recipe contrast.'})

OUT.mkdir()
for name, rows in [('overall',all_rows),('strata',strata_rows),('paired_contrasts',contrasts),
                   ('factorial_mse',factorial),('selected_steps',selection_rows)]:
    pd.DataFrame(rows).to_csv(OUT/f'{name}.csv', index=False)
report = {
    'status': 'COMPLETE_ONE_ORIGIN_SIX_FAMILY_AGGREGATE_REPLAY',
    'created_at_utc': datetime.now(timezone.utc).isoformat(),
    'scope': '24 arm-family scores for the named origin:18 conditioning scores plus6 native controls.',
    'families': FAMILIES, 'origin': ORIGIN, 'arms': ARMS,
    'aggregate_replay': 'Count, SSE, RMSLE, macro-stream RMSLE, group identities, fixed baseline and fallback agreement, disjoint strata sums passed.',
    'new_fits': 0, 'new_target_reads': 0, 'predictions_replayed_against_labels': False,
    'limitations': ['This is one origin within a package whose run controller requires all216 conditioning jobs to complete.',
                   'Reused adaptive development results; no frozen-test evaluation.',
                   'One seed and compact training; architectural inferiority is not established.',
                   'Site-bootstrap intervals are exploratory, conditional on fixed fits, not adjusted for 18 comparisons.',
                   'Native receipts do not assert checkpoint reload parity; conditioning receipts do.',
                   'Mask fill and target scale floor are numerical-conditioning ablations, not a new-model novelty claim.',
                   'Differences include inner-selected training steps and optimization trajectories.'],
    'input_pins': pins, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'source_mutations': False, 'primary_promoted': False, 'prior_snapshot_script_sha256': '7b95ce4d7f2d2a58349a02d2bf7cedc1e57b083ea2276e76d8a643e04de0ee23',
}
(OUT/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(pd.DataFrame(all_rows).pivot(index='family',columns='arm',values='rmsle').to_string())
print(pd.DataFrame(contrasts).to_string(index=False))
