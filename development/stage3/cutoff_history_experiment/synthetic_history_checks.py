"""Synthetic-only oracle and boundary checks; never open real data or models."""
from pathlib import Path
import hashlib
import json
import math
import statistics
import sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import history_features as hf


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forbidden(*args, **kwargs):
    raise AssertionError('Real dataset/model I/O prohibited during synthetic checks')


def expect_error(fn, text):
    try:
        fn()
    except ValueError as error:
        assert text in str(error), (text, str(error))
    else:
        raise AssertionError('Expected ValueError: '+text)


def main():
    output = HERE/'synthetic_history_checks.json'
    freeze = HERE/'history_feature_synthetic_freeze.json'
    assert not output.exists() and not freeze.exists(), 'Preserve prior checks instead of overwriting'
    paths = [HERE/'history_features.py',Path(__file__),HERE/'proposed_protocol.json']
    initial = {p.name:sha(p) for p in paths}
    pd.read_parquet = pd.read_csv = np.load = forbidden
    try:
        import pyarrow.parquet as pq
        pq.read_table = forbidden
    except ImportError:
        pass
    cutoff = pd.Timestamp('2016-04-01')
    rows = []
    def add(building,meter,timestamp,y):
        rows.append({'original_row_id':len(rows)+1, 'building_id':building,'meter':meter,
                     'site_id':building//10,'timestamp':pd.Timestamp(timestamp),'meter_reading':y})
    for hours,y in [(90*24+1,99.),(90*24,0.),(30*24+1,3.),(30*24,7.),
                    (7*24+1,15.),(7*24,0.),(3,0.),(2,0.),(1,0.),(0,np.nan),(-1,-1e9)]:
        add(10,0,cutoff-pd.Timedelta(hours=hours),y)
    for hours,y in [(3,3.),(2,0.),(1,0.)]: add(10,1,cutoff-pd.Timedelta(hours=hours),y)
    for hours,y in [(2,1.),(1,2.)]: add(11,0,cutoff-pd.Timedelta(hours=hours),y)
    add(13,0,'2016-01-01',9.)  # Old history exists, but all 7/30/90-day windows empty.
    add(14,0,'2016-04-02',np.nan)  # Future-only pair is currently unknown.
    history = pd.DataFrame(rows).iloc[::-1].copy()
    history.index = np.arange(len(history))*11+8
    roster = pd.DataFrame({'building_id':[14,10,13,12,11,10], 'meter':[0,1,0,0,0,0]})
    origins = {3:cutoff,0:pd.Timestamp('2016-01-01')}
    original_history = history.copy(deep=True)
    original_roster = roster.copy(deep=True)
    snapshots = hf.build_snapshots(history,roster,origins)
    assert len(snapshots)==12 and not snapshots.duplicated(hf.KEY_COLUMNS).any()
    assert list(snapshots.columns)==hf.KEY_COLUMNS+['origin_timestamp']+hf.LEVEL_COLUMNS+hf.STATE_COLUMNS
    pd.testing.assert_frame_equal(history,original_history)
    pd.testing.assert_frame_equal(roster,original_roster)
    jan = snapshots.loc[snapshots.origin_index.eq(0)]
    assert jan.history_missing.eq(1).all()
    assert jan[[f'history_log1p_count_{d}d' for d in [7,30,90]]].eq(0).all().all()
    def item(building,meter=0):
        return snapshots.loc[snapshots.building_id.eq(building)&snapshots.meter.eq(meter)&snapshots.origin_index.eq(3)].iloc[0]
    reference = item(10)
    # Independent Python record filtering plus scalar math/statistics oracle.
    past = [r for r in rows if r['building_id']==10 and r['meter']==0 and r['timestamp']<cutoff]
    for days in [7,30,90]:
        included = [r for r in past if r['timestamp']>=cutoff-pd.Timedelta(days=days)]
        logs = [math.log1p(r['meter_reading']) for r in included]
        assert math.isclose(reference[f'history_mean_log_{days}d'],sum(logs)/len(logs),abs_tol=1e-14)
        assert math.isclose(reference[f'history_log1p_count_{days}d'],math.log1p(len(logs)),abs_tol=1e-14)
        assert math.isclose(reference[f'history_zero_fraction_{days}d'],sum(r['meter_reading']==0 for r in included)/len(logs),abs_tol=1e-14)
        if days in [30,90]:
            assert math.isclose(reference[f'history_std_log_{days}d'],statistics.pstdev(logs),abs_tol=1e-14)
    assert reference.history_age_hours==1 and reference.history_last_log==0 and reference.history_latest_zero==1
    assert math.isclose(reference.history_log1p_spell_hours,math.log1p(3)) and reference.history_spell_left_censored==1
    other_meter = item(10,1)
    assert math.isclose(other_meter.history_log1p_spell_hours,math.log1p(2)) and other_meter.history_spell_left_censored==0
    positive = item(11)
    assert positive.history_latest_zero==0 and math.isclose(positive.history_last_log,math.log1p(2))
    assert math.isclose(positive.history_log1p_spell_hours,math.log1p(2)) and positive.history_spell_left_censored==1
    stale = item(13)
    assert stale.history_missing==0 and stale.history_age_hours==91*24
    assert math.isclose(stale.history_last_log,math.log1p(9))
    assert all(stale[f'history_log1p_count_{d}d']==0 for d in [7,30,90])
    assert all(pd.isna(stale[f'history_mean_log_{d}d']) for d in [7,30,90])
    assert all(pd.isna(stale[f'history_zero_fraction_{d}d']) for d in [7,30,90])
    for building in [12,14]:
        unknown = item(building)
        assert unknown.history_missing==1
        for column in hf.LEVEL_COLUMNS+hf.STATE_COLUMNS:
            if column=='history_missing':continue
            if 'log1p_count' in column:assert unknown[column]==0
            else:assert pd.isna(unknown[column]),column
    # Current and future energy poisoning has no influence on any requested snapshot.
    poisoned = history.copy()
    poisoned.loc[poisoned.timestamp.ge(cutoff),'meter_reading'] = [1e100,-999,np.nan]
    pd.testing.assert_frame_equal(snapshots,hf.build_snapshots(poisoned,roster,origins))
    # Add an entirely new future row for an existing pair; earlier snapshots unchanged.
    extra = pd.DataFrame([{'original_row_id':999,'building_id':10,'meter':0,'site_id':1,
                          'timestamp':cutoff+pd.Timedelta(hours=5),'meter_reading':np.nan}])
    pd.testing.assert_frame_equal(snapshots,hf.build_snapshots(pd.concat([history,extra]),roster,origins))
    changed = history.copy()
    prior_mask = changed.building_id.eq(10)&changed.meter.eq(0)&changed.timestamp.eq(cutoff-pd.Timedelta(days=7))
    changed.loc[prior_mask,'meter_reading'] = 31.
    changed_snapshots = hf.build_snapshots(changed,roster,origins)
    assert not snapshots.equals(changed_snapshots)
    unchanged = ~(snapshots.building_id.eq(10)&snapshots.meter.eq(0)&snapshots.origin_index.eq(3))
    pd.testing.assert_frame_equal(snapshots.loc[unchanged],changed_snapshots.loc[unchanged])
    invalid_past = history.copy();invalid_past.loc[prior_mask,'meter_reading']=np.nan
    expect_error(lambda:hf.build_snapshots(invalid_past,roster,origins),'finite and nonnegative')
    # A gap prevents treating two separated zero observations as one continuous spell.
    gap_history = history.loc[~(history.building_id.eq(10)&history.meter.eq(1)&history.timestamp.eq(cutoff-pd.Timedelta(hours=2)))].copy()
    gap_s = hf.build_snapshots(gap_history,roster,origins)
    gap_row = gap_s.loc[gap_s.building_id.eq(10)&gap_s.meter.eq(1)&gap_s.origin_index.eq(3)].iloc[0]
    assert math.isclose(gap_row.history_log1p_spell_hours,math.log1p(1)) and gap_row.history_spell_left_censored==1
    # Attachment must handle shuffled snapshot rows and noncontiguous/duplicate indexes.
    meta = pd.DataFrame({'original_row_id':[101,102,103,104], 'building_id':[10,10,12,13],
        'meter':[1,0,0,0],'site_id':[1,1,1,1],
        'timestamp':[cutoff,cutoff+pd.Timedelta(hours=1487),cutoff+pd.Timedelta(hours=24),cutoff+pd.Timedelta(hours=1)],
        'meter_reading':[np.nan,1e9,-1e9,0.], 'target_log':[123.,-333.,np.nan,42.]},index=[99,7,99,-3])
    origin_array = np.array([3,3,3,3],dtype='int8')
    horizon = np.array([0,1487,24,1],dtype='uint16')
    features = hf.attach_snapshots(meta,origin_array,horizon,snapshots.iloc[::-1])
    assert features.index.equals(meta.index) and list(features.columns)==hf.ENGINEERED_COLUMNS
    assert all(str(dtype)=='float64' for dtype in features.dtypes)
    assert features.shape==(4,19)
    assert features.iloc[0].history_spell_left_censored==0 and features.iloc[1].history_spell_left_censored==1
    assert features.iloc[2].history_missing==1 and features.iloc[3].history_missing==0
    np.testing.assert_array_equal(features.forecast_horizon_hours,horizon)
    assert features.cutoff_month.eq(4).all()
    poisoned_meta=meta.copy();poisoned_meta['meter_reading']=42.;poisoned_meta['target_log']=-1e100
    pd.testing.assert_frame_equal(features,hf.attach_snapshots(poisoned_meta,origin_array,horizon,snapshots))
    expect_error(lambda:hf.attach_snapshots(meta,origin_array,horizon+1,snapshots),'0..1487')
    bad_horizon=horizon.copy();bad_horizon[0]=1
    expect_error(lambda:hf.attach_snapshots(meta,origin_array,bad_horizon,snapshots),'does not match')
    missing=snapshots.loc[~snapshots.building_id.eq(12)]
    expect_error(lambda:hf.attach_snapshots(meta,origin_array,horizon,missing),'missing snapshot key')
    expect_error(lambda:hf.build_snapshots(pd.concat([history,history.iloc[:1]]),roster,origins),'duplicate original_row_id')
    # One-observation window has population standard deviation zero.
    one = history.loc[history.building_id.eq(11)].iloc[:1]
    single = hf.build_snapshots(one,roster,{3:cutoff})
    assert single.loc[single.building_id.eq(11),'history_std_log_30d'].iloc[0]==0
    assert initial=={p.name:sha(p) for p in paths}
    checks = {'status':'passed_synthetic_only', 'production_data_files_read':[], 'base_models_fitted':0,
        'real_target_feature_generation':False, 'source_sha256':initial,
        'schema':{'META':hf.META,'CUTOFF_COLUMNS':hf.CUTOFF_COLUMNS,
                  'LEVEL_COLUMNS':hf.LEVEL_COLUMNS,'STATE_COLUMNS':hf.STATE_COLUMNS,
                  'ENGINEERED_COLUMNS':hf.ENGINEERED_COLUMNS},
        'synthetic_history_rows':len(history),'snapshot_rows':len(snapshots),'attached_rows':len(meta),
        'checks':{'independent_scalar_window_mean_std_count_zero_fraction_oracle':True,
            'inclusive_lower_window_exclusive_cutoff_edges':True, 'population_std_ddof0_and_singleton':True,
            'future_current_poison_and_added_future_row_invariant':True,
            'prior_positive_control_changes_only_allowed_pair_origin':True,
            'invalid_actual_past_rejected':True, 'pair_and_meter_separation':True,
            'missing_hour_breaks_spell':True, 'start_of_history_gap_and_observed_transition_censoring':True,
            'jan1_empty_and_future_only_cold_pairs':True, 'stale_history_distinct_from_empty_recent_window':True,
            'unknown_energy_state_age_duration_nan_counts0_flag1':True,
            'shuffled_snapshots_and_noncontiguous_duplicate_input_index_alignment':True,
            'input_target_columns_ignored_by_attach':True,
            'mismatched_horizon_missing_keys_and_duplicate_ids_rejected':True,
            'schema_exact_19_and_all_float64':True, 'inputs_and_source_hashes_unchanged':True}}
    output.write_text(json.dumps(checks,indent=2),encoding='utf-8')
    frozen = {'status':'code_and_synthetic_outcome_frozen_no_real_feature_admission',
        'created_utc':pd.Timestamp.now(tz='UTC').isoformat(), 'source_sha256':initial,
        'synthetic_checks_sha256':sha(output), 'synthetic_status':checks['status'],
        'real_targets_or_model_outputs_read':False,
        'admission':'Root must authorize real feature generation and any model fit separately.'}
    freeze.write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    print(json.dumps({'status':checks['status'],'source_sha256':initial,
                      'synthetic_checks_sha256':sha(output),'freeze_sha256':sha(freeze)},indent=2),flush=True)


if __name__=='__main__':main()
