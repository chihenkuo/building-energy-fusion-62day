"""Fixed training-only history/occupancy characterization; no energy model fits."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2)
pa.set_io_thread_count(2)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / 'data_cache/train_month01_06.parquet'
IDS = ROOT / 'stage3/preparation/full_clean_train_row_ids.npy'
PREP = ROOT / 'stage3/preparation/manifest.json'
OUT = HERE / 'run_v1'
CUTOFFS = ['2016-02-01', '2016-03-01', '2016-04-01']
WINDOWS = [('days_01_07', 0, 7), ('days_08_30', 7, 30), ('days_31_62', 30, 62)]
COLS = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp', 'meter_reading']
LEGACY = ['building_1099', 'early_meter0_building_le104', 'remainder']

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def rate_bin(x):
    if pd.isna(x): return 'unknown'
    if x == 0: return '0'
    if x <= .01: return '(0,.01]'
    if x <= .1: return '(.01,.1]'
    if x <= .5: return '(.1,.5]'
    if x <= .9: return '(.5,.9]'
    if x < 1: return '(.9,1)'
    return '1'

def duration_bin(x, age=False):
    if pd.isna(x): return 'unknown'
    if x == 1: return '1h'
    if x <= 24: return '(1,24]h' if age else '2-24h'
    if x <= 168: return '(24,168]h' if age else '25-168h'
    return '>168h'

def snapshot(clean, roster, cutoff):
    """All target access is restricted before cutoff; future values may be NaN."""
    cutoff = pd.Timestamp(cutoff)
    past = clean.loc[clean.timestamp.lt(cutoff)].sort_values(['building_id', 'meter', 'timestamp'])
    rows = []
    for (b, m), g in past.groupby(['building_id', 'meter'], sort=False):
        ts = g.timestamp.to_numpy(dtype='datetime64[h]').astype(np.int64)
        y = g.meter_reading.to_numpy(dtype=np.float64)
        assert np.isfinite(y).all() and (y >= 0).all()
        z = y == 0
        n = len(g)
        start = n - 1
        while start > 0 and ts[start] - ts[start - 1] == 1 and z[start] == z[start - 1]:
            start -= 1
        no_prior = start == 0
        gap = bool(start > 0 and ts[start] - ts[start - 1] != 1)
        age = float((cutoff - g.timestamp.iloc[-1]).total_seconds() / 3600)
        assert age >= 1
        rows.append(dict(building_id=int(b), meter=int(m), history_n=n,
            history_zero_count=int(z.sum()), historical_zero_fraction=float(z.mean()),
            last_timestamp=g.timestamp.iloc[-1], first_history_timestamp=g.timestamp.iloc[0],
            prior_state='zero' if z[-1] else 'positive', age_hours=age,
            trailing_missing_hours=age - 1, observed_run_hours=n-start,
            left_censored_no_prior_observation=no_prior, left_censored_gap=gap,
            left_censor_reason='no_prior_observation' if no_prior else ('gap' if gap else 'observed_transition'),
            right_censored_at_cutoff=age == 1, right_censored_trailing_gap=age > 1,
            observed_history_transitions=int(((np.diff(ts) == 1) & (z[1:] != z[:-1])).sum()),
            observed_history_gap_count=int((np.diff(ts) != 1).sum())))
    hist = pd.DataFrame(rows)
    if not len(hist):
        hist = pd.DataFrame(columns=['building_id', 'meter', 'history_n', 'history_zero_count',
            'historical_zero_fraction', 'last_timestamp', 'first_history_timestamp', 'prior_state',
            'age_hours', 'trailing_missing_hours', 'observed_run_hours',
            'left_censored_no_prior_observation', 'left_censored_gap', 'left_censor_reason',
            'right_censored_at_cutoff', 'right_censored_trailing_gap',
            'observed_history_transitions', 'observed_history_gap_count'])
    result = roster.merge(hist, on=['building_id', 'meter'], how='left', validate='one_to_one')
    result['history_known'] = result.history_n.notna()
    result['history_status'] = np.where(result.history_known, 'known', 'unknown')
    result['history_n'] = result.history_n.fillna(0).astype(np.int64)
    result['prior_state'] = result.prior_state.fillna('unknown')
    result['left_censor_reason'] = result.left_censor_reason.fillna('unknown')
    result['historical_zero_bin'] = result.historical_zero_fraction.map(rate_bin)
    result['age_bin'] = result.age_hours.map(lambda x: duration_bin(x, True))
    result['run_bin'] = result.observed_run_hours.map(duration_bin)
    result['cutoff'] = cutoff
    return result

def legacy_group(df):
    return np.select([df.building_id.eq(1099),
        df.building_id.le(104) & df.meter.eq(0) & df.timestamp.lt(pd.Timestamp('2016-05-20'))],
        LEGACY[:2], default=LEGACY[2])

def summarize_group(g):
    n = g.future_n.to_numpy(np.float64)
    zero = g.future_zero_n.to_numpy(np.float64)
    observed = n > 0
    known = g.history_known.to_numpy(bool)
    nk = n[known].sum()
    return dict(roster_pairs=len(g), roster_buildings=int(g.building_id.nunique()),
        history_known_pairs=int(known.sum()), history_unknown_pairs=int((~known).sum()),
        future_observed_pairs=int(observed.sum()), future_unobserved_pairs=int((~observed).sum()),
        future_observed_buildings=int(g.loc[observed, 'building_id'].nunique()),
        observed_hours=int(n.sum()), theoretical_roster_hours=int(g.theoretical_hours.sum()),
        observed_zero_hours=int(zero.sum()),
        observed_zero_fraction_micro=float(zero.sum()/n.sum()) if n.sum() else None,
        observed_zero_fraction_macro=float(np.mean(zero[observed]/n[observed])) if observed.any() else None,
        future_observations_per_pair_min=int(n.min()),
        future_observations_per_pair_median=float(np.median(n)),
        future_observations_per_pair_max=int(n.max()),
        historical_zero_fraction_future_support_weighted=float(np.sum(n[known]*g.loc[known, 'historical_zero_fraction'])/nk) if nk else None,
        future_zero_fraction_history_known_only=float(zero[known].sum()/nk) if nk else None,
        history_known_future_observed_hours=int(nk),
        history_transitions_across_pairs=int(g.observed_history_transitions.fillna(0).sum()))

def aggregate(table):
    specs = {'all': [], 'prior_state': ['prior_state'], 'history_status': ['history_status'],
        'historical_zero_bin': ['historical_zero_bin'],
        'state_by_historical_zero_bin': ['prior_state', 'historical_zero_bin'],
        'age_bin': ['age_bin'], 'run_bin': ['run_bin'], 'left_censor_reason': ['left_censor_reason'],
        'state_by_age_bin': ['prior_state', 'age_bin'],
        'state_by_run_bin': ['prior_state', 'run_bin']}
    records = []
    for meter_group in ['all', 'per_meter']:
        base = ['outcome_view', 'cutoff', 'horizon'] + (['meter'] if meter_group == 'per_meter' else [])
        for name, extra in specs.items():
            for key, g in table.groupby(base+extra, observed=True, sort=True, dropna=False):
                rec = dict(zip(base+extra, key))
                rec['cutoff'] = str(pd.Timestamp(rec['cutoff']).date())
                if meter_group == 'all': rec['meter'] = 'all'
                rec.update(stratification=name, **summarize_group(g))
                records.append(rec)
    return pd.DataFrame(records)

def synthetic_tests():
    ts = pd.to_datetime(['2016-01-01 00:00', '2016-01-01 01:00', '2016-01-01 03:00',
        '2016-01-01 04:00', '2016-01-01 05:00', '2016-01-01 06:00'])
    df = pd.DataFrame({'building_id': 1, 'meter': 0, 'site_id': 0, 'timestamp': ts,
        'meter_reading': [0.,0.,0.,0.,7.,4.]})
    df = pd.concat([df, pd.DataFrame({'building_id':[1,1], 'meter':[1,1], 'site_id':[0,0],
        'timestamp':pd.to_datetime(['2016-01-01 03:00','2016-01-01 04:00']), 'meter_reading':[0.,2.]})], ignore_index=True)
    roster = pd.DataFrame({'building_id':[1,1,2], 'meter':[0,1,0], 'site_id':[0,0,1]})
    cutoff = pd.Timestamp('2016-01-01 05:00')
    a = snapshot(df, roster, cutoff)
    future = df.copy()
    future.loc[future.timestamp.ge(cutoff), 'meter_reading'] = np.nan
    pd.testing.assert_frame_equal(a, snapshot(future, roster, cutoff))
    assert a.loc[0,'history_n'] == 4 and a.loc[0,'prior_state'] == 'zero'
    assert a.loc[0,'observed_run_hours'] == 2 and a.loc[0,'left_censor_reason'] == 'gap'
    assert a.loc[0,'age_hours'] == 1 and a.loc[0,'right_censored_at_cutoff']
    assert a.loc[1,'prior_state'] == 'positive' and a.loc[1,'observed_run_hours'] == 1
    assert a.loc[1,'left_censor_reason'] == 'observed_transition'
    assert a.loc[2,'prior_state'] == 'unknown' and pd.isna(a.loc[2,'historical_zero_fraction'])
    past = df.copy(); past.loc[0,'meter_reading'] = 9
    b = snapshot(past, roster, cutoff)
    assert b.loc[0,'historical_zero_fraction'] != a.loc[0,'historical_zero_fraction']
    late = snapshot(df.loc[df.timestamp.lt(cutoff)], roster, cutoff+pd.Timedelta(hours=3))
    assert late.loc[0,'age_hours'] == 4 and late.loc[0,'trailing_missing_hours'] == 3
    assert late.loc[0,'right_censored_trailing_gap']
    beginning = snapshot(df, roster, pd.Timestamp('2016-01-01 02:00'))
    assert beginning.loc[0,'observed_run_hours'] == 2 and beginning.loc[0,'left_censored_no_prior_observation']
    empty = snapshot(df, roster, pd.Timestamp('2016-01-01'))
    assert empty.prior_state.eq('unknown').all()
    assert [rate_bin(v) for v in [0,.01,.1,.5,.9,.99,1,np.nan]] == ['0','(0,.01]','(.01,.1]','(.1,.5]','(.5,.9]','(.9,1)','1','unknown']
    hs = [0, 167,168,719,720,1487,1488]
    assigned = [[name for name,lo,hi in WINDOWS if lo*24 <= h < hi*24] for h in hs]
    assert assigned == [['days_01_07'],['days_01_07'],['days_08_30'],['days_08_30'],['days_31_62'],['days_31_62'],[]]
    return {'status':'passed', 'strict_cutoff_and_poison_future_target_invariance':True,
        'past_target_positive_control':True, 'unknown_history_not_zero':True,
        'gap_breaks_spell_and_censors_onset':True, 'observed_transition_and_meter_separation':True,
        'age_gap_right_censoring':True, 'empty_history_and_left_censoring':True,
        'fixed_rate_bin_boundaries':True, 'exact_horizon_endpoints':True}

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--test-only', action='store_true')
    args = parser.parse_args()
    tests = synthetic_tests()
    if args.test_only:
        write_json(HERE/'synthetic_checks.json', tests); print(json.dumps(tests), flush=True); return
    assert not OUT.exists(), 'Refuse to overwrite an existing run.'
    OUT.mkdir()
    t0 = time.perf_counter()
    sources = [Path(__file__), HERE/'protocol.md', IDS, PREP, CACHE]
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    write_json(OUT/'run_start.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashes, cutoffs=CUTOFFS, windows=WINDOWS, threads=2,
        target_scope='January-June cache only; clean history, clean and raw observed outcomes',
        model_fits=0, hyperparameter_search=False, synthetic_tests=tests))
    print('SOURCE FREEZE SAVED; reading January-June only', flush=True)
    ids = np.load(IDS, allow_pickle=False)
    assert len(ids)==9543337 and np.all(np.diff(ids)>0)
    prep = json.loads(PREP.read_text(encoding='utf-8'))
    assert hashlib.sha256(ids.astype('<i8', copy=False).tobytes()).hexdigest()==prep['clean_id_values_sha256_int64le']
    raw = pd.read_parquet(CACHE, columns=COLS).sort_values('original_row_id').reset_index(drop=True)
    assert len(raw)==9898185 and raw.original_row_id.is_unique
    assert raw.timestamp.ge(pd.Timestamp('2016-01-01')).all() and raw.timestamp.lt(pd.Timestamp('2016-07-01')).all()
    assert raw.timestamp.dt.floor('h').eq(raw.timestamp).all()
    assert not raw.duplicated(['building_id','meter','timestamp']).any()
    y = raw.meter_reading.to_numpy(); assert np.isfinite(y).all() and (y>=0).all()
    raw['is_zero'] = y==0
    raw['legacy_group'] = legacy_group(raw)
    raw['is_clean'] = raw.original_row_id.isin(ids)
    assert np.array_equal(raw.loc[raw.is_clean,'original_row_id'].to_numpy(np.int64), ids)
    assert np.array_equal(raw.is_clean.to_numpy(), raw.legacy_group.eq('remainder').to_numpy())
    roster = raw[['building_id','meter','site_id']].drop_duplicates().sort_values(['building_id','meter']).reset_index(drop=True)
    assert not roster.duplicated(['building_id','meter']).any()
    clean = raw.loc[raw.is_clean, COLS]
    snapshots = []
    for cutoff in CUTOFFS:
        snapshots.append(snapshot(clean, roster, cutoff)); print('SNAPSHOT', cutoff, flush=True)
    snap = pd.concat(snapshots, ignore_index=True)
    # Actual target perturbation on one pair: post-cutoff values cannot change its feature snapshot.
    key = clean.groupby(['building_id','meter']).size().idxmax()
    small = clean.loc[clean.building_id.eq(key[0]) & clean.meter.eq(key[1])].copy()
    sr = roster.loc[roster.building_id.eq(key[0]) & roster.meter.eq(key[1])]
    for cutoff in CUTOFFS:
        original = snapshot(small, sr, cutoff)
        poisoned = small.copy(); poisoned.loc[poisoned.timestamp.ge(pd.Timestamp(cutoff)), 'meter_reading'] = np.nan
        pd.testing.assert_frame_equal(original, snapshot(poisoned, sr, cutoff))
    snap.to_parquet(OUT/'cutoff_snapshots.parquet', index=False)
    tables=[]; legacy_records=[]; reconciliations=[]
    for cutoff in CUTOFFS:
        c = pd.Timestamp(cutoff); s = snap.loc[snap.cutoff.eq(c)].copy()
        for horizon,lo,hi in WINDOWS:
            begin=c+pd.Timedelta(days=lo); end=c+pd.Timedelta(days=hi)
            assert end<=pd.Timestamp('2016-07-01')
            period=raw.loc[raw.timestamp.ge(begin)&raw.timestamp.lt(end)]
            for view in ['clean','raw']:
                observed=period.loc[period.is_clean] if view=='clean' else period
                counts=observed.groupby(['building_id','meter'], observed=True).agg(future_n=('is_zero','size'),future_zero_n=('is_zero','sum')).reset_index()
                table=s.merge(counts,on=['building_id','meter'],how='left',validate='one_to_one')
                for col in ['future_n','future_zero_n']: table[col]=table[col].fillna(0).astype(np.int64)
                table['future_zero_fraction']=table.future_zero_n.div(table.future_n.replace(0,np.nan))
                table['outcome_view']=view; table['horizon']=horizon; table['theoretical_hours']=(hi-lo)*24
                assert table.future_n.le(table.theoretical_hours).all()
                assert table.future_n.sum()==len(observed) and table.future_zero_n.sum()==observed.is_zero.sum()
                assert table.loc[table.future_n.eq(0),'future_zero_fraction'].isna().all()
                # Joining outcomes must not alter any historical field.
                pd.testing.assert_frame_equal(table[s.columns],s.reset_index(drop=True),check_dtype=True)
                tables.append(table)
                total_n=0; total_zero=0
                for legacy in LEGACY:
                    rows=observed.loc[observed.legacy_group.eq(legacy)]
                    lc=rows.groupby(['building_id','meter'],observed=True).agg(future_n=('is_zero','size'),future_zero_n=('is_zero','sum')).reset_index()
                    lg=s.merge(lc,on=['building_id','meter'],how='inner',validate='one_to_one')
                    lg['theoretical_hours']=(hi-lo)*24
                    total_n+=len(rows); total_zero+=int(rows.is_zero.sum())
                    # Only actual group-supported pairs in legacy table; unlike the complete main roster table.
                    for meter in ['all',0,1,2,3]:
                        gm=lg if meter=='all' else lg.loc[lg.meter.eq(meter)]
                        for state in ['all','zero','positive','unknown']:
                            gs=gm if state=='all' else gm.loc[gm.prior_state.eq(state)]
                            if not len(gs): continue
                            legacy_records.append(dict(outcome_view=view,cutoff=cutoff,horizon=horizon,
                                legacy_group=legacy,meter=meter,prior_state=state,**summarize_group(gs)))
                assert total_n==len(observed) and total_zero==int(observed.is_zero.sum())
                reconciliations.append(dict(cutoff=cutoff,horizon=horizon,view=view,n=len(observed),
                    zero_n=int(observed.is_zero.sum()),pair_and_legacy_counts_reconciled=True))
            print('OUTCOMES',cutoff,horizon,flush=True)
    all_tables=pd.concat(tables,ignore_index=True)
    all_tables.to_parquet(OUT/'pair_horizon_outcomes.parquet',index=False)
    summary=aggregate(all_tables)
    summary.to_csv(OUT/'stratified_summary.csv',index=False)
    pd.DataFrame(legacy_records).to_csv(OUT/'legacy_summary.csv',index=False)
    write_json(OUT/'validation.json',dict(synthetic=tests,actual_pair_future_poison_invariance=True,
        exact_clean_ids_and_legacy_mask=True,unique_hourly_keys=True,history_unchanged_after_outcome_join=True,
        missing_outcome_fraction_preserved=True,reconciliations=reconciliations))
    for p in sources: assert sha(p)==hashes[str(p.relative_to(ROOT))], f'Source changed: {p}'
    manifest=dict(status='completed',completed_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-t0,
        source_sha256=hashes,raw_rows=len(raw),clean_history_pool_rows=len(clean),roster_pairs=len(roster),
        roster_buildings=int(roster.building_id.nunique()),snapshot_rows=len(snap),pair_horizon_rows=len(all_tables),
        summary_rows=len(summary),targets_read_from=[str(CACHE)],forbidden_periods_read=False,
        no_model_fits=True,versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,pyarrow=pa.__version__),
        python_executable=sys.executable,platform=platform.platform(),
        artifacts_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
    write_json(OUT/'manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ['status','seconds','raw_rows','clean_history_pool_rows','roster_pairs','summary_rows']}),flush=True)

if __name__=='__main__':
    main()
