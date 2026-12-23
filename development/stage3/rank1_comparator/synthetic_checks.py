"""Synthetic-only independent numerical checks; never opens data caches."""
from pathlib import Path
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rank1_features as rf


def check_error(call):
    try:
        call()
    except (ValueError, KeyError):
        return
    raise AssertionError('Expected a rejected invalid input')


def scalar_state(frame, z):
    """Lists/dicts + scalar sums; independent of pandas group aggregation/lookup."""
    rows = []
    for _, r in frame.iterrows():
        t = pd.Timestamp(r.timestamp)
        rows.append(dict(building_id=int(r.building_id), meter=int(r.meter),
                         hour=t.hour, weekday=t.dayofweek))
    y = [float(v) for v in z]
    glob = math.fsum(y) / len(y)
    # Independently written hierarchy, not the production GROUPS constant.
    spec = [('gte_hour', ['hour'], []), ('gte_weekday', ['weekday'], []),
            ('gte_building_id', ['building_id'], []), ('gte_meter', ['meter'], []),
            ('gte_meter_hour', ['meter', 'hour'], ['gte_meter', 'gte_hour']),
            ('gte_meter_weekday', ['meter', 'weekday'], ['gte_meter', 'gte_weekday']),
            ('gte_meter_building_id', ['meter', 'building_id'], ['gte_meter', 'gte_building_id']),
            ('gte_meter_building_id_hour', ['meter', 'building_id', 'hour'],
             ['gte_meter_building_id', 'gte_meter_hour']),
            ('gte_meter_building_id_weekday', ['meter', 'building_id', 'weekday'],
             ['gte_meter_building_id', 'gte_meter_weekday'])]
    tables, encoded = {}, {}
    for name, keys, parents in spec:
        prior = [glob] * len(y) if not parents else [
            (encoded[parents[0]][i] + encoded[parents[1]][i]) / 2 for i in range(len(y))]
        members = {}
        for i, r in enumerate(rows):
            members.setdefault(tuple(r[k] for k in keys), []).append(i)
        tab = {}
        for key, indexes in members.items():
            n = len(indexes)
            mean = math.fsum(y[i] for i in indexes) / n
            variance = math.fsum((y[i] - mean)**2 for i in indexes) / (n-1) if n >= 2 else math.nan
            group_prior = math.fsum(prior[i] for i in indexes) / n
            posterior = ((1e-6 * group_prior * variance + n * mean) / (1e-6 * variance + n)
                         if n >= 2 and variance > 0 else math.nan)
            tab[key] = dict(n=n, mu_mle=mean, sig2_mle=variance, mu_prior=group_prior,
                            posterior=posterior)
        encoded[name] = []
        for i, r in enumerate(rows):
            v = tab[tuple(r[k] for k in keys)]['posterior']
            encoded[name].append(v if math.isfinite(v) else prior[i])
        tables[name] = tab
    return glob, spec, tables


def scalar_transform(frame, glob, spec, tables):
    result = []
    for _, r in frame.iterrows():
        t = pd.Timestamp(r.timestamp)
        keys = dict(building_id=int(r.building_id), meter=int(r.meter), hour=t.hour, weekday=t.dayofweek)
        e = {}
        for name, group, parents in spec:
            prior = glob if not parents else (e[parents[0]] + e[parents[1]]) / 2
            rec = tables[name].get(tuple(keys[k] for k in group))
            p = math.nan if rec is None else rec['posterior']
            e[name] = p if math.isfinite(p) else prior
        result.append([e['gte_meter_building_id_hour'], e['gte_meter_building_id_weekday']])
    return np.asarray(result, dtype='float64')


def fixture():
    records = [
        (0,0,'2016-01-01 00:00',0), (0,0,'2016-01-08 00:00',10),
        (0,0,'2016-01-15 00:00',100), (0,0,'2016-01-01 01:00',5),
        (0,0,'2016-01-08 01:00',5), (0,0,'2016-01-02 02:00',12),
        (1,0,'2016-01-01 00:00',7), (1,0,'2016-01-08 00:00',13),
        (1,1,'2016-01-01 00:00',90), (1,1,'2016-01-08 00:00',150),
        (2,2,'2016-01-02 03:00',0), (2,2,'2016-01-09 03:00',0),
        (3,3,'2016-01-03 05:00',600),
    ]
    f = pd.DataFrame(records, columns=['building_id','meter','timestamp','meter_reading'])
    f.timestamp = pd.to_datetime(f.timestamp)
    f['site_id'] = np.where(f.building_id == 0, 0, 1)
    f['primary_use'] = np.where(f.building_id < 2, 'Education', 'Office')
    f['square_feet'] = 10000.0 + f.building_id
    f['year_built'] = 2000.0
    f['floor_count'] = 2.0
    f['original_row_id'] = np.arange(len(f))
    f.index = [8,2,8,4,9,1,4,7,2,10,1,0,9]
    return f


def run():
    checks = {}
    fit = fixture()
    original = fit.copy(deep=True)
    c = rf.unit_factor(fit)
    expected_c = np.array([.2931 if r.site_id == 0 and r.meter == 0 else 1 for _,r in fit.iterrows()])
    np.testing.assert_array_equal(c, expected_c)
    z = rf.transform_target(fit.meter_reading.to_numpy(), c)
    np.testing.assert_array_equal(z, np.array([math.log1p(float(y)*v) for y,v in zip(fit.meter_reading,c)],dtype='float32'))
    assert z.dtype == np.float32
    np.testing.assert_allclose(rf.inverse_native_log(z,c), np.log1p(fit.meter_reading), rtol=1e-7, atol=2e-7)
    moderate = np.array([-2.,0.,.001,1.,5.,20.])
    factors = np.array([.2931,1.,.2931,1.,.2931,1.])
    expected = np.array([math.log1p(math.expm1(max(v,0))/a) for v,a in zip(moderate,factors)])
    np.testing.assert_allclose(rf.inverse_native_log(moderate,factors), expected, rtol=1e-13,atol=1e-13)
    assert np.isfinite(rf.inverse_native_log([1000.],[.2931])).all()
    checks['unit_factors_float64_log_float32_target_roundtrip_and_large_prediction'] = True

    state = rf.fit_static_gte(fit,z)
    glob,spec,tables = scalar_state(fit,z)
    np.testing.assert_allclose(state['global_mean'],glob,rtol=1e-14,atol=1e-14)
    assert len(state['group_stats']) == 9
    for name, keys, _ in spec:
        actual = state['group_stats'][name]
        assert len(actual) == len(tables[name])
        for _,r in actual.iterrows():
            expected = tables[name][tuple(int(r[k]) for k in keys)]
            for col in ['n','mu_mle','sig2_mle','mu_prior','posterior']:
                np.testing.assert_allclose(r[col],expected[col],rtol=1e-12,atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(rf.transform_static_gte(fit,state),scalar_transform(fit,glob,spec,tables),rtol=1e-12,atol=1e-12)
    query = fit.iloc[[5,2,11,12,8]].copy()
    query.iloc[0,query.columns.get_loc('building_id')] = 999
    query.iloc[1,query.columns.get_loc('timestamp')] = pd.Timestamp('2016-02-02 23:00')
    query.iloc[2,query.columns.get_loc('meter')] = 3
    transformed = rf.transform_static_gte(query,state)
    pd.testing.assert_index_equal(transformed.index,query.index)
    np.testing.assert_allclose(transformed,scalar_transform(query,glob,spec,tables),rtol=1e-12,atol=1e-12)
    assert np.isfinite(transformed.to_numpy()).all()
    checks['all_nine_tables_independent_scalar_hierarchy_singleton_zero_variance_unseen'] = True

    poison = query.copy()
    for col in ['meter_reading','target','target_log','y','z']:
        poison[col] = np.nan if col == 'meter_reading' else 1e50
    pd.testing.assert_frame_equal(transformed,rf.transform_static_gte(poison,state))
    pd.testing.assert_frame_equal(transformed,rf.transform_static_gte(query[['timestamp','building_id','meter']],state))
    z2=z.copy();z2[0]+=2
    state2=rf.fit_static_gte(fit,z2)
    assert not np.allclose(rf.transform_static_gte(fit,state),rf.transform_static_gte(fit,state2))
    checks['transform_target_poison_and_target_absence_invariant_fit_positive_control'] = True

    # Plain-table roundtrip in memory, including shuffled table row order.
    restored = {k:v for k,v in state.items() if k != 'group_stats'}
    restored['group_stats'] = {k:pd.DataFrame(v.to_dict('list')).iloc[::-1].reset_index(drop=True)
                              for k,v in state['group_stats'].items()}
    pd.testing.assert_frame_equal(transformed,rf.transform_static_gte(query,restored))
    checks['serializable_keyed_tables_and_query_duplicate_nonmonotonic_indices'] = True

    # Actual weather rows deliberately omit two hours. Windows count rows.
    times = pd.date_range('2016-01-01', periods=110, freq='h').delete([6,44])
    w = pd.DataFrame({'site_id':0,'timestamp':times})
    for j,col in enumerate(rf.WEATHER):
        w[col] = np.arange(len(w),dtype='float64') + j*1000
    w.loc[4,'air_temperature']=np.nan
    w2=w.iloc[:9].copy();w2.site_id=1
    w2[rf.WEATHER] = w2[rf.WEATHER]+5000
    raw=pd.concat([w,w2],ignore_index=True).sample(frac=1,random_state=6)
    weather=rf.build_weather_features(raw)
    assert len(weather)==len(raw)
    s=weather.loc[weather.site_id.eq(0)].reset_index(drop=True)
    pd.testing.assert_series_equal(s.timestamp,pd.Series(times-pd.Timedelta(hours=5),name='timestamp'))
    for j in [0,3,5,45,70,len(s)-1]:
        for width in (7,73):
            half=width//2
            a=w.air_temperature.to_numpy()[max(0,j-half):min(len(w),j+half+1)]
            a=a[np.isfinite(a)]
            mean=math.fsum(a)/len(a) if len(a) else math.nan
            var=math.fsum((v-mean)**2 for v in a)/(len(a)-1) if len(a)>1 else math.nan
            np.testing.assert_allclose(s.loc[j,f'air_temperature_mean_lag{width}'],np.float32(mean),rtol=1e-7,equal_nan=True)
            np.testing.assert_allclose(s.loc[j,f'air_temperature_std_lag{width}'],np.float32(math.sqrt(var)),rtol=1e-7,equal_nan=True)
    changed=raw.copy()
    target_time=w.timestamp.iloc[40]
    future_time=w.timestamp.iloc[42]
    changed.loc[(changed.site_id==0)&(changed.timestamp==future_time),'air_temperature']+=100
    future_weather=rf.build_weather_features(changed)
    key=(weather.site_id==0)&(weather.timestamp==target_time-pd.Timedelta(hours=5))
    assert weather.loc[key,'air_temperature_mean_lag7'].iloc[0] != future_weather.loc[key,'air_temperature_mean_lag7'].iloc[0]
    far=raw.copy()
    far.loc[(far.site_id==0)&(far.timestamp==w.timestamp.iloc[100]),'air_temperature']+=10000
    pd.testing.assert_frame_equal(weather.loc[key],rf.build_weather_features(far).loc[key])
    pd.testing.assert_frame_equal(weather.loc[weather.site_id==1],future_weather.loc[future_weather.site_id==1])
    singleton=raw.iloc[[0]].copy();singleton['air_temperature']=np.nan
    assert rf.build_weather_features(singleton)[rf.WEATHER_STATS].isna().all().all()
    singleton['air_temperature']=5
    single=rf.build_weather_features(singleton)
    assert single['air_temperature_mean_lag7'].iloc[0]==5 and np.isnan(single['air_temperature_std_lag7'].iloc[0])
    checks['weather_clock_actual_row_windows_ddof1_nan_edges_future_dependence_outside_window_site_separation'] = True

    meta=fit.iloc[[3,0,6,10]].copy()
    meta['timestamp']=[s.timestamp.iloc[45],pd.Timestamp('2016-01-01'),pd.Timestamp('2016-01-01'),pd.Timestamp('2017-01-01')]
    for col in rf.WEATHER:meta[col]=-99999.
    vocab=['Education','Office']
    features=rf.make_features(meta,weather,state,vocab)
    assert list(features)==rf.FEATURES and len(features.columns)==28 and len(rf.CATS)==9
    pd.testing.assert_index_equal(features.index,meta.index)
    assert all(features[c].dtype==np.int32 for c in rf.CATS)
    assert all(features[c].dtype==np.float32 for c in rf.FEATURES if c not in rf.CATS)
    np.testing.assert_array_equal(features.square_feet,meta.square_feet.astype('float32'))
    assert features.year_built.eq(100).all()
    assert features.iloc[1].weekday_x==1 and features.iloc[1].weekday_y==0
    assert features.iloc[1].is_holiday==1
    for i,r in enumerate(meta.itertuples()):
        at=weather.loc[(weather.site_id==r.site_id)&(weather.timestamp==r.timestamp)]
        for col in rf.WEATHER+rf.WEATHER_STATS:
            value=math.nan if len(at)==0 else float(at[col].iloc[0])
            np.testing.assert_allclose(features.iloc[i][col],value,equal_nan=True)
    other=meta.copy();other['meter_reading']=1e200;other['target']=np.nan
    pd.testing.assert_frame_equal(features,rf.make_features(other,weather,state,vocab))
    # Categories remain stable when the frame is split/reordered and labels coded.
    pd.testing.assert_frame_equal(features.iloc[[2,0]],rf.make_features(meta.iloc[[2,0]],weather,state,vocab))
    coded=meta.copy();coded['primary_use']=pd.Categorical(coded.primary_use,categories=vocab).codes
    pd.testing.assert_frame_equal(features,rf.make_features(coded,weather,state,vocab))
    keys0=rf.make_features(fit,weather,state,vocab)
    for col, keycols in [('building_hour',['building_id','meter','hour']),
                         ('building_weekday',['building_id','meter','weekday']),
                         ('building_weekday_hour',['building_id','meter','weekday','hour'])]:
        semantic={}
        for i,r in enumerate(fit.itertuples()):
            d={'building_id':r.building_id,'meter':r.meter,'hour':r.timestamp.hour,'weekday':r.timestamp.dayofweek}
            key=tuple(d[k] for k in keycols)
            code=int(keys0.iloc[i][col]);semantic.setdefault(code,set()).add(key)
        assert all(len(v)==1 for v in semantic.values())
    checks['exact28_schema_stable9_categories_calendar_allweather_replaced_alignment_and_target_poison'] = True

    pd.testing.assert_frame_equal(fit,original)
    check_error(lambda:rf.fit_static_gte(fit,z.astype('float64')))
    check_error(lambda:rf.fit_static_gte(fit,z[:-1]))
    check_error(lambda:rf.transform_target([-1.],[1.]))
    check_error(lambda:rf.inverse_native_log([np.nan],[1.]))
    check_error(lambda:rf.inverse_native_log([1.],[0.]))
    check_error(lambda:rf.build_weather_features(pd.concat([raw,raw.iloc[[0]]])))
    check_error(lambda:rf.make_features(meta,pd.concat([weather,weather.iloc[[0]]]),state,vocab))
    check_error(lambda:rf.unit_factor(pd.DataFrame({'site_id':[99],'meter':[0]})))
    check_error(lambda:rf.make_features(meta,weather,state,['Education','Education']))
    checks['inputs_unchanged_and_invalid_dtype_keys_shapes_factors_categories_rejected'] = True
    return checks


def main():
    dest=HERE/'synthetic_checks.json'
    if dest.exists():
        raise FileExistsError('Preserve prior results; do not overwrite a frozen synthetic report')
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   [HERE/'rank1_features.py',Path(__file__).resolve(),HERE/'protocol.json']}
    # Helper must not perform data I/O even if later accidentally extended.
    def forbidden(*a,**kw):
        raise AssertionError('Real/source data I/O is forbidden inside synthetic tests')
    with patch.object(pd,'read_csv',forbidden), patch.object(pd,'read_parquet',forbidden), \
         patch.object(np,'load',forbidden):
        checks=run()
    for name,h in source_hashes.items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    result=dict(status='PASS_SYNTHETIC_ONLY',created_utc=datetime.now(timezone.utc).isoformat(),
                checks=checks,check_groups=len(checks),source_sha256=source_hashes,
                feature_columns=rf.FEATURES,categorical_columns=rf.CATS,
                real_data_reads=False,real_features_generated=False,model_fits=0,
                frozen_helper_and_test_source=True,
                contract='CATS are stable int32; caller must pass categorical_feature=CATS to LightGBM')
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
