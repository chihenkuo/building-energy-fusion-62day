"""Independent scalar checks; synthetic inputs only, no data/model I/O."""
import os
import sys
sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'rank1_comparator' / 'rank1_features.py'
EXPECTED = '29aa22916aeb27b3472daff975abc631ea1be4ede79b6d93f7572fbedfa0702b'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(SOURCE) == EXPECTED
spec = importlib.util.spec_from_file_location('review_rank1_helper', SOURCE)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
checks = {}

# Define the graph independently, rather than using the helper's graph.
GRAPH = [
    ('gte_hour', ('hour',), ()), ('gte_weekday', ('weekday',), ()),
    ('gte_building_id', ('building_id',), ()), ('gte_meter', ('meter',), ()),
    ('gte_meter_hour', ('meter','hour'), ('gte_meter','gte_hour')),
    ('gte_meter_weekday', ('meter','weekday'), ('gte_meter','gte_weekday')),
    ('gte_meter_building_id', ('meter','building_id'), ('gte_meter','gte_building_id')),
    ('gte_meter_building_id_hour', ('meter','building_id','hour'), ('gte_meter_building_id','gte_meter_hour')),
    ('gte_meter_building_id_weekday', ('meter','building_id','weekday'), ('gte_meter_building_id','gte_meter_weekday')),
]
FINAL = ['gte_meter_building_id_hour', 'gte_meter_building_id_weekday']
def records(frame):
    return [dict(building_id=int(r.building_id), meter=int(r.meter),
                 hour=r.timestamp.hour, weekday=r.timestamp.dayofweek)
            for r in frame.itertuples()]

def scalar_fit(frame, values):
    rows = records(frame)
    y = [float(v) for v in values]
    global_mean = statistics.mean(y)
    tables, enc = {}, {}
    for name, cols, parents in GRAPH:
        prior = [statistics.mean([enc[p][i] for p in parents]) if parents else global_mean
                 for i in range(len(rows))]
        groups = {}
        for i,r in enumerate(rows): groups.setdefault(tuple(r[c] for c in cols), []).append(i)
        table = {}
        for key, idx in groups.items():
            vals = [y[i] for i in idx]
            n, mu = len(idx), statistics.mean(vals)
            var = statistics.variance(vals) if n >= 2 else math.nan
            pr = statistics.mean([prior[i] for i in idx])
            post = ((1e-6*pr*var+n*mu)/(1e-6*var+n)
                    if n >= 2 and math.isfinite(var) and var > 0 else math.nan)
            table[key] = dict(n=n, mu_mle=mu, sig2_mle=var, mu_prior=pr, posterior=post)
        enc[name] = []
        for i,r in enumerate(rows):
            v = table[tuple(r[c] for c in cols)]['posterior']
            enc[name].append(v if math.isfinite(v) else prior[i])
        tables[name] = table
    return global_mean, tables

def scalar_transform(frame, glob, tables):
    output=[]
    for row in records(frame):
        values={}
        for name,cols,parents in GRAPH:
            prior=statistics.mean([values[p] for p in parents]) if parents else glob
            v=tables[name].get(tuple(row[c] for c in cols), {}).get('posterior', math.nan)
            values[name]=v if math.isfinite(v) else prior
        output.append([values[c] for c in FINAL])
    return np.asarray(output)

def close(a,b,tol=2e-12): np.testing.assert_allclose(a,b,rtol=tol,atol=tol,equal_nan=True)
fit = pd.DataFrame({
    'building_id':[0,0,0,0,1,1,1,2,2,2,3,3,4,0,0,1],
    'meter':[0,0,0,1,0,0,1,1,1,1,2,2,2,0,0,0],
    'timestamp':pd.to_datetime(['2016-01-01 00:00','2016-01-08 00:00','2016-01-02 01:00',
      '2016-01-01 00:00','2016-01-01 00:00','2016-01-08 00:00','2016-01-02 01:00',
      '2016-01-01 02:00','2016-01-08 02:00','2016-01-02 03:00','2016-01-03 04:00',
      '2016-01-10 04:00','2016-01-04 05:00','2016-01-03 00:00','2016-01-04 01:00',
      '2016-01-03 00:00']),
}, index=[7,2,7,8,0,1,3,9,4,4,6,6,10,0,8,2])
z = np.array([0,2,0,3,4,4,5,6,8,9,0,0,7,1,2,3], dtype='float32')
snapshot=fit.copy(deep=True)
state=h.fit_static_gte(fit,z)
glob,tables=scalar_fit(fit,z)
close(state['global_mean'],glob)
table_rows=0
for name,cols,_ in GRAPH:
    actual=state['group_stats'][name]
    assert len(actual)==len(tables[name])
    for row in actual.to_dict('records'):
        expected=tables[name][tuple(row[c] for c in cols)]
        for k in ['n','mu_mle','sig2_mle','mu_prior','posterior']: close(row[k],expected[k])
        table_rows+=1
pd.testing.assert_frame_equal(snapshot,fit)
checks['nine_tables_independent_scalar_means_variance_priors_posterior']=True

query=pd.DataFrame({'building_id':[0,1,3,4,999,999,0,2], 'meter':[0,0,2,2,0,3,0,1],
    'timestamp':pd.to_datetime(['2016-01-15 00:00','2016-01-15 00:00','2016-01-17 04:00',
      '2016-01-18 05:00','2016-01-15 00:00','2016-01-20 23:00','2016-01-15 22:00',
      '2016-01-15 02:00'])},index=[4,4,0,8,9,1,5,0])
qout=h.transform_static_gte(query,state)
assert qout.index.equals(query.index)
close(qout.to_numpy(),scalar_transform(query,glob,tables))
assert math.isnan(tables['gte_meter_building_id_hour'][(2,3,4)]['posterior'])
assert math.isnan(tables['gte_meter_building_id_hour'][(2,4,5)]['posterior'])
checks['zero_variance_singleton_known_unseen_meter_building_hour_fallback']=True
poison=query.assign(meter_reading=np.nan, target_log=-np.inf, z='do not inspect')
pd.testing.assert_frame_equal(qout,h.transform_static_gte(poison,state))
permutation=np.array([7,3,0,4,2,6,5,1])
close(h.transform_static_gte(poison.iloc[permutation],state).to_numpy(),qout.iloc[permutation].to_numpy())
for i in range(len(query)):
    close(h.transform_static_gte(query.iloc[[i]],state).to_numpy()[0],qout.iloc[i].to_numpy())
try:
    h.fit_static_gte(fit,z.astype('float64'))
    raise AssertionError('float64 target unexpectedly accepted')
except ValueError: pass
checks['transform_poison_target_partition_order_duplicate_index_invariance']=True
checks['identical_float32_fit_target_required']=True

# Exercise the exact table serialization intended by the state interface, synthetic only.
roundtrip=copy.deepcopy(state)
tmp=OUT/'synthetic_state_tables'
tmp.mkdir(exist_ok=True)
for name,_,_ in GRAPH:
    p=tmp/(name+'.parquet')
    state['group_stats'][name].to_parquet(p,index=False)
    roundtrip['group_stats'][name]=pd.read_parquet(p).sample(frac=1,random_state=7)
pd.testing.assert_frame_equal(qout,h.transform_static_gte(query,roundtrip))
checks['synthetic_state_parquet_roundtrip_and_table_order_invariance']=True

uframe=pd.DataFrame({'site_id':[0,0,1,15,0,5], 'meter':[0,1,0,3,0,0]})
factors=h.unit_factor(uframe)
close(factors,[.2931,1,1,1,.2931,1])
y=np.array([0,1,12,10000,.02,1e15],dtype='float64'); old=y.copy()
zz=h.transform_target(y,factors)
assert zz.dtype==np.dtype('float32')
close(zz,np.array([math.log1p(v*c) for v,c in zip(y,factors)],dtype='float32'))
np.testing.assert_array_equal(y,old)
close(h.inverse_native_log(zz,factors),np.log1p(y),tol=2e-6)
exact_z=np.array([math.log1p(v*c) for v,c in zip(y,factors)])
close(h.inverse_native_log(exact_z,factors),np.log1p(y))
close(h.inverse_native_log([-4,0,1000,1000],[.2931,.2931,.2931,1]),[0,0,1000-math.log(.2931),1000])
checks['site0_meter0_only_float32_transform_native_inverse_negative_zero_large']=True

# Unsorted actual rows with gaps and two sites; scalar ROW-window reference.
wrows=[]
for site,count in [(0,80),(1,9)]:
    for i in range(count):
        t=pd.Timestamp('2016-01-01')+pd.Timedelta(hours=2*i+(site*5))
        row={'site_id':site,'timestamp':t}
        for j,c in enumerate(h.WEATHER): row[c]=float(i+10*site+j/10)
        if i%11==0: row['air_temperature']=math.nan
        wrows.append(row)
weather=pd.DataFrame(wrows).sample(frac=1,random_state=21)
wout=h.build_weather_features(weather)
assert len(wout)==len(weather)
manual=weather.sort_values(['site_id','timestamp'],kind='stable').reset_index(drop=True)
manual['timestamp']=manual['timestamp']+pd.to_timedelta(manual.site_id.map({0:-5,1:0}),unit='h')
for c in h.WEATHER: manual[c]=manual[c].astype('float32')
assert wout.timestamp.equals(manual.timestamp)
close(wout[h.WEATHER].to_numpy(),manual[h.WEATHER].to_numpy())
for site in [0,1]:
    ids=np.flatnonzero(manual.site_id.to_numpy()==site)
    vals=manual.iloc[ids].air_temperature.to_numpy(dtype='float64')
    for k in [7,73]:
        means=[]; stds=[]
        for i in range(len(vals)):
            good=[float(v) for v in vals[max(0,i-k//2):min(len(vals),i+k//2+1)] if math.isfinite(v)]
            means.append(statistics.mean(good) if good else math.nan)
            stds.append(statistics.stdev(good) if len(good)>=2 else math.nan)
        close(wout.iloc[ids][f'air_temperature_mean_lag{k}'],np.asarray(means,dtype='float32'),tol=2e-7)
        close(wout.iloc[ids][f'air_temperature_std_lag{k}'],np.asarray(stds,dtype='float32'),tol=2e-7)
checks['centered_actual_rows_7_73_offsets_gaps_missing_ddof1_scalar_oracle']=True
later=weather.copy()
changed=(later.site_id==0)&(later.timestamp==pd.Timestamp('2016-01-01 10:00'))
assert changed.sum()==1
later.loc[changed,'air_temperature']+=100
changedw=h.build_weather_features(later)
for k in [7,73]:
    actual_changed=np.flatnonzero(~np.isclose(wout[f'air_temperature_mean_lag{k}'],changedw[f'air_temperature_mean_lag{k}'],equal_nan=True))
    expected_changed=np.arange(max(0,5-k//2),min(80,5+k//2+1))
    np.testing.assert_array_equal(actual_changed,expected_changed)
checks['later_observed_weather_affects_exact_centered_context_only']=True

meta=query.copy()
meta['site_id']=[0,0,1,1,0,1,1,0]
meta['primary_use']=['Office','Education','Office','Unknown',None,'Office','Education','Office']
meta['square_feet']=[100,200,300,400,500,600,700,800]
meta['year_built']=[1900,2000,1987,np.nan,1960,2020,1999,1975]
meta['floor_count']=[1,np.nan,3,4,5,6,7,8]
meta.loc[:, 'timestamp']=pd.to_datetime(['2016-01-01 00:00','2016-01-01 00:00','2016-01-01 05:00',
    '2016-01-01 05:00','2016-01-01 01:00','2016-01-01 07:00','2016-01-01 09:00','2016-01-01 03:00'])
for c in h.WEATHER: meta[c]=-999999
meta['meter_reading']='poison'; meta['target_log']=np.inf
features=h.make_features(meta,wout,state,['Education','Office'])
protocol=json.loads((SOURCE.parent/'protocol.json').read_text(encoding='utf-8'))
assert features.columns.tolist()==protocol['features'] and len(features.columns)==28
assert features.index.equals(meta.index)
assert set(features.select_dtypes('int32').columns)==set(h.CATS)
assert all(features[c].dtype==np.dtype('float32') for c in features.columns if c not in h.CATS)
close(features.square_feet,meta.square_feet)
close(features.year_built,meta.year_built-1900)
close(features.iloc[0][['weekday_x','weekday_y']],[1,0])
assert features.iloc[0].weekday==4 and features.iloc[0].is_holiday==1
assert features.primary_use.tolist()==[1,0,1,-1,-1,1,0,1]
for i in range(len(meta)):
    single=h.make_features(meta.iloc[[i]],wout,state,['Education','Office'])
    close(single.to_numpy()[0],features.to_numpy()[i])
    row=meta.iloc[i]; f=features.iloc[i]; bm=int(row.building_id)*4+int(row.meter)
    assert f.building_hour==bm*24+row.timestamp.hour
    assert f.building_weekday==bm*7+row.timestamp.dayofweek
    assert f.building_weekday_hour==bm*168+row.timestamp.dayofweek*24+row.timestamp.hour
    match=wout[(wout.site_id==row.site_id)&(wout.timestamp==row.timestamp)]
    expected=match.iloc[0][h.WEATHER].to_numpy(dtype='float64') if len(match) else np.full(7,np.nan)
    close(f[h.WEATHER].to_numpy(dtype='float64'),expected)
    assert not np.any(f[h.WEATHER].to_numpy(dtype='float64')==-999999)
targetless=meta.drop(columns=['meter_reading','target_log'])
pd.testing.assert_frame_equal(features,h.make_features(targetless,wout,state,['Education','Office']))
checks['exact28_schema_nine_stable_categories_metadata_epochphase_holiday']=True
checks['allseven_weather_replaced_and_poisoned_feature_targets_ignored']=True

assert sha(SOURCE)==EXPECTED
receipt={'status':'PASS_SYNTHETIC_ONLY','real_energy_rows_read':0,'real_model_fits':0,
         'source_sha256':EXPECTED,'independent_script_sha256':sha(Path(__file__)),
         'protocol_sha256':sha(SOURCE.parent/'protocol.json'),
         'synthetic_fit_rows':len(fit),'independent_group_rows_checked':table_rows,
         'synthetic_queries':len(query),'synthetic_weather_rows':len(weather),
         'checks':checks,'notes':'Independent scalar graph, sample variance, hierarchy and row-window arithmetic. Synthetic Parquet tables only. Does not admit actual preparation or fitting.'}
(OUT/'independent_synthetic_check.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt,indent=2))
