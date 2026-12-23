"""Descriptive energy-scale diagnostics on already exposed July-August DEV only."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import hashlib
import json
import math
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'energy_diagnostics_v1'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
FAMILIES = ['full_meter_lgb_native', 'full_meter_lgb_standard_clock_context']

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def main():
    assert not OUT.exists(), 'Preserve completed or failed run; use a reviewed new tag.'
    audit_path = HERE/'extended_cap_audits/audit_v1/audit.json'
    assert sha(audit_path) == '39700eba76d75528bceafa56be8d0094a369fd1416f529b4bc0057b8de70cc04'
    audit = load(audit_path)
    assert audit['status'] == 'PASS_COMPLETED_OUTPUT_ARITHMETIC_AUDIT'
    dev = ROOT/'data_cache/dev_month07_08.parquet'
    train_path = ROOT/'data_cache/train_month01_06.parquet'
    ids_path = HERE/'preparation/full_clean_train_row_ids.npy'
    assert sha(ids_path) == '7bb7192310df1dfc7ed78e81dd7e104075dc5c6fccc16c4633eff9d45ac92d17'
    old_path = HERE/'full_data_v1/dev_predictions.parquet'
    cap_path = HERE/'extended_cap_control/run_v1/dev_predictions.parquet'
    for p in (dev, old_path, cap_path):
        assert sha(p) == audit['audit_input_sha256'][str(p)], str(p)
    sources = {str(p): sha(p) for p in (Path(__file__), audit_path, dev, train_path, ids_path, old_path, cap_path)}
    OUT.mkdir()
    policy = {
        'scope': 'Retrospective descriptive analysis on exposed July-August 2016 DEV, not a new model selection criterion or held-out test.',
        'population': 'All original development rows; summaries use dimensionless building-meter metrics, never sums across incompatible native units.',
        'bias': '100 * (sum(predicted native reading)-sum(actual native reading))/sum(actual native reading), per building-meter; positive=overestimate.',
        'cvrmse': '100 * sqrt(mean((predicted-actual)^2))/mean(actual), per building-meter; population RMSE, no fitted-parameter degrees-of-freedom correction.',
        'high_load': 'actual>0 and actual>=linear 95th percentile of that pair\'s cleaned January-June native readings; threshold fit on prior training only; unseen pairs remain unassessable.',
        'high_under_fraction': 'High-load rows with prediction<actual / high-load rows, per pair.',
        'high_shortfall': '100 * sum(max(actual-prediction,0))/sum(actual) restricted to high-load rows, per pair.',
        'aggregation': 'Equal-weight building-meter means and medians, overall and per meter. Undefined zero-actual denominators excluded only from corresponding ratio, with explicit counts. Raw pair totals retained in CSV with native-unit labels.',
        'claim_limits': 'Observed available rows only, not complete building energy budgets. No retrofit labels, savings estimates, operational-cause attribution, significance or novelty claims.',
        'models': 'Four already independently audited full-data LGB variants; current incomplete capacity queue is not inspected or ranked.'
    }
    write(OUT/'policy_and_inputs_before_read.json', {'policy': policy, 'sha256': sources})
    raw = pd.read_parquet(dev, columns=META+['meter_reading'])
    assert len(raw)==3460272 and raw.original_row_id.is_unique
    assert raw.timestamp.min()==pd.Timestamp('2016-07-01') and raw.timestamp.max()==pd.Timestamp('2016-08-31 23:00')
    train = pd.read_parquet(train_path, columns=['original_row_id','building_id','meter','timestamp','meter_reading'])
    ids = np.load(ids_path)
    train = train.loc[train.original_row_id.isin(ids)].copy()
    assert len(train)==9543337 and train.original_row_id.is_unique
    np.testing.assert_array_equal(np.sort(train.original_row_id), np.sort(ids))
    assert train.timestamp.max()<pd.Timestamp('2016-07-01')
    train['pair'] = train.building_id.astype('int64')*4+train.meter.astype('int64')
    thresholds = train.groupby('pair').meter_reading.quantile(.95, interpolation='linear')
    thresholds.rename('train_q95_native').to_csv(OUT/'training_thresholds.csv')
    del train
    pair = (raw.building_id.astype('int64')*4+raw.meter.astype('int64')).to_numpy()
    y = raw.meter_reading.to_numpy(dtype='float64')
    assert np.isfinite(y).all() and (y>=0).all()
    q = pd.Series(pair).map(thresholds).to_numpy(dtype='float64')
    high = np.isfinite(q) & (y>0) & (y>=q)
    log_y = np.log1p(y.astype('float32')).astype('float64')
    rows, all_pair_rows, scalar_checks = [], [], []
    expected = {x['model']: x['rmsle'] for x in audit['models']}
    for path, names in ((old_path,FAMILIES),(cap_path,[f+'_cap9999' for f in FAMILIES])):
        frame = pd.read_parquet(path, columns=META+names)
        for c in META:
            np.testing.assert_array_equal(frame[c],raw[c])
        for name in names:
            p = frame[name].to_numpy(dtype='float64')
            assert np.isfinite(p).all() and (p>=0).all()
            rmsle = float(np.sqrt(np.mean((p-log_y)**2)))
            assert abs(rmsle-expected[name])<1e-12
            yp = np.expm1(p)
            assert np.isfinite(yp).all()
            d = pd.DataFrame({'pair':pair, 'y':y, 'yp':yp, 'se':(yp-y)**2,
                              'high_n':high.astype('int64'), 'high_y':np.where(high,y,0),
                              'high_under':(high & (yp<y)).astype('int64'),
                              'high_shortfall':np.where(high,np.maximum(y-yp,0),0)})
            g = d.groupby('pair').agg(n=('y','size'), actual_native=('y','sum'), predicted_native=('yp','sum'),
                                    sse_native=('se','sum'),high_n=('high_n','sum'),high_actual_native=('high_y','sum'),
                                    high_under_n=('high_under','sum'),high_shortfall_native=('high_shortfall','sum'))
            g['bias_pct'] = 100*(g.predicted_native-g.actual_native)/g.actual_native.replace(0,np.nan)
            g['abs_bias_pct'] = g.bias_pct.abs()
            g['cvrmse_pct'] = 100*np.sqrt(g.sse_native/g.n)/(g.actual_native/g.n).replace(0,np.nan)
            g['high_under_pct'] = 100*g.high_under_n/g.high_n.replace(0,np.nan)
            g['high_shortfall_pct'] = 100*g.high_shortfall_native/g.high_actual_native.replace(0,np.nan)
            g['building_id'] = g.index//4
            g['meter'] = g.index%4
            g['model'] = name
            # Independent Python scalar spot checks: extremes and evenly spaced pairs.
            check_ids = sorted(set([int(g.abs_bias_pct.idxmax()),int(g.cvrmse_pct.idxmax()),*g.index[::max(1,len(g)//12)].tolist()]))
            for k in check_ids:
                ix = np.flatnonzero(pair==k)
                sy = math.fsum(float(y[i]) for i in ix)
                sp = math.fsum(float(yp[i]) for i in ix)
                ss = math.fsum((float(yp[i])-float(y[i]))**2 for i in ix)
                if sy>0:
                    np.testing.assert_allclose(g.loc[k,['bias_pct','cvrmse_pct']].to_numpy(dtype=float),
                        [100*(sp-sy)/sy,100*math.sqrt(ss/len(ix))/(sy/len(ix))], rtol=1e-11,atol=1e-10)
                hi = [i for i in ix if high[i]]
                if hi:
                    sh = math.fsum(float(y[i]) for i in hi)
                    su = math.fsum(max(float(y[i])-float(yp[i]),0) for i in hi)
                    np.testing.assert_allclose(g.loc[k,['high_under_pct','high_shortfall_pct']].to_numpy(dtype=float),
                        [100*sum(yp[i]<y[i] for i in hi)/len(hi),100*su/sh],rtol=1e-11,atol=1e-10)
            scalar_checks.append({'model':name,'independent_scalar_pairs':len(check_ids),'status':'PASS_SPOT_CHECK'})
            for label, sub in [('all',g)]+[(f'meter_{m}',g.loc[g.meter==m]) for m in range(4)]:
                r = {'model':name,'stratum':label,'pairs':len(sub),'rows':int(sub.n.sum()),
                     'zero_actual_pairs':int(sub.actual_native.eq(0).sum()),'high_load_pairs':int(sub.high_n.gt(0).sum()),
                     'high_load_rows':int(sub.high_n.sum())}
                for metric in ('bias_pct','abs_bias_pct','cvrmse_pct','high_under_pct','high_shortfall_pct'):
                    valid = sub[metric].dropna()
                    r[metric+'_mean'] = float(valid.mean()) if len(valid) else None
                    r[metric+'_median'] = float(valid.median()) if len(valid) else None
                    r[metric+'_valid_pairs'] = len(valid)
                rows.append(r)
            all_pair_rows.append(g.reset_index())
            print(name, json.dumps(rows[-5]), flush=True)
    pd.concat(all_pair_rows,ignore_index=True).to_csv(OUT/'building_meter_metrics.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    for path, digest in sources.items():
        assert sha(path)==digest, path
    write(OUT/'verification.json',{'status':'PASS_DESCRIPTIVE_DIAGNOSTICS_WITH_SCALAR_SPOT_CHECKS',
          'rows':len(raw),'pairs':len(np.unique(pair)),'missing_prior_threshold_rows':int(np.isnan(q).sum()),
          'missing_prior_threshold_pairs':int(len(np.unique(pair[np.isnan(q)]))),
          'high_load_rows':int(high.sum()),'scalar_checks':scalar_checks,'policy':policy,
          'summary':rows,'source_sha256':sources,'fits':0,'sealed_labels_read':False})

if __name__=='__main__':
    main()
