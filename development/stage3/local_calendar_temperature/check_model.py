"""Independent dense linear-algebra and temporal-boundary fixtures, no real data."""
import hashlib
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import model
from io_contract import dump, sha


def main():
    checks = []
    rng = np.random.default_rng(117)
    h = rng.integers(0, 168, 800); temp = rng.normal(18, 12, 800); temp[::31] = np.nan
    y = rng.uniform(0, 8, 800); w = rng.uniform(.1, 1, 800)
    for thermal in (False, True):
        x = model.design(temp, thermal)
        a, b = model.solve(h, x, y, w)
        matrix = np.column_stack((np.eye(168)[h], x))
        penalty = np.diag([4.0]*168 + [0.0] + [168.0]*(x.shape[1]-1))
        expected = np.linalg.solve(matrix.T @ (w[:, None]*matrix)+penalty, matrix.T @ (w*y))
        np.testing.assert_allclose(np.r_[a,b], expected, rtol=1e-10, atol=1e-10)
        checks.append('Schur solution equals independent dense penalized regression: '+str(thermal))
    for value in (0., 4.5):
        a, b = model.solve(np.array([12,12,48]), model.design(np.array([np.nan]*3), True), np.full(3,value), np.ones(3))
        np.testing.assert_allclose(a, 0, atol=1e-12); np.testing.assert_allclose(b, [value,0,0,0], atol=1e-12)
    checks.append('Zero and constant load with entirely missing temperature')
    stamp = pd.date_range('2016-05-01', periods=300, freq='h')
    meta = pd.DataFrame({'original_row_id':np.arange(600), 'building_id':np.repeat([0,1],300),
        'meter':0, 'site_id':0, 'timestamp':np.tile(stamp,2)})
    feat = pd.DataFrame({'hour_of_week':meta.timestamp.dt.dayofweek*24+meta.timestamp.dt.hour,
                         'air_temperature':rng.normal(18,8,600)})
    target = rng.uniform(0,8,600)
    original = model.fit(meta,feat,target,'2016-06-01','local_temperature')
    permutation = rng.permutation(600)
    perm = model.fit(meta.iloc[permutation],feat.iloc[permutation],target[permutation],'2016-06-01','local_temperature')
    np.testing.assert_allclose(original['calendar'],perm['calendar'],atol=1e-11)
    np.testing.assert_allclose(original['coefficients'],perm['coefficients'],atol=1e-11)
    checks.append('Input permutation does not alter fitted predictions')
    future = meta.iloc[:3].copy(); future['building_id'] = [0,1,2]
    future['timestamp'] = pd.Timestamp('2016-06-01')
    fx = feat.iloc[:3].copy(); fallback = np.array([99.,99.,7.])
    pred, seen = model.predict(original,future,fx,fallback)
    np.testing.assert_array_equal(seen,[True,True,False]); assert pred[2] == 7. and pred.dtype == np.float32
    checks.append('Unseen stream retains exact reference fallback; all prediction rows retained')
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'model.npz'; np.savez_compressed(p,**original)
        with np.load(p,allow_pickle=False) as archive: restored = {k:archive[k] for k in archive.files}
        np.testing.assert_array_equal(model.predict(restored,future,fx,fallback)[0],pred)
    checks.append('Saved coefficients replay exactly without pickle')
    corrupted = meta.copy(); corrupted.loc[0,'timestamp'] = pd.Timestamp('2016-06-01')
    try: model.fit(corrupted,feat,target,'2016-06-01','local_temperature')
    except ValueError: pass
    else: raise AssertionError('Origin target was accepted')
    checks.append('Target at forecast origin rejected before fitting')
    older = meta.copy(); older['timestamp'] -= pd.Timedelta(days=180)
    empty = model.fit(older,feat,target,'2016-06-01','local_temperature')
    p,s = model.predict(empty,future,fx,fallback)
    np.testing.assert_array_equal(p,fallback.astype('float32')); assert not s.any()
    checks.append('No recent training observations yields fallback for every stream')
    oldrow = meta.iloc[[0]].copy(); oldrow['original_row_id'] = 1000; oldrow['timestamp'] = pd.Timestamp('2016-01-01')
    combined = pd.concat([meta,oldrow],ignore_index=True); xf = pd.concat([feat,feat.iloc[[0]]],ignore_index=True)
    changed = model.fit(combined,xf,np.r_[target,99999.],'2016-06-01','local_temperature')
    np.testing.assert_array_equal(changed['calendar'],original['calendar'])
    checks.append('Out-of-window target perturbation has exactly no effect')
    changed_y = target.copy(); changed_y[300:] += 10
    changed = model.fit(meta,feat,changed_y,'2016-06-01','local_temperature')
    np.testing.assert_array_equal(changed['coefficients'][0],original['coefficients'][0])
    np.testing.assert_array_equal(changed['calendar'][0],original['calendar'][0])
    checks.append('Other-building target perturbation has exactly no local coefficient effect')
    out = Path(__file__).with_name('model_checks_v1.json')
    dump(out, {'status':'PASS_SYNTHETIC_NUMERICAL_AND_TEMPORAL_CHECKS','checks':checks,
               'project_data_read':False,'real_project_model_fits':0,
               'source_sha256':{str(Path(model.__file__).resolve()):sha(model.__file__),str(Path(__file__).resolve()):sha(__file__)}})
    print(out)


if __name__ == '__main__': main()
