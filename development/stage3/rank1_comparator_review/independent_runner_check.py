"""Narrow synthetic runner edge checks. No real data reader or model fit allowed."""
import os, sys
sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import hashlib, importlib.util, json, math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'rank1_comparator'/'run_rank1.py'
EXPECTED='35f552f2bcba19eef5c6bde515b5669ce0db7a78b67ba8520b7d5569b5ce911a'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(SOURCE)==EXPECTED
sys.path.insert(0,str(SOURCE.parent))
spec=importlib.util.spec_from_file_location('review_rank1_runner',SOURCE)
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
checks={}

def denied(*a,**k): raise AssertionError('Real data read / fit forbidden in synthetic review')
with patch.object(pd,'read_parquet',denied),patch.object(pd,'read_csv',denied),\
     patch.object(np,'load',denied),patch.object(pq,'read_table',denied),\
     patch.object(pq,'read_schema',denied),patch.object(lgb.LGBMRegressor,'fit',denied):
    r.check_code_contract()
    for invoke in [lambda:r.admission_check(None),lambda:r.fit_release_check(None,Path('synthetic'))]:
        try: invoke()
        except PermissionError: pass
        else: raise AssertionError('Missing release unexpectedly allowed')
    checks['missing_preparation_and_fit_release_rejected_without_readers']=True

    # Deliberately nonmonotonic ES ID order; within-meter order must follow that order.
    frame=pd.DataFrame({'original_row_id':[100,101,102,103,104,105,106,107],
                        'meter':[0,1,0,2,1,3,0,2], 'site_id':[0,0,1,0,2,0,0,1],
                        'meter_reading':[0.,2.,3.,4.,5.,6.,100.,10.]})
    ids=frame.original_row_id.to_numpy(); earlyids=np.array([106,101,107,100,105,103])
    selected=r.select_order(frame,earlyids)
    np.testing.assert_array_equal(selected.original_row_id,earlyids)
    factors=np.array([.2931,1,1,1,1,1,.2931,1])
    native=np.log1p(frame.meter_reading.to_numpy(dtype='float32'))
    early=pd.Index(ids).get_indexer(earlyids)
    for meter in range(4):
        vi=np.flatnonzero(frame.meter.to_numpy()==meter)
        eg=early[frame.meter.to_numpy()[early]==meter]
        el=np.searchsorted(vi,eg)
        np.testing.assert_array_equal(vi[el],eg)
        expected_ids=[int(v) for v in earlyids if int(frame.loc[frame.original_row_id==v,'meter'].iloc[0])==meter]
        np.testing.assert_array_equal(ids[vi[el]],expected_ids)
        y=frame.meter_reading.to_numpy()[eg]
        z=np.asarray([math.log1p(v*c) for v,c in zip(y,factors[eg])],dtype='float32')
        pred=np.linspace(-.3,2.3,len(eg))
        calc=r.native_metric(native[eg],factors[eg],z)
        name,value,higher=calc(z.copy(),pred)
        manual=[math.log1p(math.expm1(max(float(p),0))/float(c)) for p,c in zip(pred,factors[eg])]
        expected=math.sqrt(sum((float(a)-b)**2 for a,b in zip(native[eg],manual))/len(eg))
        assert name=='native_rmsle_clipped' and higher is False and abs(value-expected)<1e-12
        try: calc(z+np.float32(1),pred)
        except AssertionError: pass
        else: raise AssertionError('Mismatched transformed early target was accepted')
    checks['unsorted_early_ids_per_meter_native_metric_independent_arithmetic']=True
    checks['wrong_transformed_early_target_rejected']=True

assert sha(SOURCE)==EXPECTED
receipt={'status':'PASS_SYNTHETIC_ONLY','source_sha256':EXPECTED,
         'independent_script_sha256':sha(Path(__file__)),
         'real_energy_rows_read':0,'real_model_fits':0,'checks':checks}
(OUT/'independent_runner_check.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt,indent=2))
