"""Run in the original time-series runtime; no forecast-period labels."""
import sys,importlib.util,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;PARENT=TS/'learned_hybrid_v3'
sys.path.insert(0,str(PARENT));sys.path.insert(0,str(TS))
from panel import *
sp=importlib.util.spec_from_file_location('fixture_parent',PARENT/'run_gate.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
arrays={};cases=[]
for ds,origin in [('main','2016-06-01'),('external','2019-01-01')]:
    base,key,meta,loc,eligible,expert,state=p.outer_inputs(ds,origin)
    rows=np.random.default_rng(913).choice(np.flatnonzero(eligible),2048,replace=False)
    x,names=p.features(state,loc[rows],meta.horizon_hour.to_numpy()[rows],expert[rows])
    arrays[ds+'_rows']=rows;arrays[ds+'_experts']=expert[rows];arrays[ds+'_features']=x;arrays[ds+'_names']=np.array(names)
    cases.append(dict(dataset=ds,origin=origin,rows=2048))
rng=np.random.default_rng(20261009+90);arrays['rng1488']=np.sort(rng.choice(np.arange(1488),64,replace=False));arrays['rng50']=np.sort(rng.choice(np.arange(50),50,replace=False))
need(not (ROOT/'runtime_fixture.npz').exists(),'Fixture exists');np.savez_compressed(ROOT/'runtime_fixture.npz',**arrays)
write(ROOT/'runtime_fixture.json',dict(cases=cases,versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy']},fixture_sha256=sha(ROOT/'runtime_fixture.npz'),
    generator_sha256=sha(Path(__file__)),parent_release_sha256=sha(PARENT/'gate_release_v1.json'),history_values_read=True,forecast_period_target_values_read=False))
print('ACTUAL_RUNTIME_FEATURE_FIXTURE_READY')
