"""No real fit: verify both origins preserve selector/refit and combined heads."""
import tempfile,types
import numpy as np
import pandas as pd
from common import *
import run_origin

calls=[]
def fake_prepared(entry):
    origin=entry['origin'];roles={}
    for name in ['inner_fit','inner_es','full_refit','score_raw']:
        n=16;meta=pd.DataFrame({'original_row_id':np.arange(n,dtype='int64'),'building_id':np.arange(n,dtype='int16'),'meter':np.repeat(np.arange(4,dtype='int8'),4),'site_id':np.zeros(n,dtype='int8'),'timestamp':pd.date_range(origin,periods=n,freq='h')})
        x=pd.DataFrame(np.ones((n,67),dtype='float32'),columns=['x'+str(i) for i in range(67)])
        roles[name]=types.SimpleNamespace(metadata=meta,features=x,target_log=None if name=='score_raw' else np.tile(np.array([0,1,2,3],dtype='float32'),4))
    return types.SimpleNamespace(roles=roles)
def fake_fit(**kw):
    need(len(kw['train_features'].columns)==67,'Feature contract lost')
    if kw['phase']=='selector':need(kw['inner_es_log_target'] is not None and kw['fixed_rounds'] is None,'Selector contract')
    else:need(kw['inner_es_log_target'] is None and kw['fixed_rounds']==3,'Outer targets supplied or rounds not frozen')
    d=kw['destination'];d.mkdir(parents=True);write(d/'receipt.json',{'mock_only':True})
    calls.append((kw['phase'],kw['head']))
    return {'rounds':3,'prediction':np.full(len(kw['predict_features']),.5 if kw['head']=='occurrence' else 2.)}
run_origin.prepared=fake_prepared;run_origin.estimator.fit_head=fake_fit
with tempfile.TemporaryDirectory() as td:
    root=Path(td);release=root/'release.json';write(release,{'source_pins':{},'prepared':[{'origin':o} for o in ORIGINS]})
    for origin in ORIGINS:
        out=root/origin;run_origin.run(release,sha(release),origin,out)
        c=read(out/'completion.json');need(c['real_model_fits']==16,'Expected16 fit calls')
        for meter in range(4):
            f=pd.read_parquet(out/f'meter{meter}_predictions.parquet');np.testing.assert_array_equal(f.prediction_log,np.ones(4,dtype='float32'))
    need(len(calls)==32,'Expected32 total mock fit calls')
    for offset in [0,16]:need(all(x[0]=='selector' for x in calls[offset:offset+8]) and all(x[0]=='refit' for x in calls[offset+8:offset+16]),'Selectors not frozen before refits')
write(HERE/'flow_checks.json',{'status':'PASS_TWO_ORIGIN_MOCK_CONTROL_FLOW','mock_calls':32,'real_model_fits':0,'checks':['Both origins:8selectors before8refits','Refits get no outer targets and use selected rounds','67features retained','Component multiplication and four-meter prediction identity preserved'],
     'backend_scope':'Unchanged matched_hurdle/estimator.py; prior real16fit receipts remain the real backend evidence.'})
print('PASS_TWO_ORIGIN_MOCK_CONTROL_FLOW',flush=True)
