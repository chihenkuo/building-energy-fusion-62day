import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import json
from pathlib import Path
import numpy as np
from gate import *

ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(20261009)
yhist=rng.uniform(0,3,(3,672));mask=np.ones_like(yhist,dtype=bool);mask[0,::3]=False
a=history_state(yhist,mask);changed=yhist.copy();changed[~mask]=np.nan;b=history_state(changed,mask)
for key in a:np.testing.assert_array_equal(a[key],b[key])
zero=history_state(np.zeros((1,672)),np.ones((1,672),dtype=bool));assert zero['zero_fraction'][0]==1
s=np.array([0,1,2,0]);h=np.array([0,24,336,1487]);p=rng.uniform(0,4,(4,3));raw,names=features(a,s,h,p)
for group in GROUPS:
    chosen=selected_features(names,'no_'+group+'3');assert not set(GROUPS[group])&{names[i] for i in chosen}

# Analytic gradient checked against central finite differences, independent of optimizer.
x=np.column_stack([np.ones(31),rng.normal(size=(31,4))]);p=rng.uniform(0,4,(31,3));y=rng.uniform(0,4,31);w=rng.uniform(.5,2,31);w/=w.sum()
theta=rng.normal(scale=.2,size=x.shape[1]*2);args=(x,p,y,w,np.array([.2,.5,.3]),1.7,.001)
loss,grad=loss_gradient(theta,*args);numerical=np.zeros_like(theta)
for i in range(len(theta)):
    step=np.zeros_like(theta);step[i]=1e-6;numerical[i]=(loss_gradient(theta+step,*args)[0]-loss_gradient(theta-step,*args)[0])/2e-6
np.testing.assert_allclose(grad,numerical,rtol=1e-5,atol=1e-8)

# Global mixture recovers a known convex combination.
p=rng.uniform(0,5,(700,3));truth=p@np.array([.2,.3,.5]);global_exact=fit_global(p,truth,np.ones(len(p)))
np.testing.assert_allclose(global_exact['weights'],[.2,.3,.5],atol=1e-5)

# Held-out synthetic regime switching demonstrates actual conditional learning.
def toy(n):
    raw=rng.normal(size=(n,len(names)));signal=raw[:,0];p=np.tile([1.,3.,2.],(n,1));y=np.where(signal>=0,3.,1.)
    return raw,p,y
train,p,y=toy(1200);test,tp,ty=toy(800);w=np.ones(len(y));gm=fit_global(p,y,w)
reports=[]
for arm in ['generic3','conditional3','no_support3','no_stability3','no_horizon3','no_zero3']:
    model=fit_conditional(p,y,w,train,names,arm,gm)
    q,weights=predict(model,tp,test,names);constant,_=predict(gm,tp)
    mse=float(np.mean((q-ty)**2));control=float(np.mean((constant-ty)**2));assert mse<control*.3
    np.testing.assert_allclose(weights.sum(1),1,rtol=0,atol=1e-14)
    restored=json.loads(json.dumps(model));np.testing.assert_array_equal(predict(restored,tp,test,names)[0],q)
    reports.append({'arm':arm,'synthetic_holdout_mse':mse,'global_mse':control,'iterations':model['iterations']})
path=ROOT/'gate_checks_v1.json'
with path.open('x',encoding='utf-8') as f:json.dump({'status':'PASS_ANALYTIC_GRADIENT_MASK_ABLATION_CONVEXITY_LEARNING_SERIALIZATION',
  'gradient_max_abs_error':float(np.max(np.abs(grad-numerical))),'known_convex_weights_recovered':global_exact['weights'],
  'synthetic_regime_results':reports,'project_gate_fits':0,'project_outer_labels_read':False},f,indent=2)
print('PASS_GATE_CHECKS',reports,flush=True)
