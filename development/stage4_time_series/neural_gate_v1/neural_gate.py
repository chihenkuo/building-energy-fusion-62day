"""Nonlinear gating controls on identical pre-origin expert forecasts.

Inspired by published neural expert routing; not a faithful AMMoE reproduction.
No data loader, outer-label access, expert selection or hyperparameter search.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ARMS=['mlp_generic3_mse','mlp_conditional3_mse','mlp_generic3_ce','mlp_conditional4_mse']
SPEC={'hidden':[256,128,64],'dropout':.3,'batch_norm':True,'epochs':80,'batch_size':4096,'learning_rate':.001,'weight_decay':.0001,'gradient_clip':10.,'seed':20261010,'threads':2,'device':'cpu','standardized_clip':8.}
EXCLUDE={'coverage','phase_coverage','phase_noise','week_drift','zero_fraction'}
def need(x,m):
    if not x:raise ValueError(m)
class Gate(nn.Module):
    def __init__(self,dimension,experts,hidden,dropout):
        super().__init__();layers=[];previous=dimension
        for i,width in enumerate(hidden):
            layers += [nn.Linear(previous,width),nn.BatchNorm1d(width),nn.ELU()]
            if i<len(hidden)-1:layers += [nn.Dropout(dropout)]
            previous=width
        self.body=nn.Sequential(*layers);self.output=nn.Linear(previous,experts-1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,x,prior):
        z=self.output(self.body(x));return torch.cat([z,torch.zeros((len(z),1),device=z.device,dtype=z.dtype)],dim=1)+prior.log()[None,:]
def indices(names,arm):
    need(arm in ARMS,'Unknown arm');return [i for i,n in enumerate(names) if 'generic' not in arm or n not in EXCLUDE]
def transform(raw,meta,names):
    need(names==meta['names'],'Changed feature names');raw=np.asarray(raw,dtype='float64')
    need(raw.ndim==2 and raw.shape[1]==len(names) and np.isfinite(raw).all(),'Invalid gate features')
    return np.clip((raw[:,meta['indices']]-np.asarray(meta['mean']))/np.asarray(meta['std']),-meta['spec']['standardized_clip'],meta['spec']['standardized_clip']).astype('float32')
def weights(model,meta,raw,names):
    x=transform(raw,meta,names);prior=torch.tensor(meta['prior'],dtype=torch.float32);parts=[];model.eval()
    with torch.no_grad():
        for start in range(0,len(x),65536):parts.append(torch.softmax(model(torch.from_numpy(x[start:start+65536]),prior),dim=1).numpy().astype('float64'))
    need(parts,'Empty prediction input');w=np.concatenate(parts);w/=w.sum(axis=1,keepdims=True)
    need(np.isfinite(w).all() and (w>=0).all(),'Invalid weights');return w
def predict(model,meta,p,raw,names):
    p=np.asarray(p,dtype='float64');need(p.ndim==2 and p.shape[1]==meta['experts'] and np.isfinite(p).all() and (p>=0).all(),'Invalid experts')
    w=weights(model,meta,raw,names);need(w.shape==p.shape,'Expert/feature rows differ');q=np.sum(w*p,axis=1)
    need((q>=p.min(1)-1e-10).all() and (q<=p.max(1)+1e-10).all(),'Nonconvex forecast');return q,w
def batches(n,size,rng):
    need(n>=2 and size>=2,'BatchNorm requires at least two rows');order=rng.permutation(n);parts=[order[i:i+size] for i in range(0,n,size)]
    if len(parts[-1])==1:
        last=parts.pop();parts[-1]=np.concatenate([parts[-1],last])
    return parts
def fit(p,y,w,raw,names,arm,global_prior,out,*,spec=None):
    spec=dict(SPEC if spec is None else spec);torch.set_num_threads(spec['threads']);torch.use_deterministic_algorithms(True);torch.manual_seed(spec['seed']);rng=np.random.default_rng(spec['seed'])
    p=np.asarray(p,dtype='float64');y=np.asarray(y,dtype='float64');w=np.asarray(w,dtype='float64');raw=np.asarray(raw,dtype='float64')
    need(p.ndim==2 and y.shape==(len(p),) and w.shape==y.shape and len(raw)==len(y),'Invalid fit shapes')
    need(len(y)>=2 and all(np.isfinite(a).all() for a in [p,y,w,raw]) and (p>=0).all() and (y>=0).all() and (w>0).all(),'Invalid fit values')
    k=4 if '4_' in arm else 3;need(p.shape[1]==k and raw.shape[1]==len(names),'Wrong expert roster');w=w/w.sum();ix=indices(names,arm)
    selected=raw[:,ix];mean=np.sum(w[:,None]*selected,axis=0);std=np.maximum(np.sqrt(np.sum(w[:,None]*(selected-mean)**2,axis=0)),1e-5)
    prior=np.maximum(np.asarray(global_prior,dtype='float64'),.001);need(prior.shape==(k,),'Wrong prior');prior/=prior.sum()
    meta={'arm':arm,'experts':k,'names':names,'indices':ix,'mean':mean.tolist(),'std':std.tolist(),'prior':prior.tolist(),'spec':spec,'loss':'weighted_best_expert_cross_entropy' if arm.endswith('_ce') else 'weighted_mixture_squared_log_error','target_variance':max(float(np.sum(w*(y-np.sum(w*y))**2)),1e-6),'samples':len(y),'outer_targets_read':False}
    x=transform(raw,meta,names);model=Gate(x.shape[1],k,spec['hidden'],spec['dropout']);pt=torch.from_numpy(p.astype('float32'));yt=torch.from_numpy(y.astype('float32'));wt=torch.from_numpy(w.astype('float32'));xt=torch.from_numpy(x);prior_t=torch.tensor(prior,dtype=torch.float32)
    labels=torch.from_numpy(np.argmin((p-y[:,None])**2,axis=1).astype('int64'))
    optimizer=torch.optim.Adam(model.parameters(),lr=spec['learning_rate'],weight_decay=spec['weight_decay']);curve=[];started=time.perf_counter()
    for epoch in range(spec['epochs']):
        model.train();total=0.
        for take in batches(len(y),spec['batch_size'],rng):
            optimizer.zero_grad(set_to_none=True);logits=model(xt[take],prior_t)
            loss=(F.cross_entropy(logits,labels[take],reduction='none') if arm.endswith('_ce') else (torch.sum(torch.softmax(logits,dim=1)*pt[take],dim=1)-yt[take])**2/meta['target_variance'])
            objective=len(y)*torch.mean(wt[take]*loss);need(torch.isfinite(objective).item(),'Nonfinite training loss');objective.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),spec['gradient_clip']);need(torch.isfinite(norm).item(),'Nonfinite gradient');optimizer.step();total+=float(torch.sum(wt[take]*loss).detach())
        curve.append({'epoch':epoch+1,'stochastic_training_loss':total})
        if (epoch+1)%10==0:print('GATE_EPOCH',arm,epoch+1,total,flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=False);meta['fit_seconds']=time.perf_counter()-started;meta['parameters']=sum(v.numel() for v in model.parameters());meta['epochs_completed']=spec['epochs'];meta['early_stopping']=False
    meta['input_digests']={name:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for name,v in [('experts',p),('targets',y),('weights',w),('raw_features',raw)]}
    with (out/'model.json').open('x',encoding='utf8') as f:json.dump(meta,f,indent=2,allow_nan=False)
    torch.save(model.state_dict(),out/'model.pt')
    with (out/'curve.json').open('x',encoding='utf8') as f:json.dump(curve,f,indent=2,allow_nan=False)
    restored,loaded=load(out);n=min(1024,len(y));q,a=predict(model,meta,p[:n],raw[:n],names);r,b=predict(restored,loaded,p[:n],raw[:n],names);np.testing.assert_array_equal(q,r);np.testing.assert_array_equal(a,b)
    with (out/'reload_check.json').open('x',encoding='utf8') as f:json.dump({'status':'PASS_EXACT_CPU_RELOAD_PREDICTION_AND_WEIGHTS','rows':n,'outer_targets_read':False},f)
    return restored,loaded
def load(out):
    out=Path(out);meta=json.loads((out/'model.json').read_text(encoding='utf8'));s=meta['spec'];model=Gate(len(meta['indices']),meta['experts'],s['hidden'],s['dropout']);model.load_state_dict(torch.load(out/'model.pt',map_location='cpu',weights_only=True));model.eval();return model,meta
