"""Transparent convex mixtures and regularized conditional softmax gates.

No claimed algorithmic novelty; these are controls and mechanism candidates.
Feature extraction accepts only history, horizon and expert predictions.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

ARMS=['half_control','equal3_chronos','equal4','global3','generic3','conditional3',
      'no_support3','no_stability3','no_horizon3','no_zero3','global4','conditional4']
GROUPS={'support':['coverage','phase_coverage'],
        'stability':['phase_noise','week_drift'],
        'horizon':['horizon'],'zero':['zero_fraction']}

def history_state(y,mask):
    y=np.asarray(y,dtype='float64');mask=np.asarray(mask)
    if y.ndim!=2 or y.shape!=mask.shape or y.shape[1]!=672 or mask.dtype!=bool:raise ValueError('Bad context')
    count=mask.sum(1)
    if (count<168).any() or not np.isfinite(y[mask]).all() or (y[mask]<0).any():raise ValueError('Ineligible context')
    z=np.where(mask,y,0);mean=z.sum(1)/count
    var=np.where(mask,(y-mean[:,None])**2,0).sum(1)/count;scale=np.maximum(var,1e-4)
    weeks=z.reshape(-1,4,168);wm=mask.reshape(-1,4,168);n=wm.sum(1)
    pm=np.divide(weeks.sum(1),n,out=np.repeat(mean[:,None],168,axis=1),where=n>0)
    pv=np.divide(np.where(wm,(weeks-pm[:,None])**2,0).sum(1),n,out=np.repeat(scale[:,None],168,axis=1),where=n>0)
    both=wm[:,1:]&wm[:,:-1];pairs=both.sum((1,2))
    drift=np.divide(np.where(both,(weeks[:,1:]-weeks[:,:-1])**2,0).sum((1,2)),pairs,out=scale.copy(),where=pairs>0)
    return {'mean':mean,'std':np.sqrt(var),'coverage':count/672,
      'phase_coverage':n/4,'phase_noise':np.log1p(pv/scale[:,None]),
      'week_drift':np.log1p(drift/scale),'zero_fraction':((y==0)&mask).sum(1)/count}

def features(state,stream,horizon,predictions):
    stream=np.asarray(stream,dtype=int);horizon=np.asarray(horizon,dtype=int);p=np.asarray(predictions,dtype='float64')
    if p.ndim!=2 or len(p)!=len(stream) or len(p)!=len(horizon) or not np.isfinite(p).all() or (p<0).any():raise ValueError('Bad expert forecasts')
    if (horizon<0).any() or (horizon>=1488).any():raise ValueError('Bad horizon')
    names=['mean','std','horizon']+[f'expert{j}' for j in range(p.shape[1])]+['coverage','phase_coverage','phase_noise','week_drift','zero_fraction']
    columns=[state['mean'][stream],np.log1p(state['std'][stream]),np.log1p(horizon/24)]
    columns +=[p[:,j] for j in range(p.shape[1])]
    columns +=[state['coverage'][stream],state['phase_coverage'][stream,horizon%168],state['phase_noise'][stream,horizon%168],state['week_drift'][stream],state['zero_fraction'][stream]]
    x=np.column_stack(columns)
    if not np.isfinite(x).all():raise ValueError('Nonfinite gate inputs')
    return x,names

def selected_features(names,arm):
    exclude=[]
    if arm=='generic3':exclude=GROUPS['support']+GROUPS['stability']+GROUPS['zero']
    elif arm.startswith('no_'):
        group=arm[3:-1];exclude=GROUPS[group]
    elif arm not in ['conditional3','conditional4']:raise ValueError('Unknown conditional arm')
    return [i for i,n in enumerate(names) if n not in exclude]

def validate_fit(p,y,w):
    p=np.asarray(p,dtype='float64');y=np.asarray(y,dtype='float64');w=np.asarray(w,dtype='float64')
    if p.ndim!=2 or y.shape!=(len(p),) or w.shape!=y.shape or len(p)==0:raise ValueError('Bad fit shape')
    if not all(np.isfinite(a).all() for a in [p,y,w]) or (p<0).any() or (y<0).any() or (w<=0).any():raise ValueError('Bad fit values')
    w=w/w.sum();return p,y,w

def fit_global(p,y,w):
    p,y,w=validate_fit(p,y,w);k=p.shape[1]
    gram=p.T@(w[:,None]*p);rhs=p.T@(w*y)
    fn=lambda a:float(a@gram@a-2*a@rhs)
    grad=lambda a:2*(gram@a-rhs)
    res=minimize(fn,np.full(k,1/k),jac=grad,method='SLSQP',bounds=[(0,1)]*k,
      constraints={'type':'eq','fun':lambda a:a.sum()-1,'jac':lambda a:np.ones(k)},options={'maxiter':500,'ftol':1e-12})
    if not res.success:raise RuntimeError('Global convex optimization failed: '+str(res.message))
    weights=np.maximum(res.x,0);weights/=weights.sum()
    return {'type':'global','weights':weights.tolist(),'train_mse':float(np.sum(w*(p@weights-y)**2)),
      'optimizer_success':bool(res.success),'iterations':int(res.nit),'samples':len(y)}

def loss_gradient(theta,x,p,y,w,prior,scale,regularization):
    k=p.shape[1];beta=theta.reshape(x.shape[1],k-1)
    logits=np.column_stack([x@beta,np.zeros(len(x))])+np.log(prior)[None,:]
    weights=softmax(logits,axis=1);pred=np.sum(weights*p,axis=1);err=pred-y
    loss=np.sum(w*err**2)/scale+regularization*np.sum(beta**2)
    delta=(2*w*err/scale)[:,None]*weights*(p-pred[:,None])
    gradient=x.T@delta[:,:k-1]+2*regularization*beta
    return float(loss),gradient.ravel()

def fit_conditional(p,y,w,raw_x,names,arm,global_model,*,regularization=.001,maxiter=250):
    p,y,w=validate_fit(p,y,w);indices=selected_features(names,arm);raw=np.asarray(raw_x,dtype='float64')[:,indices]
    if len(raw)!=len(y) or not np.isfinite(raw).all():raise ValueError('Bad gate training inputs')
    mean=np.sum(w[:,None]*raw,axis=0);std=np.sqrt(np.sum(w[:,None]*(raw-mean)**2,axis=0));std=np.maximum(std,1e-5)
    x=np.column_stack([np.ones(len(raw)),np.clip((raw-mean)/std,-8,8)])
    prior=np.maximum(np.asarray(global_model['weights']),.001);prior/=prior.sum()
    variance=max(float(np.sum(w*(y-np.sum(w*y))**2)),1e-6)
    init=np.zeros(x.shape[1]*(p.shape[1]-1));args=(x,p,y,w,prior,variance,regularization)
    initial=loss_gradient(init,*args)[0]
    res=minimize(loss_gradient,init,args=args,jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-6,'maxls':40})
    if not np.isfinite(res.fun) or not np.isfinite(res.x).all():raise RuntimeError('Nonfinite gate optimization')
    # Never silently turn a numerical failure into a claimed trained gate.
    if not res.success:raise RuntimeError('Conditional optimization did not converge: '+str(res.message))
    if res.fun>initial+1e-8:raise RuntimeError('Gate optimization increased its objective')
    return {'type':'conditional','arm':arm,'names':names,'selected_indices':indices,'mean':mean.tolist(),'std':std.tolist(),
      'beta':res.x.reshape(x.shape[1],p.shape[1]-1).tolist(),'prior':prior.tolist(),'regularization':regularization,
      'loss_scale':variance,'training_objective':float(res.fun),'initial_objective':initial,'iterations':int(res.nit),
      'optimizer_success':True,'samples':len(y),'standardized_clip':8}

def predict(model,p,raw_x=None,names=None):
    p=np.asarray(p,dtype='float64')
    if p.ndim!=2 or not np.isfinite(p).all() or (p<0).any():raise ValueError('Bad prediction experts')
    if model['type']=='global':weights=np.broadcast_to(np.asarray(model['weights']),(len(p),p.shape[1]))
    else:
        if names!=model['names']:raise ValueError('Changed gate feature names')
        raw=np.asarray(raw_x)[:,model['selected_indices']]
        x=np.column_stack([np.ones(len(raw)),np.clip((raw-np.asarray(model['mean']))/np.asarray(model['std']),-8,8)])
        logits=np.column_stack([x@np.asarray(model['beta']),np.zeros(len(x))])+np.log(model['prior'])[None,:]
        weights=softmax(logits,axis=1)
    result=np.sum(weights*p,axis=1)
    if not np.isfinite(result).all() or (result<p.min(1)-1e-10).any() or (result>p.max(1)+1e-10).any():raise ValueError('Nonconvex result')
    return result,weights
