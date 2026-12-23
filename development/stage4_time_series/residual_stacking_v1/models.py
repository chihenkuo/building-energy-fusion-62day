"""Conventional nonconvex stacking controls; no novelty claim."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import numpy as np
import lightgbm as lgb

ARMS=['ridge_residual4','gbdt_direct4','gbdt_residual4']


def fit(p,y,w,x,names,arm):
    p=np.asarray(p,dtype='float64');y=np.asarray(y,dtype='float64');w=np.asarray(w,dtype='float64');x=np.asarray(x,dtype='float64')
    if p.shape!=(len(y),4) or x.shape!=(len(y),len(names)) or w.shape!=y.shape:raise ValueError('Bad calibration dimensions')
    if not all(np.isfinite(z).all() for z in [p,y,w,x]) or (p<0).any() or (y<0).any() or (w<=0).any():raise ValueError('Invalid calibration values')
    if arm not in ARMS:raise ValueError('Unknown stacker')
    w=w/w.sum();mean=w@x;std=np.maximum(np.sqrt(w@((x-mean)**2)),1e-5);z=np.clip((x-mean)/std,-8,8)
    target_mean=float(w@y);scale=max(float(np.sqrt(w@((y-target_mean)**2))),1e-3)
    residual=arm!='gbdt_direct4';offset=p.mean(1) if residual else np.full(len(y),target_mean)
    target=(y-offset)/scale
    model=dict(arm=arm,names=names,feature_mean=mean.tolist(),feature_std=std.tolist(),clip=8,target_mean=target_mean,target_scale=scale,
               offset='equal4' if residual else 'training_target_mean',samples=len(y),weight_normalization='Case-balanced weights sum1 for ridge; multiply by row count for LightGBM.')
    if arm=='ridge_residual4':
        design=np.column_stack([np.ones(len(z)),z]);penalty=np.eye(design.shape[1])*.01;penalty[0,0]=0
        beta=np.linalg.solve(design.T@(w[:,None]*design)+penalty,design.T@(w*target))
        model.update(beta=beta.tolist(),ridge=.01,intercept_penalized=False)
    else:
        params=dict(objective='regression',n_estimators=300,learning_rate=.03,num_leaves=15,max_depth=-1,min_child_samples=128,
                    min_child_weight=.001,reg_lambda=10.,reg_alpha=0.,subsample=1.,colsample_bytree=1.,n_jobs=2,
                    random_state=20261010,deterministic=True,force_col_wise=True,verbosity=-1)
        booster=lgb.LGBMRegressor(**params);booster.fit(z,target,sample_weight=w*len(w))
        model.update(parameters=params,booster_text=booster.booster_.model_to_string(),fitted_trees=booster.booster_.num_trees())
    q=predict(model,p,x,names);model['training_weighted_mse']=float(w@((q-y)**2))
    return model


def predict(model,p,x,names):
    if names!=model['names']:raise ValueError('Changed features')
    p=np.asarray(p,dtype='float64');x=np.asarray(x,dtype='float64')
    if p.ndim!=2 or p.shape[1]!=4 or x.shape!=(len(p),len(names)) or not np.isfinite(p).all() or not np.isfinite(x).all():raise ValueError('Bad forecast features')
    z=np.clip((x-np.asarray(model['feature_mean']))/np.asarray(model['feature_std']),-model['clip'],model['clip'])
    if 'beta' in model:correction=np.column_stack([np.ones(len(z)),z])@np.asarray(model['beta'])
    else:correction=lgb.Booster(model_str=model['booster_text']).predict(z,num_threads=2)
    offset=p.mean(1) if model['offset']=='equal4' else model['target_mean']
    q=np.maximum(offset+model['target_scale']*correction,0)
    if not np.isfinite(q).all():raise ValueError('Nonfinite stacker prediction')
    return q
