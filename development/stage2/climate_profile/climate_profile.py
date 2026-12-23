"""Hierarchical ridge profiles. No target access outside explicit fit(y)."""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '2'
import pickle
import numpy as np
import pandas as pd

TIME_NAMES = ['intercept'] + [f'hour_{fn}{k}' for k in range(1,4) for fn in ('sin','cos')] + ['dow_sin','dow_cos','weekend','daytime']
CLIMATE_NAMES = ['temperature_missing','heating18','cooling18','heating5','cooling25','heating_day','cooling_day','heating_weekend','cooling_weekend']
RIDGES = {'meter':1., 'use':200., 'site':100., 'building':50.}

def input_keys(df, uses):
    m = df.meter.to_numpy(dtype='int64')
    use = pd.Categorical(df.primary_use, categories=uses).codes.astype('int64')
    # Unknown use gets code 31, reserved and absent from fit.
    use = np.where(use < 0, 31, use)
    s = df.site_id.to_numpy(dtype='int64')
    return {'meter':m, 'use':m*32+use, 'site':(m*32+use)*32+s,
            'building':df.building_id.to_numpy(dtype='int64')*4+m}

def fit_imputation(df):
    t = df.air_temperature.astype('float64').replace([np.inf,-np.inf],np.nan)
    overall = float(t.mean())
    if not np.isfinite(overall): overall = 18.
    frame = pd.DataFrame({'site':df.site_id.to_numpy(), 'temperature':t.to_numpy()})
    return {'global':overall, 'site':{int(k):float(v) for k,v in frame.groupby('site').temperature.mean().items() if np.isfinite(v)}}

def basis(df, impute):
    hour = df.timestamp.dt.hour.to_numpy(dtype='float64')
    dow = df.timestamp.dt.dayofweek.to_numpy(dtype='float64')
    weekend = (dow >= 5).astype('float64')
    day = ((hour >= 8) & (hour < 18)).astype('float64')
    time = [np.ones(len(df))]
    for k in range(1,4):
        time.extend([np.sin(2*np.pi*k*hour/24), np.cos(2*np.pi*k*hour/24)])
    time.extend([np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),weekend,day])
    t = df.air_temperature.to_numpy(dtype='float64', copy=True)
    missing = ~np.isfinite(t)
    replacement = df.site_id.map(impute['site']).fillna(impute['global']).to_numpy(dtype='float64')
    t[missing] = replacement[missing]
    heat, cool = np.maximum(18-t,0)/10, np.maximum(t-18,0)/10
    climate = [missing.astype('float64'),heat,cool,np.maximum(5-t,0)/10,np.maximum(t-25,0)/10,heat*day,cool*day,heat*weekend,cool*weekend]
    x = np.column_stack(time+climate)
    assert np.isfinite(x).all()
    return x

def group_stats(x,y,keys):
    unique, inverse = np.unique(keys['building'], return_inverse=True)
    order = np.argsort(inverse, kind='stable')
    count = np.bincount(inverse)
    bounds = np.r_[0,np.cumsum(count)]
    p = x.shape[1]
    xx = np.empty((len(unique),p,p)); xy = np.empty((len(unique),p))
    representative = order[bounds[:-1]]
    # A building/meter must have one metadata pool identity.
    for name in ('meter','use','site'):
        assert np.array_equal(keys[name],keys[name][representative][inverse])
    for i in range(len(unique)):
        rows = order[bounds[i]:bounds[i+1]]
        xx[i] = x[rows].T @ x[rows]
        xy[i] = x[rows].T @ y[rows]
    stats = {'building':{'keys':unique,'xx':xx,'xy':xy,'count':count}}
    for name in ('meter','use','site'):
        group, codes = np.unique(keys[name][representative], return_inverse=True)
        gxx = np.zeros((len(group),p,p)); gxy=np.zeros((len(group),p)); gn=np.zeros(len(group),dtype='int64')
        np.add.at(gxx,codes,xx); np.add.at(gxy,codes,xy); np.add.at(gn,codes,count)
        stats[name]={'keys':group,'xx':gxx,'xy':gxy,'count':gn}
    parents = {'use':stats['use']['keys']//32, 'site':stats['site']['keys']//32,
               'building':keys['site'][representative]}
    return stats, parents

def solve_profiles(stats,parents,impute,uses,climate):
    p = len(TIME_NAMES) + (len(CLIMATE_NAMES) if climate else 0)
    levels = {}
    prior_level={'use':'meter','site':'use','building':'site'}
    for name in ('meter','use','site','building'):
        s = stats[name]; n = len(s['keys'])
        if name == 'meter':
            prior = np.zeros((n,p))
        else:
            parent = levels[prior_level[name]]
            ix = np.searchsorted(parent['keys'],parents[name])
            assert np.array_equal(parent['keys'][ix],parents[name])
            prior = parent['coef'][ix]
        penalty = np.full(p,RIDGES[name]);
        if name == 'meter': penalty[0]=1e-6
        a=s['xx'][:,:p,:p].copy(); a[:,np.arange(p),np.arange(p)]+=penalty
        b=s['xy'][:,:p]+penalty*prior
        # Explicit final singleton dimension is compatible with NumPy 1/2.
        coef=np.linalg.solve(a,b[:,:,None])[:,:,0]
        assert np.isfinite(coef).all()
        levels[name]={'keys':s['keys'].copy(),'coef':coef,'count':s['count'].copy()}
    return {'climate':climate,'uses':list(uses),'impute':impute,'levels':levels,'basis_names':TIME_NAMES+(CLIMATE_NAMES if climate else [])}

def fit_pair(df,y,uses):
    assert len(df)==len(y) and np.isfinite(y).all()
    impute=fit_imputation(df)
    stats,parents=group_stats(basis(df,impute),np.asarray(y,dtype='float64'),input_keys(df,uses))
    return tuple(solve_profiles(stats,parents,impute,uses,climate) for climate in (False,True))

def fit_excluding_month(df,y,uses,month):
    keep=df.timestamp.dt.month.to_numpy()!=month
    return fit_pair(df.loc[keep],y[keep],uses)

def lookup(level,keys):
    ix=np.searchsorted(level['keys'],keys)
    safe=np.minimum(ix,len(level['keys'])-1)
    good=(ix < len(level['keys'])) & (level['keys'][safe]==keys)
    return safe,good

def predict(model,df,chunk=200000):
    # This function never looks at meter_reading, even when present.
    out=np.empty((len(df),3),dtype='float32'); p=len(model['basis_names'])
    levels=model['levels']
    for start in range(0,len(df),chunk):
        piece=df.iloc[start:start+chunk]
        x=basis(piece,model['impute'])[:,:p]; keys=input_keys(piece,model['uses'])
        idx,good=lookup(levels['meter'],keys['meter'])
        if not good.all(): raise ValueError('Entirely unseen meter has no fitted prior')
        coef=levels['meter']['coef'][idx].copy()
        for name in ('use','site'):
            idx,good=lookup(levels[name],keys[name]); coef[good]=levels[name]['coef'][idx[good]]
        pool=np.einsum('ij,ij->i',x,coef)
        idx,good=lookup(levels['building'],keys['building'])
        coef[good]=levels['building']['coef'][idx[good]]
        pred=np.einsum('ij,ij->i',x,coef)
        count=np.zeros(len(piece));count[good]=levels['building']['count'][idx[good]]
        out[start:start+len(piece)]=np.column_stack([np.maximum(pred,0),np.maximum(pool,0),np.log1p(count)])
    assert np.isfinite(out).all()
    return out

def leave_month_out(df,y,uses,logger=None):
    months=df.timestamp.dt.month.to_numpy()
    outputs=[np.empty((len(df),3),dtype='float32') for _ in range(2)]
    for month in np.unique(months):
        excluded=months==month
        if logger: logger(f'profile fold exclude month={month}, fit={int((~excluded).sum()):,}')
        fitted=fit_excluding_month(df,y,uses,month)
        for out,model in zip(outputs,fitted): out[excluded]=predict(model,df.loc[excluded])
    return outputs

def invariant_tests(df,y,uses):
    # Real/synthetic caller supplies only authorized fit rows.
    month=2 if (df.timestamp.dt.month==2).any() else int(df.timestamp.dt.month.min())
    hold=df.timestamp.dt.month.to_numpy()==month
    assert hold.any() and (~hold).any()
    a=fit_excluding_month(df,y,uses,month)
    changed_y=np.asarray(y).copy();changed_y[hold]+=100
    changed=df.copy();changed.loc[hold,'air_temperature']=9999
    b=fit_excluding_month(changed,changed_y,uses,month)
    future=df.loc[hold].copy()
    checks={}
    for label,left,right in zip(('time','climate'),a,b):
        p1=predict(left,future);p2=predict(right,future)
        assert np.array_equal(p1,p2)
        future['meter_reading']=-987654.
        assert np.array_equal(p1,predict(left,future))
        assert np.array_equal(p1,predict(pickle.loads(pickle.dumps(left)),future))
        cold=future.copy();cold['building_id']=999999
        coldp=predict(left,cold)
        assert np.array_equal(coldp[:,0],coldp[:,1]) and (coldp[:,2]==0).all()
        checks[label]={'excluded_month_labels_and_weather_invariant':True,'future_labels_invariant':True,'profile_pickle_roundtrip_exact':True,'unseen_building_uses_pool':True}
    return {'month':month,'fit_rows':int((~hold).sum()),'heldout_rows':int(hold.sum()),'checks':checks}
