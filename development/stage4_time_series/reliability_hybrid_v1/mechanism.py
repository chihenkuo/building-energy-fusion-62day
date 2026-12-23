"""Causal, unfitted reliability shrinkage prototype. No novelty assertion."""
import numpy as np

ARMS = ['half_control', 'equal3_timesfm', 'equal3_chronos', 'equal4',
        'reliability2', 'reliability3_timesfm', 'reliability3_chronos',
        'reliability4', 'no_support', 'no_stability', 'no_horizon']

def reliability(y, mask, horizon=1488, *, support=True, stability=True, distance=True):
    y=np.asarray(y,dtype='float64'); mask=np.asarray(mask)
    assert y.ndim==2 and y.shape==mask.shape and y.shape[1]==672 and mask.dtype==bool
    assert np.isfinite(y[mask]).all() and (y[mask]>=0).all() and (mask.sum(1)>=168).all()
    values=np.where(mask,y,0); count=mask.sum(1)
    mean=values.sum(1)/count
    scale=np.maximum((np.where(mask,(y-mean[:,None])**2,0).sum(1)/count),1e-4)
    weeks=values.reshape(-1,4,168); wm=mask.reshape(-1,4,168); n=wm.sum(1)
    phase_mean=np.divide(weeks.sum(1),n,out=np.repeat(mean[:,None],168,axis=1),where=n>0)
    phase_var=np.divide(np.where(wm,(weeks-phase_mean[:,None,:])**2,0).sum(1),n,
                        out=np.repeat(scale[:,None],168,axis=1),where=n>0)
    # Adjacent-week differences only use jointly observed weekday-hours.
    both=wm[:,1:] & wm[:,:-1]; pairs=both.sum((1,2))
    drift=np.divide(np.where(both,(weeks[:,1:]-weeks[:,:-1])**2,0).sum((1,2)),pairs,
                    out=scale.copy(),where=pairs>0)
    phase=np.arange(horizon)%168
    coverage=(n[:,phase]/4)*(count[:,None]/672) if support else np.ones((len(y),horizon))
    h=np.arange(horizon)/672 if distance else np.zeros(horizon)
    risk=(phase_var[:,phase]+drift[:,None]*(1+h[None,:])**2)/scale[:,None] if stability else 0
    r=coverage/(1+risk)
    # Bounded shrinkage keeps both the historical and nonhistorical experts active.
    weight=.25+.5*r
    assert np.isfinite(weight).all() and (weight>=.25).all() and (weight<=.75).all()
    return weight

def combine(lgb, history, timesfm, chronos, weight, no_support, no_stability, no_horizon):
    other=(lgb+timesfm+chronos)/3
    mix=lambda w,p:w*history+(1-w)*p
    out={'half_control':(lgb+history)/2,'equal3_timesfm':(lgb+history+timesfm)/3,
         'equal3_chronos':(lgb+history+chronos)/3,'equal4':(lgb+history+timesfm+chronos)/4,
         'reliability2':mix(weight,lgb),'reliability3_timesfm':mix(weight,(lgb+timesfm)/2),
         'reliability3_chronos':mix(weight,(lgb+chronos)/2),'reliability4':mix(weight,other),
         'no_support':mix(no_support,other),'no_stability':mix(no_stability,other),
         'no_horizon':mix(no_horizon,other)}
    assert list(out)==ARMS
    assert all(np.isfinite(p).all() and (p>=0).all() for p in out.values())
    return out

def checks():
    stable=np.tile(np.arange(168)/168,(2,4)); m=np.ones_like(stable,dtype=bool)
    w=reliability(stable,m); np.testing.assert_allclose(w,.75)
    noisy=stable.copy(); noisy[:,168:336]+=2; noisy[:,504:]+=4
    wn=reliability(noisy,m); assert (wn<w).all() and (wn[:,1344]<=wn[:,0]).all()
    m[0,::4]=False; changed=noisy.copy(); changed[~m]=np.nan
    np.testing.assert_array_equal(reliability(noisy,m),reliability(changed,m))
    zeros=np.zeros((1,672)); assert np.isfinite(reliability(zeros,np.ones_like(zeros,dtype=bool))).all()
    q=reliability(noisy,m,distance=False); np.testing.assert_array_equal(q[:,:168],q[:,168:336])
    a=np.array([1.,2.]); outputs=combine(a,a,a,a,*[np.array([.25,.75])]*4)
    for p in outputs.values():np.testing.assert_allclose(p,a)
    return {'status':'PASS_CAUSAL_INPUT_MASK_ZERO_CONVEXITY_AND_HORIZON_CHECKS','project_scores':False}
