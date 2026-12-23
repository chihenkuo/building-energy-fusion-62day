"""Experimental decomposition of local/global log-target hurdle forecasts.

These are deterministic shrinkage rules, not calibrated Bayesian posteriors.
No target decoder, optimizer, model fitting, or outcome-dependent routing.
"""
import numpy as np

ARMS=('point_half','occurrence_half','positive_half','both_half','both_support','both_support_horizon')


def need(ok,message):
    if not ok:raise ValueError(message)


def local_components(history,observed):
    y=np.asarray(history,dtype='float64');mask=np.asarray(observed)
    need(y.ndim==2 and y.shape[1]==672 and mask.shape==y.shape and mask.dtype==np.bool_,'Bad672hourhistory')
    need(np.isfinite(y[mask]).all() and (y[mask]>=0).all(),'Invalidobservedlogtargets')
    need((mask.sum(1)>=168).all(),'Onlysequenceeligiblehistoryallowed')
    positive=mask&(y>0);clean=np.where(mask,y,0).reshape(-1,4,168)
    count=mask.reshape(-1,4,168).sum(1);poscount=positive.reshape(-1,4,168).sum(1)
    total=clean.sum(1);allcount=mask.sum(1);allpositive=positive.sum(1);allsum=clean.sum((1,2))
    p_all=allpositive/allcount
    mu_all=np.divide(allsum,allpositive,out=np.full(len(y),np.nan),where=allpositive>0)
    probability=np.divide(poscount,count,out=np.repeat(p_all[:,None],168,axis=1),where=count>0)
    mu=np.divide(total,poscount,out=np.full_like(total,np.nan),where=poscount>0)
    # Entirely missing weekday-hour borrows overall history for fixed controls;
    # support-weighted arms assign this phase zero local weight.
    mu=np.where(count==0,mu_all[:,None],mu)
    mean=np.divide(total,count,out=np.repeat((allsum/allcount)[:,None],168,axis=1),where=count>0)
    need(((probability>=0)&(probability<=1)).all(),'Invalidlocalprobability')
    need(np.allclose(np.where(probability==0,0,probability*mu),mean,rtol=1e-12,atol=1e-12),'Localhurdleidentityfailed')
    return dict(probability=probability,positive_log=mu,observed_count=count,positive_count=poscount,mean_log=mean)


def combine(global_probability,global_positive_log,local_probability,local_positive_log,
            observed_count,positive_count,horizon_hour,arm):
    need(arm in ARMS,'Unknownarm')
    gp,gm,lp,lm,n,k,h=[np.asarray(x,dtype='float64') for x in
        [global_probability,global_positive_log,local_probability,local_positive_log,observed_count,positive_count,horizon_hour]]
    need(gp.ndim==1 and all(x.shape==gp.shape for x in [gm,lp,lm,n,k,h]),'Unequalrowshapes')
    need(all(np.isfinite(x).all() for x in [gp,gm,lp,n,k,h]),'Nonfiniteinputs')
    need(((gp>=0)&(gp<=1)&(lp>=0)&(lp<=1)).all(),'Invalidprobabilities')
    need(((n>=0)&(n<=4)&(k>=0)&(k<=n)&(h>=0)&(h<1488)).all(),'Badsupportorhorizon')
    need((np.isfinite(lm)|(lp==0)).all(),'Missingpositivemeanwithpositiveprobability')
    gm=np.maximum(gm,0)
    # With no observed positives the conditional positive level is unidentified;
    # retain the global positive head rather than inventing a zero magnitude.
    lm=np.where(np.isfinite(lm),lm,gm);need((lm>=0).all(),'Negativelocalpositivemean')
    if arm=='point_half':
        pred=(gp*gm+lp*lm)/2
        # Probability of the proper mixture; positive conditional mean differs
        # from an unweighted mean of the two positive heads.
        probability=(gp+lp)/2
        mu=np.divide(pred,probability,out=gm.copy(),where=probability>0)
        return dict(prediction_log=pred,probability_positive=probability,conditional_positive_log=mu,
                    occurrence_local_weight=np.full_like(gp,.5),positive_local_weight=None)
    wp=np.full_like(gp,.5 if arm in ['occurrence_half','both_half'] else 0.)
    wm=np.full_like(gp,.5 if arm in ['positive_half','both_half'] else 0.)
    if arm in ['both_support','both_support_horizon']:
        wp=n/(n+4.);wm=k/(k+4.)
        if arm=='both_support_horizon':
            decay=np.exp2(-h/672.);wp*=decay;wm*=decay
    probability=(1-wp)*gp+wp*lp;mu=(1-wm)*gm+wm*lm;prediction=probability*mu
    need(np.isfinite(prediction).all() and (prediction>=0).all(),'Invalidoutput')
    return dict(prediction_log=prediction,probability_positive=probability,conditional_positive_log=mu,
                occurrence_local_weight=wp,positive_local_weight=wm)
