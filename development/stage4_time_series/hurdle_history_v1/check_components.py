import numpy as np
from components import *


def main():
    y=np.tile(np.arange(168,dtype=float),(3,4));mask=np.ones_like(y,dtype=bool)
    # Missingness is not an observed zero; all-zero phases have undefined mu.
    y[0,3::168]=[0,2,4,6];y[1,3::168]=0;mask[2,3::168]=False;y[2,3::168]=99999
    l=local_components(y,mask)
    np.testing.assert_allclose(l['probability'][:2,3],[.75,0])
    np.testing.assert_allclose(l['positive_log'][0,3],4)
    assert np.isnan(l['positive_log'][1,3])
    np.testing.assert_allclose(l['mean_log'][2,3],y[2,mask[2]].mean())
    gp=np.array([.8,.6,.4]);gm=np.array([5.,6.,7.]);h=np.array([0.,168.,672.])
    args=[gp,gm,l['probability'][:,3],l['positive_log'][:,3],l['observed_count'][:,3],l['positive_count'][:,3],h]
    results={arm:combine(*args,arm) for arm in ARMS}
    np.testing.assert_allclose(results['point_half']['prediction_log'],(gp*gm+l['mean_log'][:,3])/2)
    np.testing.assert_allclose(results['both_support']['prediction_log'][2],gp[2]*gm[2])
    assert results['both_support']['positive_local_weight'][1]==0
    # Product-of-mixed-heads differs from mixture of complete forecasts by a
    # precise cross term; this is an ablation, not interchangeable arithmetic.
    lm=np.where(np.isfinite(args[3]),args[3],gm);lp=args[2]
    np.testing.assert_allclose(results['both_half']['prediction_log']-results['point_half']['prediction_log'],
                               -.25*(gp-lp)*(gm-lm))
    for arm,r in results.items():
        assert np.all((r['probability_positive']>=0)&(r['probability_positive']<=1))
        np.testing.assert_allclose(r['prediction_log'],r['probability_positive']*r['conditional_positive_log'])
    np.testing.assert_allclose(results['both_support_horizon']['occurrence_local_weight'],
        results['both_support']['occurrence_local_weight']*np.exp2(-h/672))
    # Replacing masked placeholders cannot alter any local statistic.
    changed=y.copy();changed[~mask]=-1e9
    again=local_components(changed,mask)
    for key in l:np.testing.assert_allclose(l[key],again[key],equal_nan=True)
    print('PASS_LOCAL_HURDLE_IDENTITIES_MISSING_ZERO_SUPPORT_AND_CROSS_TERM',flush=True)


if __name__=='__main__':main()
