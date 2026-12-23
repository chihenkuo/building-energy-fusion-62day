from experiment import *

def main():
    rng=np.random.default_rng(436);p=rng.uniform(.1,5,(512,2));state=gate.history_state(rng.uniform(0,5,(8,672)),np.ones((8,672),dtype=bool))
    x,names=gate.features(state,np.arange(512)%8,np.arange(512)%1488,p);w=np.full(512,1/512)
    a=1/(1+np.exp(-(p[:,0]-p[:,1])));y=a*p[:,0]+(1-a)*p[:,1];records=[]
    for selector in ['generic3','conditional3']:
        m=gate.fit_conditional(p,y,w,x,names,selector,{'weights':[.987,.013]})
        q,ww=gate.predict(m,p,x,names)
        equivalent=json.loads(json.dumps(m));equivalent['prior']=[.5,.5]
        equivalent['beta'][0][0]+=float(np.log(m['prior'][0]/m['prior'][1]))
        q2,ww2=gate.predict(equivalent,p,x,names)
        np.testing.assert_allclose(q,q2,rtol=1e-12,atol=1e-12);np.testing.assert_allclose(ww,ww2,rtol=1e-12,atol=1e-12)
        old_penalty=float(np.sum(np.array(m['beta'])**2));new_penalty=float(np.sum(np.array(equivalent['beta'])**2))
        need(not np.isclose(old_penalty,new_penalty),'Penalty reference did not change')
        fitted=gate.fit_conditional(p,y,w,x,names,selector,{'weights':[.5,.5]});pred,weights=gate.predict(fitted,p,x,names)
        np.testing.assert_allclose(weights.sum(1),1,rtol=1e-12);need(np.isfinite(pred).all(),'Invalid fit')
        records.append(dict(selector=selector,iterations=fitted['iterations'],mse=float(np.mean((pred-y)**2)),reparameterized_prediction_max_abs=float(np.max(np.abs(q-q2))),old_squared_beta=old_penalty,equivalent_squared_beta=new_penalty))
    write(ROOT/'checks.json',dict(status='PASS_IDENTICAL_FUNCTION_CLASS_DIFFERENT_RIDGE_REFERENCE_AND_UNIFORM_FITS',records=records,
        source_pins={str(p):sha(p) for p in [Path(__file__),ROOT/'experiment.py',ROOT/'score.py',parent.PARENT/'gate.py']},real_target_reads=False))
    print('PASS_IDENTICAL_FUNCTION_CLASS_DIFFERENT_RIDGE_REFERENCE_AND_UNIFORM_FITS')

if __name__=='__main__':main()
