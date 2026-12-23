from experiment import *

def main():
    manifest=read(ROOT/'runtime_fixture.json');need(sha(ROOT/'runtime_fixture.npz')==manifest['fixture_sha256'],'Changed fixture');fixture=np.load(ROOT/'runtime_fixture.npz');parity=[]
    for case in manifest['cases']:
        ds,o=case['dataset'],case['origin'];base,key,meta,loc,eligible,p,state=parent.outer_inputs(ds,o)
        rows=np.random.default_rng(913).choice(np.flatnonzero(eligible),2048,replace=False);np.testing.assert_array_equal(rows,fixture[ds+'_rows'])
        x,names=parent.features(state,loc[rows],meta.horizon_hour.to_numpy()[rows],p[rows])
        np.testing.assert_array_equal(p[rows],fixture[ds+'_experts']);np.testing.assert_array_equal(names,fixture[ds+'_names']);np.testing.assert_allclose(x,fixture[ds+'_features'],rtol=1e-12,atol=1e-12)
        parity.append(dict(dataset=ds,origin=o,feature_max_abs=float(np.max(np.abs(x-fixture[ds+'_features'])))))
    rng=np.random.default_rng(20261009+90);np.testing.assert_array_equal(np.sort(rng.choice(np.arange(1488),64,replace=False)),fixture['rng1488']);np.testing.assert_array_equal(np.sort(rng.choice(np.arange(50),50,replace=False)),fixture['rng50'])
    rng=np.random.default_rng(392);p=rng.uniform(.1,.8,(1024,4));x=np.column_stack([p,rng.normal(size=(1024,8))]);names=[f'x{i}' for i in range(12)]
    y=p.mean(1)+1+.1*x[:,4];w=rng.uniform(.1,2,1024);records=[]
    for arm in models.ARMS:
        m=models.fit(p,y,w,x,names,arm);q=models.predict(m,p,x,names);restored=json.loads(json.dumps(m));np.testing.assert_array_equal(q,models.predict(restored,p,x,names))
        need(np.mean(q>p.max(1))>.5,'Model cannot correct common-direction bias')
        need(np.mean((q-y)**2)<np.mean((p.mean(1)-y)**2)*.1,'Correction failed on known synthetic residual')
        records.append(dict(arm=arm,mse=float(np.mean((q-y)**2)),outside_expert_fraction=float(np.mean(q>p.max(1)))))
    p=np.full((2,4),.2);x=np.zeros((2,12));m=models.fit(p,np.array([1.,3.]),np.array([.25,.75]),x,names,'ridge_residual4')
    np.testing.assert_allclose(models.predict(m,p,x,names),2.5,rtol=1e-12)
    m['beta'][0]=-100;np.testing.assert_array_equal(models.predict(m,p,x,names),0)
    files=[Path(__file__),ROOT/'models.py',ROOT/'experiment.py',ROOT/'score.py',ROOT/'make_runtime_fixture.py',PARENT/'run_gate.py',PARENT/'gate.py']
    write(ROOT/'checks.json',dict(status='PASS_NONCONVEX_CALIBRATION_SERIALIZATION_WEIGHTED_INTERCEPT_AND_RUNTIME_FEATURE_PARITY',synthetic_models=records,runtime_parity=parity,
        rng_parity=True,source_pins={str(p):sha(p) for p in files},synthetic_label_fits=True,forecast_period_target_values_read=False))
    print('PASS_NONCONVEX_CALIBRATION_SERIALIZATION_WEIGHTED_INTERCEPT_AND_RUNTIME_FEATURE_PARITY')

if __name__=='__main__':main()
