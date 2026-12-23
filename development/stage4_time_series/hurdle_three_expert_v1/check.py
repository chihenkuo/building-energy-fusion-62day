from experiment import *
def main():
    rng=np.random.default_rng(20261010)
    hist=rng.uniform(0,4,(24,672));hist[rng.random(hist.shape)<.15]=0
    state=gate.history_state(hist,np.ones(hist.shape,dtype=bool))
    loc=rng.integers(0,24,768);hours=rng.integers(0,1488,768);p=rng.uniform(.2,4,(768,3))
    heads=np.column_stack([rng.uniform(.1,.9,768),rng.uniform(.2,4,768)])
    x,names=gate.features(state,loc,hours,p);y=p@np.array([.2,.3,.5])+rng.normal(0,.03,768);w=rng.uniform(.1,2,768);w/=w.sum()
    models=fit_models(p,y,w,x,names,heads);assert len(models)==4
    for arm,m in models.items():
        raw,nn=inputs_for(arm,x,names,heads);q,weights=gate.predict(m,p,raw,nn)
        assert m['optimizer_success'];np.testing.assert_allclose(weights.sum(1),1,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(q,gate.predict(json.loads(json.dumps(m)),p,raw,nn)[0])
        assert ((q>=p.min(1)-1e-12)&(q<=p.max(1)+1e-12)).all()
    cases=[]
    for ds,origin in [('main','2016-06-01'),('external','2019-01-01')]:
        base,key,meta,location,eligible,experts,state,head=outer_inputs(ds,origin)
        assert experts.shape==(len(base),3) and np.isfinite(experts).all() and np.isfinite(head).all()
        reference=read(TS/'reliability_hybrid_v1/prediction_completion.json')['predictions']
        item=next(i for i in reference if (i['dataset'],i['origin'],i['arm'])==(ds,origin,'half_control'))
        old=pd.read_parquet(item['path']);np.testing.assert_array_equal(old[key],base[key]);np.testing.assert_array_equal(experts[:,:2].mean(1),old.prediction_log)
        row=np.flatnonzero(eligible)[::max(1,int(eligible.sum())//8192)][:8192]
        x3,n3=gate.features(state,location[row],meta.horizon_hour.to_numpy()[row],experts[row]);x2,n2=gate.features(state,location[row],meta.horizon_hour.to_numpy()[row],experts[row,:2])
        for i,name in enumerate(n2):np.testing.assert_array_equal(x2[:,i],x3[:,n3.index(name)])
        np.testing.assert_allclose(experts[~eligible].mean(1),(2*experts[~eligible,0]+experts[~eligible,2])/3,rtol=1e-15,atol=1e-15)
        cases.append(dict(dataset=ds,origin=origin,rows=len(base),eligible_rows=int(eligible.sum()),feature_rows=len(row)))
    paths=[ROOT/'experiment.py',Path(__file__),TS/'learned_two_expert_v1/experiment.py',TS/'hurdle_gate_v1/pipeline.py',PARENT/'gate.py']
    record=dict(status='PASS_SYNTHETIC4_GATE_FITS_AND2_ACTUAL_OUTER_HEAD_REPLAYS',source_pins={str(p):sha(p) for p in paths},cases=cases,synthetic_fits=4,real_fits=0,calibration_targets_read=False,outer_targets_read=False)
    write(ROOT/'checks.json',record);print(json.dumps(record),flush=True)
if __name__=='__main__':main()
