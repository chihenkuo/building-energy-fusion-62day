from experiment import *

def main():
    rng=np.random.default_rng(729); p=rng.uniform(.1,5,(512,2)); history=rng.uniform(0,5,(8,672)); mask=np.ones_like(history,dtype=bool)
    state=gate.history_state(history,mask); loc=np.arange(512)%8; horizons=np.arange(512)%1488
    x,names=gate.features(state,loc,horizons,p); mix=1/(1+np.exp(-(p[:,0]-p[:,1])))
    y=mix*p[:,0]+(1-mix)*p[:,1]; w=np.full(512,1/512); g=gate.fit_global(p,y,w); checks=[]
    for arm in ['generic3','conditional3']:
        m=gate.fit_conditional(p,y,w,x,names,arm,g); q,ww=gate.predict(m,p,x,names)
        need(ww.shape==(512,2) and set(n for n in names if n.startswith('expert'))=={'expert0','expert1'},'Wrong two-expert dimensions')
        np.testing.assert_allclose(ww.sum(1),1,rtol=1e-12)
        restored=json.loads(json.dumps(m)); np.testing.assert_array_equal(q,gate.predict(restored,p,x,names)[0])
        checks.append(dict(selector=arm,iterations=m['iterations'],mse=float(np.mean((q-y)**2))))
    observed=np.ones((3,1488),dtype=bool); observed[1,50:]=False; observed[2]=False
    series,hours,weights=sampled_rows(observed,np.array([0,1,2]),90)
    need(len(series)==114 and np.sum(series==0)==64 and np.sum(series==1)==50 and not (series==2).any(),'Wrong sample support')
    np.testing.assert_allclose([weights[series==0].sum(),weights[series==1].sum()],[1488/1538,50/1538],rtol=1e-12)
    rr=np.random.default_rng(20261009+90)
    np.testing.assert_array_equal(hours[series==0],np.sort(rr.choice(np.arange(1488),64,replace=False)))
    np.testing.assert_array_equal(hours[series==1],np.sort(rr.choice(np.arange(50),50,replace=False)))
    sys.path.insert(0,str(PARENT))
    sp=importlib.util.spec_from_file_location('two_expert_parent_check',PARENT/'run_gate.py'); parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
    replays=[]
    for dataset,origin in [('main','2016-06-01'),('external','2019-01-01')]:
        a=outer_inputs(dataset,origin); b=parent.outer_inputs(dataset,origin)
        np.testing.assert_array_equal(a[5],b[5][:,:2]); np.testing.assert_array_equal(a[4],b[4])
        np.testing.assert_array_equal(a[5].mean(1),(b[5][:,0]+b[5][:,1])/2)
        for key in a[6]: np.testing.assert_array_equal(a[6][key],b[6][key])
        replays.append(dict(dataset=dataset,origin=origin,rows=len(a[5]),eligible_rows=int(a[4].sum())))
        del a,b
    case=next(c for c in read(PARENT/'preparation_completion_v1.json')['cases'] if c['dataset']=='main' and c['outer_origin']=='2016-06-01' and c['offset_days']==90)
    pins=authenticate_case(case); pp,selected,st=historical_inputs(case)
    need(pp.shape[1]==2 and len(pp)==case['future_grid_rows'],'Wrong real historical grid')
    write(ROOT/'checks.json',dict(status='PASS_TWO_EXPERT_FITS_SAMPLING_AND_ACTUAL_MAIN_EXTERNAL_REPLAYS',synthetic_fits=checks,outer_replays=replays,
        historical_grid_rows=len(pp),historical_prediction_pins=pins,calibration_targets_decoded=False,outer_targets_read=False,
        source_pins={str(p):sha(p) for p in [Path(__file__),ROOT/'experiment.py',ROOT/'score.py',PARENT/'gate.py',PARENT/'run_gate.py']}))
    print('PASS_TWO_EXPERT_FITS_SAMPLING_AND_ACTUAL_MAIN_EXTERNAL_REPLAYS',flush=True)

if __name__=='__main__': main()
