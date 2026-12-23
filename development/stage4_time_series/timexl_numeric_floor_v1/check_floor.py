import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from models import *
from panel import write,read,pd
torch.set_num_threads(2)
records=[]
for family in FAMILIES:
    m=make_model(family,steps=2)
    # Near-constant positive history and a true observed zero, plus an unavailable point.
    t=torch.zeros(2,CONTEXT+HORIZON,12,1)
    t[:,:,0]=3.5616481;t[:,:,1]=1
    t[0,10,1]=0;t[0,10,0]=0
    t[1,10,0]=0
    for j in range(10):t[:,:,2+j,0]=torch.arange(CONTEXT+HORIZON)[None,:]/(10+j)
    cols=pd.Index(['y','available_mask']+list(EXOG))
    raw=t.clone();norm=m._normalization({'temporal':t.clone(),'temporal_cols':cols},0)
    mu=m.scaler.x_shift.clone();scale=m.scaler.x_scale.clone()
    need(float(scale[0,0,0,0])>=.1-1e-7,'Target floor missing')
    stats_mask=raw[:,:,1:2,:].clone();stats_mask[:,CONTEXT:]=0
    from neuralforecast.common._scalers import std_statistics
    scaler_order=[0]+[cols.get_loc(c) for c in m._get_temporal_exogenous_cols(cols)]
    native_x=raw[:,:,scaler_order]
    expected_mu,expected_scale=std_statistics(native_x,stats_mask,dim=1)
    torch.testing.assert_close(mu,expected_mu,rtol=0,atol=0)
    torch.testing.assert_close(scale[:,:,1:],expected_scale[:,:,1:],rtol=0,atol=0)
    torch.testing.assert_close(norm['temporal'][:,:,1],raw[:,:,1],rtol=0,atol=0)
    altered=raw.clone();altered[:,CONTEXT:,0]=1e6
    m._normalization({'temporal':altered,'temporal_cols':cols},0)
    torch.testing.assert_close(m.scaler.x_shift,mu,rtol=0,atol=0);torch.testing.assert_close(m.scaler.x_scale,scale,rtol=0,atol=0)
    records.append(dict(family=family,target_scale=float(scale[0,0,0,0]),native_target_scale=float(expected_scale[0,0,0,0]),
        covariate_statistics_unchanged=True,availability_mask_unchanged=True,future_targets_do_not_change_statistics=True))
write(ROOT/'floor_checks.json',dict(status='PASS_BOTH_FLOORED_MODELS_PRIOR_STATISTICS_AND_MASK_CONTRACT',results=records,
    project_data_used=False,source_pins={str(p):sha(p) for p in [Path(__file__),ROOT/'models.py',ROOT.parent/'conditioning_v1/conditioning.py']}))
print('PASS_BOTH_FLOORED_MODELS_PRIOR_STATISTICS_AND_MASK_CONTRACT')
