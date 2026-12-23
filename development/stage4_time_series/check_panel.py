import tempfile
import numpy as np
import pandas as pd
from panel import *

def main():
    start=pd.Timestamp('2016-01-01');origin=start+pd.Timedelta(days=28)
    times=pd.date_range(start,origin,freq='h',inclusive='left')
    prior=pd.DataFrame({'original_row_id':np.arange(len(times)),'building_id':1,'meter':0,'site_id':0,'timestamp':times})[META]
    prior=prior.drop(index=5).reset_index(drop=True);y=np.full(len(prior),2.,dtype='float32');y[0]=0
    futuretimes=pd.date_range(origin,periods=HORIZON,freq='h')
    outer=pd.DataFrame({'original_row_id':10000+np.arange(HORIZON),'building_id':1,'meter':0,'site_id':0,'timestamp':futuretimes})[META]
    new=outer.iloc[:10].copy();new.original_row_id+=10000;new.building_id=2;outer=pd.concat([outer,new],ignore_index=True)
    cat,values,mask,ids,future=build_panel(prior,y,outer,origin,start)
    need(values[0,0]==0 and mask[0,0] and values[0,5]==0 and not mask[0,5],'Missing hours conflated with true zeros')
    need(ids[0,5]==-1 and cat.sequence_eligible.tolist()==[True,False],'Incorrect fallback coverage')
    checks=['Observed zero and missing placeholder remain distinct; unknown series retained for fallback']
    order=np.random.default_rng(0).permutation(len(prior));b=build_panel(prior.iloc[order],y[order],outer,origin,start)
    for x,z in zip([values,mask,ids],b[1:4]):np.testing.assert_array_equal(x,z)
    checks.append('Panel construction invariant to source row order and preserves IDs')
    mutations=[]
    late=prior.copy();late.loc[0,'timestamp']=origin;mutations.append((late,y,outer))
    duplicate=pd.concat([prior,prior.iloc[:1]],ignore_index=True);mutations.append((duplicate,np.r_[y,y[:1]],outer))
    label=outer.assign(meter_reading=1.);mutations.append((prior,y,label))
    for a,b,c in mutations:
        try:build_panel(a,b,c,origin,start)
        except ValueError:pass
        else:raise AssertionError('Boundary violation accepted')
    checks.append('Reject target at forecast origin, duplicated source identity and future energy column')
    full=pd.date_range(start,origin+pd.Timedelta(hours=HORIZON),freq='h',inclusive='left')
    weather=pd.DataFrame({'site_id':0,'timestamp':full,'air_temperature':25.,'dew_temperature':20.})
    weather.loc[0,'air_temperature']=np.nan
    ex=make_exog(weather,[0],start,origin+pd.Timedelta(hours=HORIZON))
    need(ex.shape==(1,CONTEXT+HORIZON,len(EXOG)) and ex[0,0,6]==0 and ex[0,0,8]==1,'Wrong missing-weather representation')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)/'panel';m=save_panel(root,prior,y,outer,origin,start,weather,{})
        frame=training_frame(root,0);future= future_frame(root,0)
        need(frame.ds.max()<origin and future.ds.min()==origin and len(future)==HORIZON,'Prediction history boundary failed')
        need('y' not in future and 'available_mask' not in future,'Future target leaked through covariates')
        need(frame.available_mask.sum()==len(prior) and m['fallback_outer_rows']==10,'Missing/fallback rows dropped')
        verify(m['artifact_pins'])
    checks.append('Saved panel hashes, availability masks, future covariates and fallback row count replay correctly')
    write(HERE/'panel_checks_v1.json',{'status':'PASS_FOUR_SEQUENCE_PANEL_CHECK_GROUPS','checks':checks,'model_fits':0,'real_outer_target_values_read':False})
    print('PASS',len(checks),'sequence panel groups;0fits')

if __name__=='__main__':main()
