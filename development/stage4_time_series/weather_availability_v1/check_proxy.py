import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import write,sha,need
from proxy import diurnal_proxy
import numpy as np
import pandas as pd

origin=pd.Timestamp('2020-02-01')
dates=pd.date_range(origin-pd.Timedelta(hours=696),periods=696,freq='h')
f=pd.DataFrame({'site_id':0,'timestamp':dates,'air':dates.hour.to_numpy(dtype=float),
    'dew':np.full(len(dates),np.nan),'wind':np.where(np.arange(len(dates))%48<24,350.,10.)})
f.loc[f.timestamp.lt(origin-pd.Timedelta(hours=672)),'air']=100000.
f.loc[f.timestamp.dt.hour.eq(3),'air']=np.nan
cols=['air','dew','wind'];kwargs=dict(origin=origin,sites=[0,1],columns=cols,circular=['wind'])
p,s=diurnal_proxy(f,**kwargs)
need(len(p)==2*1488,'Wrong grid')
site=p.loc[p.site_id.eq(0)]
np.testing.assert_array_equal(site.loc[site.timestamp.dt.hour.eq(0),'air'],0.)
np.testing.assert_allclose(site.loc[site.timestamp.dt.hour.eq(3),'air'],np.mean([h for h in range(24) if h!=3]))
need(site.dew.isna().all() and p.loc[p.site_id.eq(1),cols].isna().all().all(),'Missing data invented')
np.testing.assert_allclose(np.mod(site.wind+180,360)-180,0,atol=1e-10)
prefix=f.loc[f.timestamp.ge(origin-pd.Timedelta(hours=672))].copy()
again,_=diurnal_proxy(prefix,**kwargs);pd.testing.assert_frame_equal(p,again,check_exact=True)
bad=pd.concat([f,pd.DataFrame({'site_id':[0],'timestamp':[origin],'air':[1.],'dew':[1.],'wind':[1.]})],ignore_index=True)
try:diurnal_proxy(bad,**kwargs)
except ValueError:pass
else:raise AssertionError('Future weather accepted')
# Independent scalar oracle for every synthetic forecast value, excluding circular wrap.
for site_id in [0,1]:
    g=prefix.loc[prefix.site_id.eq(site_id)]
    for row in p.loc[p.site_id.eq(site_id)].itertuples():
        for col in ['air','dew']:
            v=[float(getattr(r,col)) for r in g.itertuples() if r.timestamp.hour==row.timestamp.hour and np.isfinite(getattr(r,col))]
            if not v:v=[float(getattr(r,col)) for r in g.itertuples() if np.isfinite(getattr(r,col))]
            expected=sum(v)/len(v) if v else np.nan
            np.testing.assert_allclose(getattr(row,col),expected,equal_nan=True)
write(ROOT/'proxy_checks_v1.json',{'status':'PASS_PREORIGIN_DIURNAL_PROXY',
    'true_zero_preserved':True,'missing_hour_fallback':True,'all_missing_preserved':True,
    'future_input_rejected':True,'outside_context_invariance':True,'circular_wrap_checked':True,
    'scalar_oracle_forecast_values':len(p)*2,'energy_rows_read':0,
    'source_pins':{str(p):sha(p) for p in [Path(__file__),ROOT/'proxy.py']}})
print('PASS_PREORIGIN_DIURNAL_PROXY',flush=True)
