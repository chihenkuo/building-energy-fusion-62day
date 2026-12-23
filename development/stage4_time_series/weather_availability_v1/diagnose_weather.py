"""Independent scalar temperature replay and weather-only error diagnostics."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import math
from prepare import ROOT,HERE,CONTEXT,HORIZON,read,write,need,verify,sha,sources,load_weather
import numpy as np
import pandas as pd

def main():
    done=read(ROOT/'preparation_completion_v1.json');need(done['status']=='COMPLETE_SEVEN_PREORIGIN_WEATHER_PROXY_INPUTS','Incomplete proxy preparation')
    need(sha(ROOT/'input_release_v1.json')==done['input_release_sha256'],'Changed proxy policy')
    verify(read(ROOT/'input_release_v1.json')['pins']);verify(done['artifact_pins'])
    paths,_=sources();weather=load_weather(paths);rows=[];checks=[]
    for item in done['outputs']:
        dataset,origin=item['dataset'],pd.Timestamp(item['origin']);raw=weather[dataset]
        p=pd.read_parquet(item['output']+'/future_weather.parquet')
        cols=['air_temperature','dew_temperature'] if dataset=='main' else ['temperature_2m','dew_point_2m']
        past=raw.loc[raw.timestamp.ge(origin-pd.Timedelta(hours=CONTEXT)) & raw.timestamp.lt(origin)]
        # Separate scalar oracle: Python finite-value lists and math.fsum.
        replay=0
        for site in item['sites']:
            history=past.loc[past.site_id.eq(site)]
            target=p.loc[p.site_id.eq(site)]
            for col in cols:
                finite=[float(v) for v in history[col] if math.isfinite(v)]
                for hour in range(24):
                    values=[float(v) for v in history.loc[history.timestamp.dt.hour.eq(hour),col] if math.isfinite(v)]
                    if not values:values=finite
                    expected=math.fsum(values)/len(values) if values else np.nan
                    actual=target.loc[target.timestamp.dt.hour.eq(hour),col].to_numpy()
                    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12,equal_nan=True);replay+=len(actual)
        observed=raw.loc[raw.timestamp.ge(origin)&raw.timestamp.lt(origin+pd.Timedelta(hours=HORIZON)),['site_id','timestamp']+cols]
        joined=p[['site_id','timestamp']+cols].merge(observed,on=['site_id','timestamp'],how='left',validate='one_to_one',suffixes=('_proxy','_observed'))
        joined['week']=((joined.timestamp-origin)/pd.Timedelta(hours=168)).astype(int)+1
        for site,g in joined.groupby('site_id'):
            for col in cols:
                for week in [0]+sorted(g.week.unique().tolist()):
                    sub=g if week==0 else g.loc[g.week.eq(week)]
                    predicted=sub[col+'_proxy'].to_numpy();truth=sub[col+'_observed'].to_numpy()
                    valid=np.isfinite(predicted)&np.isfinite(truth);error=predicted[valid]-truth[valid]
                    rows.append({'dataset':dataset,'origin':str(origin.date()),'site_id':int(site),
                        'variable':'air_temperature' if col in ['air_temperature','temperature_2m'] else 'dew_temperature',
                        'horizon_week':int(week),'n':len(error),'total_hours':len(sub),
                        'sse':float(np.sum(error**2)),'sae':float(np.sum(np.abs(error))),
                        'bias_sum':float(error.sum()),'rmse_c':float(np.sqrt(np.mean(error**2))) if len(error) else None,
                        'mae_c':float(np.mean(np.abs(error))) if len(error) else None})
        checks.append({'dataset':dataset,'origin':str(origin.date()),'scalar_replayed_temperature_values':replay,
            'latest_weather_used_for_proxy':str(past.timestamp.max()),'earliest_allowed_weather':str(origin-pd.Timedelta(hours=CONTEXT)),
            'proxy_temperature_available_fraction':float(np.isfinite(p[cols].to_numpy()).mean())})
    table=pd.DataFrame(rows);table.to_csv(ROOT/'temperature_errors_by_site_lead_v1.csv',index=False)
    summary=[]
    for (dataset,variable),g in table.loc[table.horizon_week.eq(0)].groupby(['dataset','variable']):
        n=int(g.n.sum());summary.append({'dataset':dataset,'variable':variable,'valid_weather_hours':n,
            'rmse_c':float(np.sqrt(g.sse.sum()/n)),'mae_c':float(g.sae.sum()/n),'mean_bias_c':float(g.bias_sum.sum()/n)})
    write(ROOT/'weather_diagnostics_v1.json',{'status':'COMPLETE_WEATHER_ONLY_CLIMATOLOGY_DIAGNOSTICS',
        'scope':'Weather prediction errors only. No energy accuracy, uncertainty coverage, deployment or SOTA claim.',
        'summary':summary,'independent_replay':checks,'energy_targets_read':False,'energy_models_evaluated':False,
        'source_pins':{str(ROOT/'preparation_completion_v1.json'):sha(ROOT/'preparation_completion_v1.json'),str(ROOT/'diagnose_weather.py'):sha(ROOT/'diagnose_weather.py'),str(ROOT/'temperature_errors_by_site_lead_v1.csv'):sha(ROOT/'temperature_errors_by_site_lead_v1.csv')}})
    print(summary,flush=True)

if __name__=='__main__':main()
