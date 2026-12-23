"""Fixed pre-origin 28-day diurnal weather climatology; no energy inputs."""
import numpy as np
import pandas as pd

def diurnal_proxy(prior, *, origin, sites, columns, circular=(), horizon=1488, context=672):
    origin=pd.Timestamp(origin)
    if list(prior)!=['site_id','timestamp']+list(columns):raise ValueError('Unexpected weather-only schema')
    if prior[['site_id','timestamp']].isna().any().any() or prior.duplicated(['site_id','timestamp']).any():raise ValueError('Invalid weather keys')
    if not prior.timestamp.lt(origin).all():raise ValueError('Forecast-origin/future weather supplied to proxy')
    if not prior.timestamp.eq(prior.timestamp.dt.floor('h')).all():raise ValueError('Nonhourly timestamps')
    if not set(circular)<=set(columns):raise ValueError('Unknown circular variable')
    history=prior.loc[prior.timestamp.ge(origin-pd.Timedelta(hours=context))].copy()
    times=pd.date_range(origin,periods=horizon,freq='h');hours=times.hour.to_numpy()
    blocks=[];supports=[]
    def mean(values,circle):
        values=values[np.isfinite(values)]
        if not len(values):return np.nan
        if not circle:return float(np.mean(values,dtype='float64'))
        angles=np.deg2rad(values);s=float(np.sin(angles).mean());c=float(np.cos(angles).mean())
        if np.hypot(s,c)<1e-8:return np.nan
        return float(np.rad2deg(np.arctan2(s,c))%360)
    for site in sites:
        group=history.loc[history.site_id.eq(site)]
        block=pd.DataFrame({'site_id':site,'timestamp':times})
        for col in columns:
            values=group[col].to_numpy(dtype='float64');circle=col in circular
            fallback=mean(values,circle);hourly=[]
            for hour in range(24):
                selected=values[group.timestamp.dt.hour.to_numpy()==hour]
                support=int(np.isfinite(selected).sum());value=mean(selected,circle)
                used_fallback=not np.isfinite(value)
                if used_fallback:value=fallback
                hourly.append(value)
                supports.append({'site_id':site,'variable':col,'hour':hour,'hourly_observations':support,
                    'whole_context_observations':int(np.isfinite(values).sum()),
                    'whole_context_fallback':used_fallback,'proxy_available':bool(np.isfinite(value))})
            block[col]=np.asarray(hourly,dtype='float64')[hours]
        blocks.append(block)
    return pd.concat(blocks,ignore_index=True),pd.DataFrame(supports)
