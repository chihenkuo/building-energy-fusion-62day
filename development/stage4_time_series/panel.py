"""Target-boundary-safe hourly panels shared by task-specific and pretrained models."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
HORIZON=62*24
CONTEXT=28*24
META=['original_row_id','building_id','meter','site_id','timestamp']
WEATHER=['air_temperature','dew_temperature']
EXOG=['hour_sin','hour_cos','week_sin','week_cos','year_sin','year_cos','air_temperature','dew_temperature','air_temperature_missing','dew_temperature_missing']
OFFSETS=[-5,0,-7,-5,-8,0,-5,-5,-5,-6,-7,-5,0,-6,-5,-5]

def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def verify(pins):
    for p,h in pins.items():need(sha(p)==h,'Changed source: '+str(p))

def build_panel(prior,y,outer,origin,history_start):
    origin=pd.Timestamp(origin);start=pd.Timestamp(history_start)
    need(start==start.floor('h') and origin==origin.floor('h') and start<origin,'Nonhourly bounds')
    need(list(prior)==META and list(outer)==META,'Unexpected metadata projection')
    need(prior.timestamp.ge(start).all() and prior.timestamp.lt(origin).all(),'Prior target reaches forecast origin')
    need(outer.timestamp.ge(origin).all() and outer.timestamp.lt(origin+pd.Timedelta(hours=HORIZON)).all(),'Outer metadata outside62days')
    need(prior.original_row_id.is_unique and outer.original_row_id.is_unique,'Duplicate row identities')
    need(not set(prior.original_row_id).intersection(outer.original_row_id),'Prior/evaluation identities overlap')
    y=np.asarray(y,dtype='float32');need(len(y)==len(prior) and np.isfinite(y).all() and (y>=0).all(),'Invalid native log targets')
    joined=pd.concat([prior[META[1:4]],outer[META[1:4]]],ignore_index=True).drop_duplicates()
    need(not joined.duplicated(['building_id','meter']).any(),'Stream site changes')
    catalog=joined.sort_values(['meter','building_id']).reset_index(drop=True);catalog['series_index']=np.arange(len(catalog),dtype='int32')
    mapping={(int(r.building_id),int(r.meter)):int(r.series_index) for r in catalog.itertuples()}
    ntime=int((origin-start)/pd.Timedelta(hours=1));shape=(len(catalog),ntime)
    values=np.zeros(shape,dtype='float32');mask=np.zeros(shape,dtype='bool');row_ids=np.full(shape,-1,dtype='int64')
    def indices(frame,base):
        series=np.fromiter((mapping[int(b),int(m)] for b,m in zip(frame.building_id,frame.meter)),dtype='int32',count=len(frame))
        delta=(frame.timestamp-base)/pd.Timedelta(hours=1)
        need(np.equal(delta,np.floor(delta)).all(),'Nonhourly source records')
        return series,delta.to_numpy(dtype='int32')
    s,t=indices(prior,start);flat=s.astype('int64')*ntime+t
    need(len(np.unique(flat))==len(flat),'Duplicate stream-hour targets')
    values[s,t]=y;mask[s,t]=True;row_ids[s,t]=prior.original_row_id.to_numpy(dtype='int64')
    os,ot=indices(outer,origin)
    need(len(np.unique(os.astype('int64')*HORIZON+ot))==len(outer),'Duplicate outer stream-hour')
    future=outer.copy();future['series_index']=os;future['horizon_hour']=ot
    counts=mask[:,-CONTEXT:].sum(1)
    catalog['observed_hours_in_last28days']=counts;catalog['observed_hours_total']=mask.sum(1)
    catalog['sequence_eligible']=counts>=168
    return catalog,values,mask,row_ids,future

def make_exog(weather,sites,start,end):
    need(list(weather)==['site_id','timestamp']+WEATHER,'Unexpected weather columns')
    need(not weather.duplicated(['site_id','timestamp']).any(),'Duplicate weather keys')
    times=pd.date_range(start,end,freq='h',inclusive='left')
    h=times.hour.to_numpy();dow=times.dayofweek.to_numpy();doy=times.dayofyear.to_numpy()
    cal=np.column_stack([np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),np.sin(2*np.pi*(dow*24+h)/168),np.cos(2*np.pi*(dow*24+h)/168),np.sin(2*np.pi*doy/366),np.cos(2*np.pi*doy/366)]).astype('float32')
    blocks=[]
    for site in sites:
        w=weather.loc[weather.site_id.eq(site)].set_index('timestamp')[WEATHER].reindex(times).to_numpy(dtype='float32')
        missing=~np.isfinite(w);filled=np.where(missing,0,w)
        blocks.append(np.column_stack([cal,filled,missing.astype('float32')]))
    return np.asarray(blocks,dtype='float32')

def save_panel(dest,prior,y,outer,origin,start,weather,source_pins):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=False)
    catalog,values,mask,ids,future=build_panel(prior,y,outer,origin,start)
    sites=sorted(catalog.site_id.unique().tolist());exog=make_exog(weather,sites,start,pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
    need(exog.shape[1]==values.shape[1]+HORIZON,'Weather/time grid mismatch')
    for name,array in [('past_log',values),('past_mask',mask),('past_row_ids',ids),('calendar_weather',exog)]:np.save(dest/(name+'.npy'),array,allow_pickle=False)
    catalog.to_parquet(dest/'catalog.parquet',index=False);future.to_parquet(dest/'future_mapping.parquet',index=False)
    files={str(p.resolve()):sha(p) for p in dest.iterdir() if p.is_file()}
    manifest={'status':'COMPLETE_TARGET_SAFE_SEQUENCE_PANEL','origin':str(pd.Timestamp(origin)),'history_start':str(pd.Timestamp(start)),
        'history_hours':values.shape[1],'horizon_hours':HORIZON,'context_hours':CONTEXT,'streams':len(catalog),'sites':sites,'exogenous_columns':EXOG,
        'observed_prior_hours':int(mask.sum()),'true_zero_prior_hours':int(((values==0)&mask).sum()),'missing_prior_hours':int((~mask).sum()),
        'eligible_streams':int(catalog.sequence_eligible.sum()),'fallback_streams':int((~catalog.sequence_eligible).sum()),
        'outer_rows':len(future),'fallback_outer_rows':int(future.series_index.isin(catalog.loc[~catalog.sequence_eligible,'series_index']).sum()),
        'missing_target_storage':'Zero placeholder with available_mask=false; never an observed zero or scored training label.',
        'weather':'Observed-weather-conditional task; missing weather0plus explicit mask. No target-dependent interpolation.',
        'source_pins':source_pins,'artifact_pins':files,'outer_target_values_stored':False,'model_fits':0}
    write(dest/'manifest.json',manifest);return manifest

def training_frame(root,meter,*,exclude_ineligible=True):
    root=Path(root);m=read(root/'manifest.json');cat=pd.read_parquet(root/'catalog.parquet')
    selected=cat.loc[cat.meter.eq(meter)&(cat.sequence_eligible if exclude_ineligible else True)]
    y=np.load(root/'past_log.npy',mmap_mode='r');mask=np.load(root/'past_mask.npy',mmap_mode='r');exog=np.load(root/'calendar_weather.npy',mmap_mode='r')
    times=pd.date_range(m['history_start'],m['origin'],freq='h',inclusive='left');site_map={s:i for i,s in enumerate(m['sites'])}
    blocks=[]
    for r in selected.itertuples():
        index=int(r.series_index);f=pd.DataFrame({'unique_id':str(index),'ds':times,'y':y[index].copy(),'available_mask':mask[index].astype('float32')})
        w=exog[site_map[r.site_id],:len(times)]
        for j,c in enumerate(EXOG):f[c]=w[:,j]
        blocks.append(f)
    need(blocks,'No eligible streams');return pd.concat(blocks,ignore_index=True)

def future_frame(root,meter):
    root=Path(root);m=read(root/'manifest.json');cat=pd.read_parquet(root/'catalog.parquet');exog=np.load(root/'calendar_weather.npy',mmap_mode='r')
    times=pd.date_range(m['origin'],periods=HORIZON,freq='h');site_map={s:i for i,s in enumerate(m['sites'])};blocks=[]
    for r in cat.loc[cat.meter.eq(meter)&cat.sequence_eligible].itertuples():
        f=pd.DataFrame({'unique_id':str(r.series_index),'ds':times});w=exog[site_map[r.site_id],-HORIZON:]
        for j,c in enumerate(EXOG):f[c]=w[:,j]
        blocks.append(f)
    need(blocks,'No eligible future series');return pd.concat(blocks,ignore_index=True)
