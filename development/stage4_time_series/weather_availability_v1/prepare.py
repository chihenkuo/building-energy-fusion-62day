import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
from proxy import diurnal_proxy
MAIN_COLS=['air_temperature','cloud_coverage','dew_temperature','precip_depth_1_hr','sea_level_pressure','wind_direction','wind_speed']
EXT_COLS=['temperature_2m','dew_point_2m','relative_humidity_2m','pressure_msl','cloud_cover','wind_speed_10m','wind_direction_10m','precipitation','shortwave_radiation']
ORIGINS={'main':['2016-06-01','2016-07-01','2016-08-01'],'external':['2019-01-01','2019-04-01','2019-07-01','2019-10-01']}

def sources():
    ext_binding=RESEARCH/'external_candidates/cu_bems/local_calendar_temperature_v1/release_v1.json'
    need(sha(ext_binding)=='d11bc179eccacbd50e74fb4baa3d1a39703b9aa4c7ff232ad23de97ab4ef3d3c','Changed weather source binding')
    e=read(ext_binding);paths={'main':RESEARCH.parent/'weather_train.csv','external':Path(e['weather'])}
    main=read(HERE/'prepared_main/2016-06-01/manifest.json')
    pins={str(paths['main']):main['source_pins'][str(paths['main'])],str(paths['external']):e['input_sha256'][str(paths['external'])],str(ext_binding):sha(ext_binding)}
    verify(pins);return paths,pins

def load_weather(paths):
    main=pd.read_csv(paths['main'],usecols=['site_id','timestamp']+MAIN_COLS,parse_dates=['timestamp'])
    main.timestamp+=pd.to_timedelta(main.site_id.map(dict(enumerate(OFFSETS))),unit='h')
    ext=pd.read_csv(paths['external'],usecols=['timestamp']+EXT_COLS,parse_dates=['timestamp']);ext['site_id']=0
    return {'main':main[['site_id','timestamp']+MAIN_COLS],'external':ext[['site_id','timestamp']+EXT_COLS]}

def main():
    checks=read(ROOT/'proxy_checks_v1.json');need(checks['status']=='PASS_PREORIGIN_DIURNAL_PROXY','Unchecked proxy');verify(checks['source_pins'])
    paths,pins=sources();weather=load_weather(paths)
    for p in [Path(__file__),ROOT/'proxy.py',ROOT/'check_proxy.py',ROOT/'proxy_checks_v1.json',HERE/'panel.py']:pins[str(p)]=sha(p)
    panels=[]
    for dataset,origins in ORIGINS.items():
        for origin in origins:
            panel=HERE/('prepared_main' if dataset=='main' else 'external_v1/prepared')/origin
            m=read(panel/'manifest.json');need(m['exogenous_columns']==EXOG and m['horizon_hours']==HORIZON,'Changed panel schema')
            for p in [panel/'manifest.json',panel/'calendar_weather.npy']:
                pins[str(p)]=sha(p)
                if p.name!='manifest.json':need(pins[str(p)]==m['artifact_pins'][str(p)],'Changed panel weather')
            panels.append({'dataset':dataset,'origin':origin,'panel':str(panel),'sites':m['sites']})
    verify(pins)
    write(ROOT/'input_release_v1.json',{'status':'FROZEN_PREORIGIN_WEATHER_PROXY_INPUTS','pins':pins,'panels':panels,
        'created_at':datetime.datetime.now().astimezone().isoformat(),
        'recipe':'For each site, variable and forecast hour-of-day, mean observed values in the preceding672 hours. Missing hour uses whole-context mean; wholly missing variable stays missing. Wind direction uses circular means.',
        'scope':'Fixed28day diurnal climatology sensitivity; not an operational weather forecast. No outcomes used to select recipe.',
        'columns':{'main':MAIN_COLS,'external':EXT_COLS},'energy_targets_read':False,'model_fits':0})
    outputs=[];outpins={}
    for item in panels:
        dataset,origin=item['dataset'],item['origin'];panel=Path(item['panel']);raw=weather[dataset]
        cols=MAIN_COLS if dataset=='main' else EXT_COLS;wind='wind_direction' if dataset=='main' else 'wind_direction_10m'
        prior=raw.loc[raw.timestamp.lt(pd.Timestamp(origin))].copy()
        future,support=diurnal_proxy(prior,origin=origin,sites=item['sites'],columns=cols,circular=[wind])
        dest=ROOT/'prepared'/dataset/origin;dest.mkdir(parents=True,exist_ok=False)
        future.to_parquet(dest/'future_weather.parquet',index=False);support.to_parquet(dest/'support.parquet',index=False)
        canonical=future.rename(columns={'temperature_2m':'air_temperature','dew_point_2m':'dew_temperature'}) if dataset=='external' else future
        exog=make_exog(canonical[['site_id','timestamp']+WEATHER],item['sites'],origin,pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
        original=np.load(panel/'calendar_weather.npy',mmap_mode='r')[:,-HORIZON:]
        np.testing.assert_array_equal(exog[:,:,:6],original[:,:,:6])
        need(np.isfinite(exog).all() and exog.shape==original.shape,'Invalid proxy exog')
        np.save(dest/'future_exog.npy',exog,allow_pickle=False)
        for p in dest.iterdir():outpins[str(p)]=sha(p)
        outputs.append({**item,'output':str(dest),'weather_rows':len(future),'missing_proxy_values':int(future[cols].isna().sum().sum()),'calendar_unchanged':True})
        print('PREPARED_WEATHER_PROXY',dataset,origin,flush=True)
    write(ROOT/'preparation_completion_v1.json',{'status':'COMPLETE_SEVEN_PREORIGIN_WEATHER_PROXY_INPUTS',
        'input_release_sha256':sha(ROOT/'input_release_v1.json'),'outputs':outputs,'artifact_pins':outpins,
        'energy_targets_read':False,'future_energy_prediction_generated':False,'model_fits':0})

if __name__=='__main__':main()
