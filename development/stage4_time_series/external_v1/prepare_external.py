"""CU-BEMS sequence panels from strictly prior monthly labels and future metadata."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys
from pathlib import Path
EXT=Path(__file__).resolve().parent
sys.path.insert(0,str(EXT.parent))
from panel import *
SOURCE=RESEARCH/'external_candidates/cu_bems'
sys.path.insert(0,str(SOURCE))
from monthly_target_store import read_prior_targets,metadata_grid
from feature_adapter import select_prior_labels,check_metadata

ORIGINS=['2019-01-01','2019-04-01','2019-07-01','2019-10-01']
LOADS={'AC':0,'Light':1,'Plug':2}

def project(meta,contract):
    check_metadata(meta,contract)
    stream_map={r['stream_id']:i for i,r in enumerate(contract['stream_map'])}
    projected=pd.DataFrame({'original_row_id':meta.row_id.to_numpy(dtype='int64'),
        'building_id':meta.stream_id.map(stream_map).to_numpy(dtype='int32'),
        'meter':meta.load_type.map(LOADS).to_numpy(dtype='int8'),'site_id':np.zeros(len(meta),dtype='int8'),
        'timestamp':meta.timestamp_source.to_numpy()})[META]
    need(projected.original_row_id.is_unique and not projected.isna().any().any(),'Invalid surrogate mapping')
    return projected

def main():
    binding=SOURCE/'local_calendar_temperature_v1/release_v1.json'
    need(sha(binding)=='d11bc179eccacbd50e74fb4baa3d1a39703b9aa4c7ff232ad23de97ab4ef3d3c','Changed external inventory')
    r=read(binding);contract=read(r['contract']);pins={str(binding.resolve()):sha(binding)}
    for path in [r['contract'],r['weather']]+[str(Path(s)/'manifest.json') for s in r['stores']]:pins[path]=r['input_sha256'][path]
    for name in ['monthly_target_store.py','feature_adapter.py']:
        p=SOURCE/name;pins[str(p.resolve())]=r['source_sha256'][str(p.resolve())]
    verify(pins)
    weather=pd.read_csv(r['weather'],usecols=['timestamp','temperature_2m','dew_point_2m'],parse_dates=['timestamp'])
    weather=weather.rename(columns={'temperature_2m':'air_temperature','dew_point_2m':'dew_temperature'});weather['site_id']=0
    weather=weather[['site_id','timestamp']+WEATHER]
    catalog=pd.DataFrame(contract['stream_map']);catalog['building_id_surrogate']=np.arange(len(catalog));catalog['meter_surrogate']=catalog.load_type.map(LOADS)
    catalog.to_csv(EXT/'stream_identity_mapping.csv',index=False)
    reports=[]
    for origin in ORIGINS:
        meta,targets,access=read_prior_targets(r['stores'],contract,origin=origin,history_start='2018-07-01')
        observed,y=select_prior_labels(meta,targets,contract,origin=origin,history_start='2018-07-01')
        outer=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
        prior=project(observed,contract);future=project(outer,contract)
        need(np.array_equal(prior.original_row_id,observed.row_id) and np.array_equal(future.original_row_id,outer.row_id),'Lost source row ID')
        history_pins={**pins,**{p['path']:p['sha256'] for p in access['opened_partitions']}}
        dest=EXT/'prepared'/origin;m=save_panel(dest,prior,y,future,origin,'2018-07-01',weather,history_pins)
        write(dest/'historical_access.json',access)
        write(dest/'dataset_semantics.json',{'dataset':'CU-BEMS','physical_buildings':1,'submeters':120,
            'building_id_field':'Adapter surrogate for source stream_id, NOT a physical building ID.','meter_mapping':LOADS,
            'target':'float32(log1p(hourly mean power in kW)), only hours with60 valid minutes.','weather_clock':'Existing Bangkok source-local coordinate (UTC+7 assumed), no ASHRAE clock shift.',
            'outer_population':'Complete timestamp-stream grid; outcome availability unknown to prediction worker. Independent scoring uses valid source hours only.',
            'evaluation':'Method replication by refitting on external preorigin history; not train-on-ASHRAE/test-on-CU transfer.'})
        reports.append({k:m[k] for k in ['origin','streams','eligible_streams','outer_rows','fallback_outer_rows','observed_prior_hours','missing_prior_hours']})
        print(reports[-1],flush=True)
    write(EXT/'preparation_summary.json',{'status':'COMPLETE_FOUR_EXTERNAL_TARGET_SAFE_PANELS','origins':reports,'future_target_partitions_read':0})

if __name__=='__main__':main()
