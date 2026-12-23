import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
c=read(ROOT/'preparation_completion_v1.json');need(len(c['cases'])==14,'Incomplete preparation')
rows=[]
for case in c['cases']:
    p=Path(case['panel']);m=read(p/'manifest.json');verify(m['artifact_pins'])
    parent=HERE/('prepared_main' if case['dataset']=='main' else 'external_v1/prepared')/case['outer_origin']
    t=m['history_hours'];h=m['horizon_hours']
    for name in ['past_log','past_mask','past_row_ids']:
        a=np.load(p/(name+'.npy'),mmap_mode='r');b=np.load(parent/(name+'.npy'),mmap_mode='r')
        np.testing.assert_array_equal(a,b[:,:t])
    y=np.load(p/'past_log.npy',mmap_mode='r');mask=np.load(p/'past_mask.npy',mmap_mode='r')
    x=np.load(p/'calendar_weather.npy',mmap_mode='r');px=np.load(parent/'calendar_weather.npy',mmap_mode='r');np.testing.assert_array_equal(x,px[:,:t+h])
    catalog=pd.read_parquet(p/'catalog.parquet');future=pd.read_parquet(p/'future_mapping.parquet')
    np.testing.assert_array_equal(catalog.observed_hours_in_last28days,mask[:,-672:].sum(1))
    need(len(future)==len(catalog)*1488 and future.original_row_id.is_unique,'Incomplete future grid')
    need(future.groupby('series_index').size().eq(1488).all(),'Outcome-dependent grid')
    need(future.timestamp.min()==pd.Timestamp(case['inner_origin']) and future.timestamp.max()+pd.Timedelta(hours=1)==pd.Timestamp(case['inner_end_exclusive']),'Wrong calibration timestamps')
    need(future.timestamp.max()<pd.Timestamp(case['outer_origin']),'Calibration labels cross outer origin')
    need(not any('calibration_targets' in path for path in m['artifact_pins']),'Outcomes exposed to worker manifest')
    private=np.load(case['private_calibration_targets']);outery=np.load(parent/'past_log.npy',mmap_mode='r');outermask=np.load(parent/'past_mask.npy',mmap_mode='r')
    np.testing.assert_array_equal(private['target_log'],outery[:,t:t+h]);np.testing.assert_array_equal(private['observed_mask'],outermask[:,t:t+h])
    rows.append({'dataset':case['dataset'],'outer_origin':case['outer_origin'],'inner_origin':case['inner_origin'],'rows':len(future),'observed_calibration_rows':int(private['observed_mask'].sum())})
    print('CHECKED',case['dataset'],case['outer_origin'],case['offset_days'],flush=True)
write(ROOT/'preparation_independent_checks.json',{'status':'PASS14_ACTUAL_PREFIX_MASK_GRID_EXOG_AND_LABEL_BOUNDARIES','cases':rows,
  'preparation_completion_sha256':sha(ROOT/'preparation_completion_v1.json'),'expert_fits_executed':0,'gate_fits_executed':0,'outer_targets_read':False})
