import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent
sys.path.insert(0,str(TS));sys.path.insert(0,str(TS/'timexl_numeric_v1'))
from models import make_model
from panel import *
import torch
torch.set_num_threads(2)
P=TS/'prepared_main/2016-07-01';m=read(P/'manifest.json');cat=pd.read_parquet(P/'catalog.parquet').set_index('series_index')
y=np.load(P/'past_log.npy',mmap_mode='r');mask=np.load(P/'past_mask.npy',mmap_mode='r');exog=np.load(P/'calendar_weather.npy',mmap_mode='r')
end=m['history_hours']-HORIZON;rows=pd.read_csv(ROOT/'largest_normalized_error_windows.csv');items=[]
for r in rows.itertuples():
    i=int(r.series_index);st=int(r.start_hour);n=min(CONTEXT+HORIZON,end-st)
    x=np.zeros((CONTEXT+HORIZON,12,1),dtype=np.float32)
    x[:n,0,0]=y[i,st:st+n];x[:n,1,0]=mask[i,st:st+n]
    site=m['sites'].index(int(cat.loc[i,'site_id']));x[:n,2:,0]=exog[site,st:st+n,:]
    items.append(x)
model=make_model('TimeXLNumAdapt',steps=2)
windows={'temporal':torch.from_numpy(np.stack(items)),'temporal_cols':pd.Index(['y','available_mask']+list(EXOG))}
norm=model._normalization(windows,y_idx=0)
sc=model.scaler.x_scale[:,0,0,0].numpy();rows['multichannel_native_scale']=sc
rows['multichannel_tiny_scale']=sc<1e-4
need(np.isfinite(norm['temporal'].numpy()).all(),'Nonfinite normalized features')
rows.to_csv(ROOT/'multichannel_replay.csv',index=False)
write(ROOT/'multichannel_replay.json',dict(status='COMPLETE_NATIVE_BASEMODEL_MULTICHANNEL_REPLAY',windows=len(rows),
    tiny_scale_windows=int((sc<1e-4).sum()),minimum_scale=float(sc.min()),maximum_scale=float(sc.max()),
    same_full_shape_as_training=True,trained_model_used=False,training_performed=False,
    selector_training_end_exclusive='2016-04-30',outer_targets_read=False,final_test_read=False,
    scope='Top30 scalar-diagnostic windows; exact current BaseModel._normalization with historical10exog plus target/mask.',
    source_pins={str(p):sha(p) for p in [Path(__file__),ROOT/'summary.json',ROOT/'largest_normalized_error_windows.csv',P/'calendar_weather.npy',TS/'timexl_numeric_v1/models.py']}))
print('MULTICHANNEL_TINY_SCALE_WINDOWS',int((sc<1e-4).sum()),'OF',len(sc), 'RANGE',float(sc.min()),float(sc.max()))
