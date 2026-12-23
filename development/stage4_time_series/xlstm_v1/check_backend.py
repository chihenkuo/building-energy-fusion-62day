"""Full production horizon on synthetic data; no project outcomes or GPU usage."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import tempfile,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model import make_model,FAMILY,ROOT,CONTEXT,HORIZON,EXOG
from panel import write,sha,need
from neuralforecast import NeuralForecast

torch.set_num_threads(1)
t=time.perf_counter()
n=CONTEXT+2*HORIZON
dates=pd.date_range('2000-01-01',periods=n,freq='h')
frame=pd.concat([pd.DataFrame({'unique_id':str(i),'ds':dates,
    'y':2+i+.2*np.sin(np.arange(n)/24),'available_mask':1.}) for i in range(2)],ignore_index=True)
frame.loc[frame.index%23==0,'y']=0. # measured zeros
frame.loc[frame.index%31==0,['y','available_mask']]=0. # unavailable inputs
for j,c in enumerate(EXOG):frame[c]=np.sin(np.arange(len(frame))/(24+j))
future=pd.concat([pd.DataFrame({'unique_id':str(i),'ds':pd.date_range(dates[-1]+pd.Timedelta(hours=1),periods=HORIZON,freq='h')}) for i in range(2)],ignore_index=True)
for c in EXOG:future[c]=0.
model=make_model(steps=2,selection=True)
model.trainer_kwargs['accelerator']='cpu'
model.windows_batch_size=2;model.inference_windows_batch_size=2
nf=NeuralForecast(models=[model],freq='h');nf.fit(df=frame,val_size=HORIZON)
p=nf.predict(df=frame,futr_df=future)
need(len(p)==2*HORIZON and np.isfinite(p[FAMILY]).all(),'Wrong finite horizon')
with tempfile.TemporaryDirectory() as folder:
    nf.save(path=folder,overwrite=True,save_dataset=False)
    restored=NeuralForecast.load(path=folder)
    for m in restored.models:m.trainer_kwargs['accelerator']='cpu'
    again=restored.predict(df=frame,futr_df=future)
    pd.testing.assert_frame_equal(p[['unique_id','ds']],again[['unique_id','ds']])
    np.testing.assert_allclose(p[FAMILY],again[FAMILY],rtol=1e-6,atol=1e-6)
write(ROOT/'backend_checks_v1.json',{'status':'PASS_OFFICIAL_MLSTM_FULL_HORIZON_TRAIN_VALIDATE_SAVE_RELOAD',
    'context':CONTEXT,'horizon':HORIZON,'synthetic_series':2,'optimization_steps':2,
    'parameters':sum(v.numel() for v in nf.models[0].parameters()),'seconds':time.perf_counter()-t,
    'checkpoint_max_abs_difference':float(np.max(np.abs(p[FAMILY]-again[FAMILY]))),
    'GPU_used':False,'project_accuracy_tested':False,'windows_batch_size_for_CPU_check':2,
    'source_pins':{str(q.resolve()):sha(q) for q in [Path(__file__),ROOT/'model.py']}})
print('PASS_FULL_HORIZON_MLSTM',flush=True)
