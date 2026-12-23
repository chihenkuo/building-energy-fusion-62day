import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys,tempfile,time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models import ROOT,make_model,HORIZON,CONTEXT,EXOG
from panel import RESEARCH,need,sha,write
from neuralforecast import NeuralForecast
from neuralforecast.models.timesnet import TimesBlock as AdaptedBlock

torch.set_num_threads(1)
official=RESEARCH/'reference_sources/timesnet_official_v1'
# Import by explicit file to avoid colliding with this module's models.py.
sys.path.insert(0,str(official))
import importlib.util
spec=importlib.util.spec_from_file_location('author_timesnet',official/'models/TimesNet.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
config=SimpleNamespace(seq_len=CONTEXT,pred_len=HORIZON,top_k=5,d_model=8,d_ff=8,num_kernels=6)
author=module.TimesBlock(config)
adapted=AdaptedBlock(CONTEXT,HORIZON,5,8,8,6)
adapted.load_state_dict(author.state_dict())
x=torch.randn(1,CONTEXT+HORIZON,8,requires_grad=True)
y=x.detach().clone().requires_grad_(True)
a=author(x);b=adapted(y)
torch.testing.assert_close(a,b,rtol=0,atol=0)
a.square().mean().backward();b.square().mean().backward()
torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
started=time.perf_counter();n=CONTEXT+2*HORIZON
dates=pd.date_range('2000-01-01',periods=n,freq='h')
frame=pd.DataFrame({'unique_id':'0','ds':dates,'y':2+.2*np.sin(np.arange(n)/24),'available_mask':1.})
frame.loc[frame.index%23==0,'y']=0.
frame.loc[frame.index%31==0,['y','available_mask']]=0.
for j,c in enumerate(EXOG):frame[c]=np.sin(np.arange(n)/(24+j))
future=pd.DataFrame({'unique_id':'0','ds':pd.date_range(dates[-1]+pd.Timedelta(hours=1),periods=HORIZON,freq='h')})
for c in EXOG:future[c]=0.
model=make_model('TimesNet',steps=2)
model.trainer_kwargs['accelerator']='cpu';model.windows_batch_size=1;model.inference_windows_batch_size=1
nf=NeuralForecast(models=[model],freq='h');nf.fit(df=frame,val_size=HORIZON)
p=nf.predict(df=frame,futr_df=future)
need(len(p)==HORIZON and np.isfinite(p.TimesNet).all(),'Invalid full horizon')
with tempfile.TemporaryDirectory() as folder:
    nf.save(path=folder,overwrite=True,save_dataset=False)
    loaded=NeuralForecast.load(path=folder)
    for m in loaded.models:m.trainer_kwargs['accelerator']='cpu'
    again=loaded.predict(df=frame,futr_df=future)
    np.testing.assert_allclose(p.TimesNet,again.TimesNet,rtol=1e-6,atol=1e-6)
    changed=future.copy()
    for c in EXOG:changed[c]=10000.
    no_future=loaded.predict(df=frame,futr_df=changed)
    np.testing.assert_array_equal(again.TimesNet,no_future.TimesNet)
write(ROOT/'timesnet_checks_v1.json',{'status':'PASS_TIMESNET_AUTHOR_BLOCK_AND_FULL_HORIZON_CHECKPOINT',
    'core_block_forward_and_input_gradient_exact':True,'full_model_author_equivalence_claim':False,
    'context':CONTEXT,'horizon':HORIZON,'steps':2,'synthetic_series':1,'GPU_used':False,
    'project_accuracy_tested':False,'windows_batch_size_for_CPU_check':1,
    'parameters':sum(p.numel() for p in nf.models[0].parameters()),'seconds':time.perf_counter()-started,
    'future_exogenous_perturbation_invariant':True,
    'implementation':'NeuralForecast 3.3 TimesNet; author-equivalent TimesBlock, package embedding and masked outer normalization',
    'source_pins':{str(p.resolve()):sha(p) for p in [Path(__file__),ROOT/'models.py',official/'models/TimesNet.py',official/'layers/Conv_Blocks.py',official/'layers/Embed.py']}})
print('PASS_TIMESNET_FULL_HORIZON',flush=True)
