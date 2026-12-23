import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys,time,tempfile,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models import ROOT,FAMILIES,make_model,HORIZON,CONTEXT,EXOG
from panel import need,write,sha
from neuralforecast import NeuralForecast
torch.set_num_threads(1)
n=CONTEXT+2*HORIZON
dates=pd.date_range('2000-01-01',periods=n,freq='h')
frame=pd.DataFrame({'unique_id':'0','ds':dates,'y':2+.2*np.sin(np.arange(n)/24),'available_mask':1.})
frame.loc[frame.index%23==0,'y']=0.
frame.loc[frame.index%31==0,['y','available_mask']]=0.
for j,c in enumerate(EXOG):frame[c]=np.sin(np.arange(n)/(24+j))
future=pd.DataFrame({'unique_id':'0','ds':pd.date_range(dates[-1]+pd.Timedelta(hours=1),periods=HORIZON,freq='h')})
for c in EXOG:future[c]=0.
rows=[]
for family in FAMILIES:
    print('CHECKING',family,flush=True);started=time.perf_counter()
    model=make_model(family,steps=2)
    model.trainer_kwargs['accelerator']='cpu';model.windows_batch_size=2;model.inference_windows_batch_size=2
    if family!='ConvTimeNet':
        model.eval()
        x=torch.randn(2,CONTEXT,10);y=torch.randn(2,CONTEXT,1)
        out=model({'insample_y':y,'hist_exog':x})
        direct=model.network(torch.cat([x,y],dim=-1)).unsqueeze(-1)
        torch.testing.assert_close(out,direct,rtol=0,atol=0)
        out.square().mean().backward()
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        need(gradients and all(bool(torch.isfinite(g).all()) for g in gradients),'Invalid parameter gradient')
        with torch.no_grad():
            changed_x=model({'insample_y':y,'hist_exog':x+torch.randn_like(x)})
            changed_y=model({'insample_y':y+torch.randn_like(y),'hist_exog':x})
        need(not torch.equal(out,changed_x),'Historical variables disconnected')
        need(not torch.equal(out,changed_y),'Energy disconnected')
    if family=='TimeMAE_SSL':
        from pretrain import pretrain
        clean=frame.loc[frame.ds<dates[-HORIZON]].copy();clean['available_mask']=1.
        pretrain(model,clean,dates[-HORIZON],None,steps=2,device='cpu')
    nf=NeuralForecast(models=[model],freq='h');nf.fit(df=frame,val_size=HORIZON)
    p=nf.predict(df=frame,futr_df=future)
    need(len(p)==HORIZON and np.isfinite(p[family]).all(),'Invalid full horizon')
    with tempfile.TemporaryDirectory() as folder:
        nf.save(path=folder,overwrite=True,save_dataset=False)
        loaded=NeuralForecast.load(path=folder)
        for m in loaded.models:m.trainer_kwargs['accelerator']='cpu'
        again=loaded.predict(df=frame,futr_df=future)
        np.testing.assert_allclose(p[family],again[family],rtol=1e-6,atol=1e-6)
        changed=future.copy()
        for c in EXOG:changed[c]=10000.
        perturbed=loaded.predict(df=frame,futr_df=changed)
        invariant=np.array_equal(again[family].to_numpy(),perturbed[family].to_numpy())
        need(invariant,'Wrong future covariate contract')
    row={'family':family,'status':'PASS','full_horizon':HORIZON,'context':CONTEXT,
        'CPU_synthetic_training_steps':2,'checkpoint_reload_verified':True,
        'future_exogenous_perturbation_invariant':invariant,
        'parameters':sum(p.numel() for p in nf.models[0].parameters()),'seconds':time.perf_counter()-started,
        'project_data_used':False,'GPU_tested':False}
    rows.append(row);print(json.dumps(row),flush=True)
write(ROOT/'backend_checks_v1.json',{'status':'PASS_FOUR_ARMS_FULL_HORIZON_TRAIN_SAVE_RELOAD',
    'results':rows,'scope':'Synthetic implementation checks; no energy-dataset accuracy or convergence evidence.',
    'source_pins':{str(p):sha(p) for p in [ROOT/'models.py',Path(__file__),ROOT/'vendor_provenance.json']}})
