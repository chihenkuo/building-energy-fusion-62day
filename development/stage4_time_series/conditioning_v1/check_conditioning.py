import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys, tempfile, copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
from sequence_models_v2 import make_model
from conditioning import configure, ARMS
from neuralforecast import NeuralForecast
import torch

torch.set_num_threads(1)
checks=[]
cols=pd.Index(['y','available_mask'])
for arm in ARMS:
    model=configure(make_model('DLinear',steps=2,horizon=24,context=48),arm)
    x=torch.ones((1,72,2,1));x[:,:,0]=5.;x[:,0,0]=0.;x[:,0,1]=0.;x[:,1,0]=5.00001
    a=model._normalization({'temporal':x.clone(),'temporal_cols':cols},0)
    scale=model.scaler.x_scale.clone()
    parsed=model._parse_windows({'y_idx':0},a)
    changed=x.clone();changed[:,48:,0]=1e6
    b=model._normalization({'temporal':changed,'temporal_cols':cols},0)
    torch.testing.assert_close(a['temporal'][:,:48],b['temporal'][:,:48])
    if 'target_floor' in arm: need(float(scale[0,0,0,0])>=.099999,'Target floor failed')
    if 'mask_fill' in arm: need(float(parsed[0][0,0,0])==0.,'Missing input not centered')
    cloned=copy.deepcopy(model)
    torch.testing.assert_close(cloned._parse_windows({'y_idx':0},a)[0],parsed[0])
    # A real measured zero must remain available and must not be replaced by its mean.
    zero=x.clone();zero[:,0,1]=1.
    z=model._normalization({'temporal':zero,'temporal_cols':cols},0)
    zp=model._parse_windows({'y_idx':0},z)
    need(float(zp[1][0,0,0])==1. and float(zp[0][0,0,0])<0.,'Observed zero was erased')
    checks.append(arm+': prior-only statistics, true-zero preservation, mask/floor contract, deepcopy')

times=pd.date_range('2016-01-01',periods=144,freq='h')
frame=pd.concat([pd.DataFrame({'unique_id':str(i),'ds':times,'y':2+i+np.sin(np.arange(144)/24),'available_mask':1.}) for i in range(2)],ignore_index=True)
frame.loc[frame.index%19==0,['y','available_mask']]=0.
for j,c in enumerate(EXOG): frame[c]=np.sin(np.arange(len(frame))/(24+j))
future=pd.concat([pd.DataFrame({'unique_id':str(i),'ds':pd.date_range(times[-1]+pd.Timedelta(hours=1),periods=24,freq='h')}) for i in range(2)],ignore_index=True)
for c in EXOG: future[c]=0.
for family in ['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']:
    model=configure(make_model(family,steps=2,selection=False,horizon=24,context=48),'mask_fill_target_floor')
    model.trainer_kwargs['accelerator']='cpu'
    nf=NeuralForecast(models=[model],freq='h')
    nf.fit(df=frame,val_size=0)
    kw={'df':frame,'futr_df':future if family not in ['DLinear','PatchTST'] else None}
    pred=nf.predict(**kw)
    with tempfile.TemporaryDirectory() as td:
        nf.save(path=td,overwrite=True,save_dataset=False)
        restored=NeuralForecast.load(path=td)
        for m in restored.models: configure(m,'mask_fill_target_floor');m.trainer_kwargs['accelerator']='cpu'
        again=restored.predict(**kw)
        np.testing.assert_allclose(pred[family],again[family],rtol=1e-6,atol=1e-6)
    checks.append(family+': synthetic CPU training and recipe-restored checkpoint predictions agree')
    print('PASS',family,flush=True)
write(Path(__file__).parent/'checks_v1.json',{'status':'PASS_CONDITIONING_CONTRACT_AND_CHECKPOINT_RECIPE','checks':checks,'project_training':False,'GPU_used':False,'scope':'Synthetic24h tests; no claim of project accuracy or full-horizon convergence.'})
