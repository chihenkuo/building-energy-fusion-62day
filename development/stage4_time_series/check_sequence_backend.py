import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']='0'
import tempfile
import torch
import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MSE
from panel import *
from sequence_models import make_model,fit_eligible_frame

def main():
    torch.set_num_threads(2);need(torch.cuda.is_available(),'CUDA required')
    model=make_model('DLinear',steps=2,horizon=24,context=48)
    cols=pd.Index(['y','available_mask']);data=torch.arange(240,dtype=torch.float32).view(1,1,240).repeat(1,2,1);data[:,1]=1
    batch={'temporal':data,'temporal_cols':cols,'y_idx':0}
    model.val_size=24
    windows,*_=model._create_windows(batch,'train')
    need(windows[:, :,0].max()<216,'Training windows include validation targets')
    x={'temporal':windows[:2].clone(),'temporal_cols':cols}
    a=model._normalization(x,0)['temporal'].clone()
    x={'temporal':windows[:2].clone(),'temporal_cols':cols};x['temporal'][:,-24:,0]=1e6
    b=model._normalization(x,0)['temporal'];torch.testing.assert_close(a[:,:48,0],b[:,:48,0])
    loss=MSE();truth=torch.tensor([[1.,9999.]]);pred=torch.tensor([[2.,-9999.]]);mask=torch.tensor([[1.,0.]])
    need(float(loss(y=truth,y_hat=pred,mask=mask))==1.,'Missing labels contribute to loss')
    checks=['Training windows exclude validation labels','Changing future labels leaves input normalization unchanged','Masked missing labels do not enter squared loss']
    rng=np.random.default_rng(20261009);times=pd.date_range('2016-01-01',periods=240,freq='h');frames=[]
    for uid in ['a','b']:
        f=pd.DataFrame({'unique_id':uid,'ds':times,'y':2+np.sin(np.arange(240)/24)+rng.normal(0,.01,240),'available_mask':1.})
        for j,c in enumerate(EXOG):f[c]=np.sin(np.arange(240)/(j+1+24))
        frames.append(f)
    frame=pd.concat(frames,ignore_index=True);future=pd.concat([pd.DataFrame({'unique_id':u,'ds':pd.date_range(times[-1]+pd.Timedelta(hours=1),periods=24,freq='h')}) for u in ['a','b']],ignore_index=True)
    for c in EXOG:future[c]=0.
    usable,ids=fit_eligible_frame(frame,24,horizon=24,context=48);need(len(ids)==2,'Incorrect training eligibility')
    for family in ['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']:
        keep=['unique_id','ds','y','available_mask']+(EXOG if family not in ['DLinear','PatchTST'] else [])
        nf=NeuralForecast(models=[make_model(family,steps=2,horizon=24,context=48)],freq='h')
        nf.fit(df=frame[keep],val_size=24)
        kw={'df':frame[keep],'futr_df':future if len(keep)>4 else None}
        p=nf.predict(**kw);need(len(p)==48 and np.isfinite(p[family]).all(),'Invalid synthetic prediction')
        with tempfile.TemporaryDirectory() as td:
            nf.save(path=td,overwrite=True,save_dataset=False)
            restored=NeuralForecast.load(path=td);q=restored.predict(**kw)
            np.testing.assert_allclose(p[family],q[family],atol=1e-6,rtol=1e-6)
        checks.append(f'{family}: CUDA training, direct horizon, save/load prediction agreement')
        print('PASS',family,flush=True)
    write(HERE/'backend_checks_v1.json',{'status':'PASS_SEQUENCE_BACKEND_AND_TARGET_BOUNDARY_CHECKS','checks':checks,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'scope':'Synthetic small-horizon checks; full1488hour project jobs not implied.'})

if __name__=='__main__':main()
