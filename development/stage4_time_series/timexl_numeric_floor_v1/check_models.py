import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import tempfile,time
import numpy as np
import pandas as pd
from models import *
from panel import write
from neuralforecast import NeuralForecast
torch.set_num_threads(2);rows=[]
n=CONTEXT+2*HORIZON;dates=pd.date_range('2000-01-01',periods=n,freq='h')
frame=pd.DataFrame({'unique_id':'0','ds':dates,'y':2+.2*np.sin(np.arange(n)/24),'available_mask':1.})
frame.loc[frame.index%31==0,['y','available_mask']]=0.
for j,c in enumerate(EXOG):frame[c]=np.sin(np.arange(n)/(24+j))
future=pd.DataFrame({'unique_id':'0','ds':pd.date_range(dates[-1]+pd.Timedelta(hours=1),periods=HORIZON,freq='h')})
for c in EXOG:future[c]=0.
for family in FAMILIES:
    started=time.perf_counter();print('CHECKING',family,flush=True)
    torch.manual_seed(20261009);m=make_model(family,steps=2)
    m.windows_batch_size=2;m.inference_windows_batch_size=2;m.eval()
    need(isinstance(m.scaler,TargetFloorNorm),'Missing constructor floor')
    x=torch.randn(2,CONTEXT,10);y=torch.randn(2,CONTEXT,1);inputs=torch.cat([x,y],dim=-1)
    # Check exact reuse of the author's numerical convolution.
    original=author.cnn_pro_mm(11,256,2,1,32,64,[4,8],[12],.05,20,10,'cpu')
    original.convs_ts.load_state_dict(m.network.convs_ts.state_dict())
    for left,right in zip(original.convolution_ts(inputs),m.network.convolution_ts(inputs)):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    p=m({'insample_y':y,'hist_exog':x});need(p.shape==(2,HORIZON,1),'Horizon mismatch')
    p.square().mean().backward()
    for name,param in m.named_parameters():
        need(param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0,'Disconnected parameter '+name)
    with torch.no_grad():
        need(not torch.equal(p,m({'insample_y':y+torch.randn_like(y),'hist_exog':x})),'Energy disconnected')
        need(not torch.equal(p,m({'insample_y':y,'hist_exog':x+torch.randn_like(x)})),'Covariates disconnected')
    if family=='TimeXLNumAdapt':
        z=m.network.convolution_ts(inputs)[0];pro=m.network.prototypes[0]
        d=((z[:,:,None,:]-pro[None,None,:,:])**2).sum(-1)
        direct=F.softmax(-d,dim=-1)@pro
        expected=F.adaptive_avg_pool1d(direct.transpose(1,2),24).flatten(1)
        torch.testing.assert_close(m.network.representations(inputs)[:,:768],expected,rtol=2e-5,atol=2e-6)
    nf=NeuralForecast(models=[m],freq='h');nf.fit(df=frame,val_size=HORIZON)
    forecast=nf.predict(df=frame,futr_df=future);need(len(forecast)==HORIZON and np.isfinite(forecast[family]).all(),'Invalid forecasts')
    with tempfile.TemporaryDirectory() as folder:
        nf.save(path=folder,overwrite=True,save_dataset=False);loaded=NeuralForecast.load(path=folder)
        need(isinstance(loaded.models[0].scaler,TargetFloorNorm),'Floor missing after checkpoint reload')
        again=loaded.predict(df=frame,futr_df=future)
        np.testing.assert_allclose(forecast[family],again[family],rtol=1e-6,atol=1e-6)
        altered=future.copy()
        for c in EXOG:altered[c]=10000.
        pp=loaded.predict(df=frame,futr_df=altered);np.testing.assert_array_equal(again[family],pp[family])
    rows.append(dict(family=family,synthetic_steps=2,context=CONTEXT,horizon=HORIZON,parameters=sum(p.numel() for p in m.parameters()),
        author_convolution_exact=True,all_parameter_gradients_nonzero=True,future_covariates_ignored=True,checkpoint_reload_verified=True,
        seconds=time.perf_counter()-started))
write(ROOT/'backend_checks.json',dict(status='PASS_TWO_NUMERIC_COMPONENTS_FULL_HORIZON_TRAIN_RELOAD',results=rows,
    project_data_used=False,GPU_used=False,full_TimeXL_reproduction=False,
    source_pins={str(p):sha(p) for p in [ROOT/'models.py',Path(__file__),AUTHOR]}))
print('PASS_TWO_NUMERIC_COMPONENTS_FULL_HORIZON_TRAIN_RELOAD',flush=True)
