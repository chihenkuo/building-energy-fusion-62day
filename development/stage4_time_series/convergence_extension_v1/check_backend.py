import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import tempfile,sys
from pathlib import Path
import torch
import backend
from backend import *
from neuralforecast import NeuralForecast
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)
# Exercise >200-step selection with full production context and horizon.
# Test-only small batches and slow LR make continuing improvement likely.
def cpu_factory(family, *, steps=250, selection=True, **kw):
    m=backend.original_factory(family,steps=steps,selection=False,**kw)
    m.trainer_kwargs['accelerator']='cpu';m.windows_batch_size=2;m.inference_windows_batch_size=2
    m.learning_rate=.00001
    return m
backend.make_model=cpu_factory
n=CONTEXT+2*HORIZON;dates=pd.date_range('2000-01-01',periods=n,freq='h')
frame=pd.DataFrame({'unique_id':'0','ds':dates,'y':(3+np.sin(np.arange(n)/24)).astype('float32'),'available_mask':1.})
future=pd.DataFrame({'unique_id':'0','ds':pd.date_range(dates[-1]+pd.Timedelta(hours=1),periods=HORIZON,freq='h')})
out=ROOT/'synthetic_check_v1';out.mkdir(exist_ok=False)
p,details=backend.train_predict('DLinear',frame,future,out)
choice=read(out/'selected_steps.json')
need(choice['selection_final_step']==250 and choice['steps']>200,'Did not exercise extended selector')
need(len(p)==HORIZON and np.isfinite(p.prediction_log).all(),'Invalid horizon')
restored=NeuralForecast.load(path=str(out/'model'))
for m in restored.models:m.trainer_kwargs['accelerator']='cpu'
again=restored.predict(df=frame)
np.testing.assert_allclose(p.prediction_log,again.DLinear,rtol=1e-6,atol=1e-6)
write(ROOT/'backend_checks_v1.json',{'status':'PASS_BEYOND200_FULL_HORIZON_SELECTOR_REFIT_RELOAD',
    'selected_steps':choice['steps'],'selection_final_step':choice['selection_final_step'],
    'horizon':HORIZON,'context':CONTEXT,'GPU_used':False,'project_data_used':False,
    'test_only_overrides':'CPU,250step cap,no early stop,LR1e-5,2windows; production remains1000step cap,original LR/early stopping/batches',
    'source_pins':{str(q.resolve()):sha(q) for q in [Path(__file__),ROOT/'backend.py',ROOT/'build_backend.py']}})
print('PASS_EXTENDED_SELECTION',choice['steps'],flush=True)
