import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1')
import tempfile
import torch
from panel import *
from sequence_models import foundation_predict

torch.set_num_threads(2)
start=pd.Timestamp('2016-01-01');origin=start+pd.Timedelta(hours=CONTEXT)
past=pd.date_range(start,periods=CONTEXT,freq='h');future=pd.date_range(origin,periods=HORIZON,freq='h')
prior=pd.DataFrame({'original_row_id':np.arange(CONTEXT),'building_id':0,'meter':0,'site_id':0,'timestamp':past})[META]
y=(2+np.sin(np.arange(CONTEXT)/24)).astype('float32');y[0]=0
prior=prior.drop(index=[10,11]);y=np.delete(y,[10,11])
outer=pd.DataFrame({'original_row_id':10000+np.arange(HORIZON),'building_id':0,'meter':0,'site_id':0,'timestamp':future})[META]
weather=pd.DataFrame({'site_id':0,'timestamp':pd.date_range(start,periods=CONTEXT+HORIZON,freq='h'),'air_temperature':25.,'dew_temperature':20.})
checks=[]
with tempfile.TemporaryDirectory() as td:
    root=Path(td)/'panel';save_panel(root,prior,y,outer,origin,start,weather,{})
    for family in ['Chronos2','TimesFM3']:
        out=Path(td)/family;out.mkdir();p,details=foundation_predict(family,root,0,out)
        need(len(p)==HORIZON and np.isfinite(p.prediction_log).all(),'Invalid foundation forecast')
        need(p.ds.min()==origin and p.ds.max()==future[-1],'Wrong foundation prediction time range')
        checks.append({'family':family,'status':'PASS_SYNTHETIC_1488_HOUR_GPU_FORECAST','details':details})
        print('PASS',family,flush=True);torch.cuda.empty_cache()
write(HERE/'foundation_backend_checks_v1.json',{'status':'PASS_BOTH_FOUNDATION_BACKENDS','checks':checks,'real_project_accuracy_not_tested':True})
