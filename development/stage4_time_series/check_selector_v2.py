import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='0'
import tempfile
import torch
from panel import *
from sequence_models_v2 import train_predict

torch.set_num_threads(2)
times=pd.date_range('2016-01-01',periods=CONTEXT+2*HORIZON,freq='h')
frame=pd.concat([pd.DataFrame({'unique_id':str(i),'ds':times,'y':(2+i+np.sin(np.arange(len(times))/24)).astype('float32'),'available_mask':1.}) for i in range(2)],ignore_index=True)
future=pd.concat([pd.DataFrame({'unique_id':str(i),'ds':pd.date_range(times[-1]+pd.Timedelta(hours=1),periods=HORIZON,freq='h')}) for i in range(2)],ignore_index=True)
out=HERE/'checks_selector_v2';out.mkdir(exist_ok=False)
p,details=train_predict('DLinear',frame,future,out)
need(len(p)==2*HORIZON and np.isfinite(p.prediction_log).all(),'Incorrect full-horizon output')
choice=read(out/'selected_steps.json');curves=[json.loads(x) for x in (out/'selection_curve.jsonl').read_text().splitlines()]
valid=[x for x in curves if x['phase']=='validation'];best=min(valid,key=lambda x:x['ptl/val_loss'])
need(choice['steps']==best['step'] and choice['selection_final_step']>=choice['steps'],'Selection not tied to persisted curve')
write(HERE/'selector_checks_v2.json',{'status':'PASS_FULL1488_HOUR_SELECTOR_REFIT_AND_SAVE','selected_steps':choice['steps'],'details':details,'project_data_read':False})
print('PASS full1488hour selection/refit/save',flush=True)
