"""Synthetic CPU check of official full-horizon Chronos2.fit; not a pretrained-model result."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1')
import sys,tempfile,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2.config import Chronos2CoreConfig
from chronos.chronos2.model import Chronos2Model
from chronos.chronos2.dataset import Chronos2Dataset,DatasetMode
from transformers import TrainerCallback

torch.set_num_threads(1);torch.manual_seed(20261009);np.random.seed(20261009)
cfg=read(HERE/'weights/chronos2/config.json');cfg.update(d_model=32,d_kv=8,d_ff=64,num_heads=4,num_layers=1,dropout_rate=0.)
cfg['chronos_config']['context_length']=CONTEXT
model=Chronos2Model(Chronos2CoreConfig(**cfg));pipe=Chronos2Pipeline(model=model)
N=CONTEXT+2*HORIZON;t=np.arange(N,dtype='float32')
full={'target':2+np.sin(t/24),'past_covariates':{'calendar':np.sin(t/24),'weather':np.cos(t/72)},'future_covariates':{'calendar':None,'weather':None}}
full['target'][10]=np.nan;full['target'][20]=0.
train={'target':full['target'][:-HORIZON].copy(),'past_covariates':{k:v[:-HORIZON].copy() for k,v in full['past_covariates'].items()},'future_covariates':{'calendar':None,'weather':None}}
td=Chronos2Dataset([train],context_length=CONTEXT,prediction_length=HORIZON,batch_size=3,output_patch_size=16,min_past=CONTEXT,mode=DatasetMode.TRAIN)
vd=Chronos2Dataset([full],context_length=CONTEXT,prediction_length=HORIZON,batch_size=3,output_patch_size=16,mode=DatasetMode.VALIDATION)
context,labels,covs,n=td._construct_slice(0)
np.testing.assert_allclose(labels[0].numpy(),train['target'][CONTEXT:],equal_nan=True)
need(torch.isnan(covs[0]).all() and torch.isnan(labels[1:]).all(),'Targets exposed as future covariates or covariates used as targets')
need(torch.isnan(context[0,10]) and context[0,20]==0.,'Missing or true zero semantics lost')
changed=copy.deepcopy(full);changed['target'][-HORIZON:]=9999.
vd2=Chronos2Dataset([changed],context_length=CONTEXT,prediction_length=HORIZON,batch_size=3,output_patch_size=16,mode=DatasetMode.VALIDATION)
c1,y1,w1,_=vd._construct_slice(0);c2,y2,w2,_=vd2._construct_slice(0)
torch.testing.assert_close(c1,c2,equal_nan=True);torch.testing.assert_close(w1,w2,equal_nan=True)
records=[]
class Capture(TrainerCallback):
    def on_log(self,args,state,control,logs=None,**kw):records.append({'step':int(state.global_step),**(logs or {})})
before={k:v.detach().clone() for k,v in model.state_dict().items()}
with tempfile.TemporaryDirectory() as td:
    trained=pipe.fit([train],prediction_length=HORIZON,validation_inputs=[full],context_length=CONTEXT,min_past=CONTEXT,
         finetune_mode='full',num_steps=2,batch_size=3,learning_rate=1e-4,output_dir=td,callbacks=[Capture()],
         eval_steps=1,save_steps=1,logging_steps=1,disable_tqdm=True,optim='adamw_torch',bf16=False,tf32=False,fp16=False,
         seed=20261009,data_seed=20261009)
    need(all(torch.equal(before[k],v) for k,v in model.state_dict().items()),'Native fit mutated original base model')
    need(any(not torch.equal(before[k],v) for k,v in trained.model.state_dict().items()),'No weights changed')
    inputs=[{'target':full['target'][-CONTEXT:],'past_covariates':{k:v[-CONTEXT:] for k,v in full['past_covariates'].items()},
             'future_covariates':{k:np.zeros(HORIZON,dtype='float32') for k in full['past_covariates']}}]
    _,p=trained.predict_quantiles(inputs,prediction_length=HORIZON,quantile_levels=[.5],context_length=CONTEXT,batch_size=3)
    restored=Chronos2Pipeline.from_pretrained(str(Path(td)/'finetuned-ckpt'),device_map='cpu',local_files_only=True)
    _,q=restored.predict_quantiles(inputs,prediction_length=HORIZON,quantile_levels=[.5],context_length=CONTEXT,batch_size=3)
    np.testing.assert_allclose(p[0].numpy(),q[0].numpy(),rtol=1e-6,atol=1e-6)
    need(p[0].numel()==HORIZON and torch.isfinite(p[0]).all(),'Wrong output horizon')
    config_path=Path(td)/'finetuned-ckpt/config.json';need(read(config_path)['chronos_config']['max_output_patches']>=93,'Trained1488h horizon not persisted')
write(Path(__file__).parent/'native_full_checks_v1.json',{'status':'PASS_SYNTHETIC_CHRONOS2_NATIVE_FULL1488H_FINETUNE','records':records,
    'checks':['Prior training labels and validation context separated','Future target channel always masked in covariates','Observed zero and NaN preserved','Base weights unchanged; fitted-copy weights changed','Full1488h forecast/checkpoint reload agree','Expanded output horizon persisted'],
    'GPU_used':False,'project_data_read':False,'pretrained_weights_used':False,'architecture':'Tiny randomly initialized one-layer Chronos2 for integration checks only',
    'project_finetuning_completed':False,'lora_validated':False})
print('PASS_SYNTHETIC_CHRONOS2_NATIVE_FULL1488H_FINETUNE',flush=True)
