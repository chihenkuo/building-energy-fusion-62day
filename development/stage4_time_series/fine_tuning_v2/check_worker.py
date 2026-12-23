"""Execute repaired fitted_pipeline on a tiny CPU model with explicit test seams."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import sys,json,tempfile,hashlib
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2.config import Chronos2CoreConfig
from chronos.chronos2.model import Chronos2Model
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import finetune_job as w
torch.set_num_threads(1);torch.manual_seed(20261009)
cfg=json.loads((H.parent/'weights/chronos2/config.json').read_text())
cfg.update(d_model=32,d_kv=8,d_ff=64,num_heads=4,num_layers=1,dropout_rate=.1)
base=Chronos2Pipeline(Chronos2Model(Chronos2CoreConfig(**cfg)))
real_load=Chronos2Pipeline.from_pretrained;real_fit=Chronos2Pipeline.fit
calls=[];requests=[]
def load(path,**kw):
    calls.append(str(path))
    if len(calls)==1:return base
    return real_load(path,device_map='cpu',local_files_only=True)
def fit(self,inputs,**kw):
    requests.append({k:kw[k] for k in ['num_steps','learning_rate','seed','data_seed','bf16','fp16','tf32','prediction_length','context_length','min_past','batch_size']})
    kw.update(num_steps=min(2,kw['num_steps']),batch_size=1,logging_steps=1)
    if 'validation_inputs' in kw:kw.update(eval_steps=1,save_steps=1)
    return real_fit(self,inputs,**kw)
Chronos2Pipeline.from_pretrained=load;Chronos2Pipeline.fit=fit
values=(2+np.sin(np.arange(4500)*.02)).astype('float32')
w.training_inputs=lambda panel,meter,role:([{'target':values}],{'series_ids':[0],'test_only_role':role})
w.inference_batches=lambda panel,meter:iter([(pd.DataFrame({'series_index':[0]}),[{'target':values[-672:]}])])
try:
    with tempfile.TemporaryDirectory() as temp:
        model,details=w.fitted_pipeline('full_finetune',Path(temp),0,Path(temp))
        assert not model.model.training
        assert len(requests)==2 and requests[0]['num_steps']==200
        assert requests[1]['num_steps']==details['selected_steps']<=2
        for req in requests:
            assert req['learning_rate']==1e-6 and req['seed']==req['data_seed']==20261009
            assert req['batch_size']==22 and req['prediction_length']==1488 and req['context_length']==req['min_past']==672
            assert not any(req[k] for k in ['bf16','fp16','tf32'])
        assert details['checkpoint_reload_verified_stream_ids']==[0]
finally:
    Chronos2Pipeline.from_pretrained=real_load;Chronos2Pipeline.fit=real_fit
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((H/'worker_patch_manifest.json').read_text())
assert sha(Path(manifest['source']))==manifest['source_sha256'] and sha(Path(manifest['output']))==manifest['output_sha256']
result=dict(status='PASS_REPAIRED_WORKER_SELECTOR_REFIT_EVAL_RELOAD_ON_TINY_CPU_MODEL',dropout_rate=.1,worker_fit_requests=requests,selected_steps=details['selected_steps'],reload_assertion_executed=True,rtol=1e-5,atol=1e-5,returned_model_training=False,project_targets_read=False,pretrained_weights_used=False,GPU_used=False,original_worker_preserved=True,test_seams=['tiny random CPU architecture','fit budgets capped at two real updates, batch size one','selection evaluated each update','synthetic series and one stream'],limitation='Exercises the actual repaired worker path with test seams; not a complete project forecast or GPU validation.',pins={str(p):sha(p) for p in [Path(__file__),H/'finetune_job.py',H/'worker_patch_manifest.json']})
with (H/'worker_checks.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
