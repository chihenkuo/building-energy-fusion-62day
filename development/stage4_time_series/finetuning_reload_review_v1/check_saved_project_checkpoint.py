"""CPU integrity and deterministic inference check of the saved failed-job checkpoint.

Does not reconstruct the discarded, training-mode in-memory predictions.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1')
from pathlib import Path
from datetime import datetime
import sys, json, hashlib, time
import torch
import numpy as np
from safetensors import safe_open
from chronos import Chronos2Pipeline
H=Path(__file__).resolve().parent;TS=H.parent
sys.path.insert(0,str(TS/'fine_tuning_v1'))
from inputs import inference_batches

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

torch.set_num_threads(2)
job=TS/'fine_tuning_v1/runs/run_v1/full_finetune/2016-07-01_Chronos2_meter0'
checkpoint=job/'refit/finetuned-ckpt';panel=TS/'prepared_main/2016-07-01'
files=[checkpoint/'config.json',checkpoint/'model.safetensors',job/'failure.json',job/'selected_steps.json',
       panel/'manifest.json',TS/'fine_tuning_v1/inputs.py',Path(__file__)]
pins={str(p):sha(p) for p in files}
manifest=json.loads((panel/'manifest.json').read_text())
for p,h in manifest['artifact_pins'].items():assert sha(Path(p))==h
model=Chronos2Pipeline.from_pretrained(str(checkpoint),device_map='cpu',local_files_only=True)
assert not model.model.training
model.model.eval()
state=model.model.state_dict();checked=[]
with safe_open(checkpoint/'model.safetensors',framework='pt',device='cpu') as saved:
    for k in saved.keys():
        tensor=saved.get_tensor(k)
        assert state[k].dtype==tensor.dtype and torch.equal(state[k],tensor),k
        checked.append(k)
assert all(v.dtype==torch.float32 for v in model.model.parameters())
part,example=next(inference_batches(panel,0))
kwargs=dict(prediction_length=1488,context_length=672,quantile_levels=[.5],batch_size=16)
started=time.perf_counter();_,a=model.predict_quantiles(example,**kwargs)
_,b=model.predict_quantiles(example,**kwargs)
for x,y in zip(a,b):
    np.testing.assert_array_equal(x.detach().numpy(),y.detach().numpy())
    assert torch.isfinite(x).all() and x.numel()==1488
for p,h in pins.items():assert sha(Path(p))==h
result=dict(status='PASS_SAVED_FULL_CHECKPOINT_TENSORS_AND_DETERMINISTIC_CPU_EVAL',
    checked_at=datetime.now().astimezone().isoformat(),checkpoint=str(checkpoint),
    exact_saved_tensors_checked=len(checked),parameter_dtype='float32',inference_mode='eval',
    streams=part.series_index.tolist(),horizon=1488,repeat_prediction_max_abs_difference=0.,
    inference_seconds=time.perf_counter()-started,source_pins=pins,
    selected_steps=json.loads((job/'selected_steps.json').read_text())['steps'],
    training_updates=0,future_energy_targets_read=False,GPU_used=False,
    original_failure_preserved=True,job_reclassified_success=False,
    limitation='First four eligible streams on CPU; does not replay discarded training-mode predictions, validate all-stream GPU forecasts or establish accuracy.')
with (H/'saved_project_checkpoint_checks.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
