"""Isolated CPU diagnosis; no changes to active workers or pretrained weights."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1')
from pathlib import Path
from datetime import datetime
import tempfile,json,hashlib,inspect
import torch
import numpy as np
from chronos import Chronos2Pipeline
from chronos.chronos2.config import Chronos2CoreConfig
from chronos.chronos2.model import Chronos2Model

H=Path(__file__).resolve().parent;TS=H.parent
torch.set_num_threads(1);torch.manual_seed(20261009);np.random.seed(20261009)
cfg=json.loads((TS/'weights/chronos2/config.json').read_text())
cfg.update(d_model=32,d_kv=8,d_ff=64,num_heads=4,num_layers=1,dropout_rate=.1)
cfg['chronos_config']['context_length']=672
model=Chronos2Model(Chronos2CoreConfig(**cfg));base=Chronos2Pipeline(model)
steps=np.arange(3000,dtype='float32');values=2+np.sin(steps*.02)
train=[{'target':values}];inputs=[{'target':values[-672:]}]
kwargs=dict(prediction_length=1488,quantile_levels=[.5],context_length=672,batch_size=1)
def forecast(pipe):return pipe.predict_quantiles(inputs,**kwargs)[1][0].detach().cpu().numpy()
with tempfile.TemporaryDirectory() as tmp:
    trained=base.fit(train,prediction_length=1488,context_length=672,min_past=672,
        finetune_mode='full',num_steps=2,batch_size=1,learning_rate=1e-6,output_dir=tmp,
        optim='adamw_torch',bf16=False,fp16=False,tf32=False,disable_tqdm=True,
        logging_steps=1,seed=20261009,data_seed=20261009)
    training_mode_after_fit=trained.model.training
    first=forecast(trained);second=forecast(trained)
    loaded=Chronos2Pipeline.from_pretrained(str(Path(tmp)/'finetuned-ckpt'),device_map='cpu',local_files_only=True)
    reloaded=forecast(loaded)
    exact_weights=all(torch.equal(v,loaded.model.state_dict()[k]) for k,v in trained.model.state_dict().items())
    before={k:v.clone() for k,v in trained.model.state_dict().items()}
    trained.model.eval();after=forecast(trained);after2=forecast(trained)
    np.testing.assert_allclose(after,reloaded,rtol=1e-5,atol=1e-5)
    np.testing.assert_array_equal(after,after2)
    assert training_mode_after_fit and not loaded.model.training and exact_weights
    assert not np.allclose(first,second,rtol=1e-5,atol=1e-5)
    assert not np.allclose(first,reloaded,rtol=1e-5,atol=1e-5)
    assert all(torch.equal(v,before[k]) for k,v in trained.model.state_dict().items())
    result=dict(status='PASS_SYNTHETIC_REPRODUCTION_OF_DROPOUT_MODE_RELOAD_MISMATCH',
        checked_at=datetime.now().astimezone().isoformat(),after_fit_training_mode=training_mode_after_fit,
        loaded_training_mode=loaded.model.training,saved_weights_exactly_equal=exact_weights,
        consecutive_training_mode_max_abs_difference=float(np.max(np.abs(first-second))),
        training_vs_reloaded_max_abs_difference=float(np.max(np.abs(first-reloaded))),
        eval_vs_reloaded_max_abs_difference=float(np.max(np.abs(after-reloaded))),
        eval_repeated_predictions_exact=True,eval_changed_weights=False,dropout_rate=.1,
        synthetic_training_updates=2,pretrained_weights_used=False,project_targets_read=False,GPU_used=False,
        active_workers_changed=False,
        limitation='Reproduces a mechanism on a tiny random model; does not yet prove parity of the failed full-size checkpoint.',
        source_pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path(inspect.getfile(Chronos2Pipeline)),TS/'fine_tuning_v1/finetune_job.py',TS/'fine_tuning_v1/check_native_full_finetune.py']})
with (H/'dropout_reload_checks.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
