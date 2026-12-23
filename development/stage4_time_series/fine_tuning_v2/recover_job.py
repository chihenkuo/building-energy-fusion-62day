"""Recover inference from a completed refit that failed the old mode-sensitive check."""
from pathlib import Path
import sys,argparse,json,traceback,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import finetune_job as fixed
from chronos import Chronos2Pipeline
from safetensors import safe_open
import torch
import numpy as np

def completed_source(source):
    read=fixed.read;need=fixed.need
    failure=read(source/'failure.json')
    need('assert_allclose' in failure['traceback'] and 'AssertionError' in failure['error'],'Not the known reload assertion failure')
    selected=read(source/'selected_steps.json');steps=selected['steps']
    need(isinstance(steps,int) and 0<steps<=200,'Bad selected steps')
    curve=[json.loads(x) for x in (source/'refit_curve.jsonl').read_text().splitlines()]
    need(any(x.get('step')==steps and 'train_runtime' in x for x in curve),'Refit not proven complete')
    checkpoint=source/'refit/finetuned-ckpt'
    need((checkpoint/'config.json').is_file() and (checkpoint/'model.safetensors').is_file(),'Missing saved weights')
    files=[source/n for n in ['failure.json','selected_steps.json','selection_input_receipt.json','refit_input_receipt.json','selection_curve.jsonl','refit_curve.jsonl']]+[checkpoint/'config.json',checkpoint/'model.safetensors']
    return steps,{str(p.resolve()):fixed.sha(p) for p in files}

def recover(source,arm,panel,meter,out):
    fixed.need(arm=='full_finetune','Only failed full refits can be recovered')
    steps,pins=completed_source(source)
    checkpoint=source/'refit/finetuned-ckpt'
    model=Chronos2Pipeline.from_pretrained(str(checkpoint),device_map='cuda',local_files_only=True)
    model.model.eval();state=model.model.state_dict();tensors=0
    with safe_open(checkpoint/'model.safetensors',framework='pt',device='cpu') as saved:
        for name in saved.keys():
            tensor=saved.get_tensor(name)
            fixed.need(state[name].dtype==tensor.dtype and torch.equal(state[name].cpu(),tensor),'Saved tensor changed during loading')
            tensors+=1
    part,example=next(fixed.inference_batches(panel,meter))
    kw=dict(prediction_length=fixed.HORIZON,context_length=fixed.CONTEXT,quantile_levels=[.5],batch_size=16)
    _,a=model.predict_quantiles(example,**kw)
    expected=[v.detach().cpu().numpy() for v in a]
    del a,state,model;gc.collect();torch.cuda.empty_cache()
    restored=Chronos2Pipeline.from_pretrained(str(checkpoint),device_map='cuda',local_files_only=True)
    restored.model.eval();_,b=restored.predict_quantiles(example,**kw)
    for u,v in zip(expected,b):np.testing.assert_allclose(u,v.detach().cpu().numpy(),rtol=1e-5,atol=1e-5)
    fixed.verify(pins)
    fixed.write(out/'recovery_receipt.json',dict(source_job=str(source),source_pins=pins,saved_tensors_exact=tensors,selected_steps=steps,training_updates_during_recovery=0,eval_reload_streams=part.series_index.tolist(),horizon=fixed.HORIZON,rtol=1e-5,atol=1e-5,original_failure_preserved=True,limitation='Two independent eval-mode loads agree; discarded original training-mode predictions cannot be reconstructed.'))
    return restored,dict(fine_tuning=True,finetune_mode='full',learning_rate=1e-6,selected_steps=steps,maximum_steps=200,
        selection_metric='Native masked quantile loss; differs from neural MSE selection',batch_size_including_covariates=22,
        learning_rate_schedule='Constant; selector and refit use the same per-step rate',precision='float32;bf16/fp16/tf32disabled',
        checkpoint_reload_verified_stream_ids=part.series_index.tolist(),checkpoint_reload_prediction_verified_scope='First4eligible streams,entire1488h horizon;two independent restored eval-mode loads.',
        recovered_saved_refit=True,source_job=str(source),training_updates_during_recovery=0,original_failure_preserved=True,
        expanded_max_output_patches=restored.model.chronos_config.max_output_patches)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--meter',type=int,required=True);p.add_argument('--panel',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    fixed.fitted_pipeline=lambda arm,panel,meter,out:recover(a.source,arm,panel,meter,out)
    fixed.worker.foundation_predict=lambda family,panel,meter,out:fixed.predict('full_finetune',family,panel,meter,out)
    try:fixed.worker.run('Chronos2',a.meter,a.panel,a.output)
    except Exception as e:
        if a.output.exists():fixed.write(a.output/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()})
        raise
