import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'fine_tuning_v1'))
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1')
import argparse,time,gc,traceback
import torch
from inputs import *
import sequence_job_v2 as worker
ARMS=['expanded_no_update','full_finetune']

def fitted_pipeline(arm,panel,meter,out):
    from chronos import Chronos2Pipeline
    from transformers import TrainerCallback
    base=Chronos2Pipeline.from_pretrained(str(HERE/'weights/chronos2'),device_map='cuda',local_files_only=True)
    original_patches=base.model.chronos_config.max_output_patches
    if arm=='expanded_no_update':
        base.model.chronos_config.max_output_patches=int(np.ceil(HORIZON/base.model_output_patch_size))
        base.model.config.chronos_config=base.model.chronos_config.__dict__
        return base,{'fine_tuning':False,'weight_updates':0,'native_max_output_patches_before':original_patches,
                     'expanded_max_output_patches':base.model.chronos_config.max_output_patches,'checkpoint_loading':'Original pinned Chronos2 weights plus recorded output-horizon configuration.'}
    class Trace(TrainerCallback):
        def __init__(self,path):self.path=path
        def on_log(self,args,state,control,logs=None,**kw):
            row={'step':int(state.global_step),**(logs or {})}
            need(all(np.isfinite(v) for v in row.values() if isinstance(v,(int,float))),'Nonfinite fine-tuning log')
            with self.path.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    train,tr=training_inputs(panel,meter,'selection');valid,vr=training_inputs(panel,meter,'validation')
    write(out/'selection_input_receipt.json',{'train':tr,'validation':vr})
    common=dict(prediction_length=HORIZON,context_length=CONTEXT,min_past=CONTEXT,finetune_mode='full',learning_rate=1e-6,
       batch_size=22,bf16=False,fp16=False,tf32=False,optim='adamw_torch',lr_scheduler_type='constant',seed=20261009,data_seed=20261009,disable_tqdm=True,logging_steps=25)
    start=time.perf_counter()
    selected=base.fit(train,validation_inputs=valid,num_steps=200,output_dir=out/'selector',callbacks=[Trace(out/'selection_curve.jsonl')],eval_steps=25,save_steps=25,**common)
    curve=[json.loads(x) for x in (out/'selection_curve.jsonl').read_text(encoding='utf-8').splitlines()]
    values=[x for x in curve if 'eval_loss' in x];need(values,'Missing native validation losses')
    choice=min(values,key=lambda r:r['eval_loss']);steps=int(choice['step']);need(0<steps<=200,'Invalid selected steps')
    write(out/'selected_steps.json',{'steps':steps,'metric':'Native masked quantile loss','best_loss':choice['eval_loss'],'budget_cap_binding':steps==200,'outer_target_read':False})
    selection_seconds=time.perf_counter()-start
    del train,valid,selected;gc.collect();torch.cuda.empty_cache()
    refit,rr=training_inputs(panel,meter,'refit');write(out/'refit_input_receipt.json',rr)
    start=time.perf_counter()
    trained=base.fit(refit,num_steps=steps,output_dir=out/'refit',callbacks=[Trace(out/'refit_curve.jsonl')],**common)
    refit_seconds=time.perf_counter()-start
    del refit,base;gc.collect();torch.cuda.empty_cache()
    # Verify serialized real project model on the first unchanged4-stream batch.
    trained.model.eval()
    part,example=next(inference_batches(panel,meter));_,p=trained.predict_quantiles(example,prediction_length=HORIZON,context_length=CONTEXT,quantile_levels=[.5],batch_size=16)
    expected=[v.detach().cpu().numpy() for v in p]
    del trained,p;gc.collect();torch.cuda.empty_cache()
    restored=Chronos2Pipeline.from_pretrained(str(out/'refit/finetuned-ckpt'),device_map='cuda',local_files_only=True)
    restored.model.eval()
    _,q=restored.predict_quantiles(example,prediction_length=HORIZON,context_length=CONTEXT,quantile_levels=[.5],batch_size=16)
    for a,b in zip(expected,q):np.testing.assert_allclose(a,b.detach().cpu().numpy(),rtol=1e-5,atol=1e-5)
    return restored,{'fine_tuning':True,'finetune_mode':'full','learning_rate':1e-6,'selected_steps':steps,'maximum_steps':200,
        'selection_metric':'Native masked quantile loss; differs from neural MSE selection','selection_seconds':selection_seconds,'refit_seconds':refit_seconds,
        'selected_training_series':len(tr['series_ids']),'validation_series':len(vr['series_ids']),'refit_series':len(rr['series_ids']),
        'batch_size_including_covariates':22,'learning_rate_schedule':'Constant;selector and refit use the same per-step rate','precision':'float32;bf16/fp16/tf32disabled',
        'native_max_output_patches_before':original_patches,'expanded_max_output_patches':restored.model.chronos_config.max_output_patches,
        'checkpoint_reload_verified_stream_ids':part.series_index.tolist(),'checkpoint_reload_prediction_verified_scope':'First4eligible streams,entire1488h horizon;not every stream.'}

def predict(arm,family,panel,meter,out):
    need(family=='Chronos2','Only Chronos2 covered')
    model,details=fitted_pipeline(arm,panel,meter,out)
    manifest=read(panel/'manifest.json');times=pd.date_range(manifest['origin'],periods=HORIZON,freq='h')
    blocks=[];start=time.perf_counter();count=0
    for part,inputs in inference_batches(panel,meter):
        _,points=model.predict_quantiles(inputs,prediction_length=HORIZON,context_length=CONTEXT,quantile_levels=[.5],batch_size=16)
        for r,v in zip(part.itertuples(),points):
            values=v.detach().cpu().numpy().reshape(-1);need(len(values)==HORIZON and np.isfinite(values).all(),'Invalid forecast')
            blocks.append(pd.DataFrame({'unique_id':str(r.series_index),'ds':times,'prediction_log':values}))
        count+=len(part);print(arm,'forecast_streams',count,flush=True)
    details.update(arm=arm,prediction_seconds=time.perf_counter()-start,point_prediction='Median log-target forecast',
        future_covariates=EXOG,context_hours=CONTEXT,horizon_hours=HORIZON,pretraining_overlap='Unresolved checkpoint-level provenance;no clean zero-shot claim.',
        decoding='One expanded native horizon;compare separately against the existing native long-horizon unrolling baseline.',observed_future_target_feedback=False)
    return pd.concat(blocks,ignore_index=True),details

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--arm',choices=ARMS,required=True);a.add_argument('--meter',type=int,required=True);a.add_argument('--panel',type=Path,required=True);a.add_argument('--output',type=Path,required=True);x=a.parse_args()
    worker.foundation_predict=lambda family,panel,meter,out:predict(x.arm,family,panel,meter,out)
    try:worker.run('Chronos2',x.meter,x.panel,x.output)
    except Exception as e:
        if x.output.exists():write(x.output/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()})
        raise
