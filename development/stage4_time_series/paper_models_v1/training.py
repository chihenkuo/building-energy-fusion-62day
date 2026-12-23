import gc,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models import *
from panel import need,write
from sequence_models_v2 import fit_eligible_frame
from pretrain import pretrain

def train_predict(family, frame, future, out):
    from neuralforecast import NeuralForecast
    import pytorch_lightning as pl

    class Trace(pl.Callback):
        def __init__(self, path): self.path=path; self.valid=[]; self.last_step=0
        def record(self, trainer, phase):
            values={k:float(v.detach().cpu()) for k,v in trainer.callback_metrics.items() if torch.is_tensor(v) and v.numel()==1}
            need(all(np.isfinite(v) for v in values.values()),'Nonfinite training metrics')
            row={'step':int(trainer.global_step),'phase':phase,**values};self.last_step=int(trainer.global_step)
            with self.path.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            if phase=='validation' and 'ptl/val_loss' in values:self.valid.append(row)
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if trainer.global_step % 25 == 0:self.record(trainer,'train')
        def on_validation_end(self, trainer, pl_module):self.record(trainer,'validation')

    need(frame.ds.max()<future.ds.min(),'Future target supplied to sequence fit')
    keep=['unique_id','ds','y','available_mask']+(list(EXOG) if family not in ['DLinear','PatchTST'] else [])
    frame=frame[keep].copy();future=future[['unique_id','ds']+keep[4:]].copy()
    trace=Trace(out/'selection_curve.jsonl');started=time.perf_counter()
    selected=NeuralForecast(models=[make_model(family,callbacks=[trace])],freq='h')
    selection_frame,selection_ids=fit_eligible_frame(frame,HORIZON)
    if family=='TimeMAE_SSL':
        cutoff=selection_frame.ds.max()+pd.Timedelta(hours=1)-pd.Timedelta(hours=HORIZON)
        pretrain(selected.models[0],selection_frame.loc[selection_frame.ds<cutoff].copy(),cutoff,out/'selector_pretraining.json')
    selected.fit(df=selection_frame,val_size=HORIZON)
    # NeuralForecast deep-copies callbacks. The persisted curve is authoritative.
    persisted=[json.loads(line) for line in (out/'selection_curve.jsonl').read_text(encoding='utf-8').splitlines()]
    validations=[row for row in persisted if row['phase']=='validation' and 'ptl/val_loss' in row]
    need(validations,'No preceding-horizon validation checkpoints')
    best=min(validations,key=lambda x:x['ptl/val_loss']);steps=int(best['step']);need(0<steps<=(400 if family=='TimeMAE_scratch400' else 200),'Invalid selected steps')
    write(out/'selected_steps.json',{'steps':steps,'best_validation_loss':best['ptl/val_loss'],
        'selection_final_step':max(r['step'] for r in persisted),'budget_cap_binding':steps==(400 if family=='TimeMAE_scratch400' else 200),
        'selection_origin':str(frame.ds.max()+pd.Timedelta(hours=1)-pd.Timedelta(hours=HORIZON)),
        'scope':'Prior 62-day block only; no outer labels accessed.'})
    selection_seconds=time.perf_counter()-started
    del selected,selection_frame;gc.collect();torch.cuda.empty_cache()
    refit_trace=Trace(out/'refit_curve.jsonl');started=time.perf_counter()
    refit=NeuralForecast(models=[make_model(family,steps=steps,selection=False,callbacks=[refit_trace])],freq='h')
    refit_frame,refit_ids=fit_eligible_frame(frame,0)
    if family=='TimeMAE_SSL':
        pretrain(refit.models[0],refit_frame,refit_frame.ds.max()+pd.Timedelta(hours=1),out/'refit_pretraining.json')
    refit.fit(df=refit_frame,val_size=0)
    refit_seconds=time.perf_counter()-started
    started=time.perf_counter()
    prediction=refit.predict(df=frame,futr_df=future if len(keep)>4 else None)
    need(family in prediction and np.isfinite(prediction[family]).all(),'Invalid sequence forecast')
    prediction_seconds=time.perf_counter()-started
    refit.save(path=str(out/'model'),overwrite=False,save_dataset=False)
    # Checkpoint files are hashed by the caller; backend smoke checks verify save/load.
    details={'selected_steps':steps,'selection_seconds':selection_seconds,'refit_seconds':refit_seconds,
        'prediction_seconds':prediction_seconds,'future_covariates':[], 'historical_covariates':list(EXOG) if family!='ConvTimeNet' else [],'parameter_count':sum(p.numel() for p in refit.models[0].parameters()),
        'direct_horizon_hours':HORIZON,'observed_future_target_feedback':False,
        'selection_training_series':len(selection_ids),'refit_training_series':len(refit_ids),
        'forecast_series':int(frame.unique_id.nunique()),'training_series_filter':'At least one window with observed inputs and labels; selection also requires observed validation inputs and labels. All eligible forecast series retained.',
        'missing_inputs':'Native zero placeholders; loss and outer normalization use availability mask. Some architectures do not consume the mask explicitly.',
        'checkpoint_reload_prediction_verified':False}
    return prediction.rename(columns={family:'prediction_log'}),details
