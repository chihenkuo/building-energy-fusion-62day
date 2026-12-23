"""Compact, explicitly budgeted official model implementations, direct 62-day task."""
import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from panel import CONTEXT, HORIZON, EXOG, HERE, need, write

FAMILIES = ['DLinear', 'LSTM', 'TCN', 'NHITS', 'PatchTST', 'TFT', 'Chronos2', 'TimesFM3']


def fit_eligible_frame(frame, validation_hours, *, horizon=HORIZON, context=CONTEXT):
    """Exclude unusable fitting series, retaining them for global-model inference."""
    ids=[]
    for uid,g in frame.groupby('unique_id',sort=False):
        observed=g.sort_values('ds').available_mask.to_numpy()>0
        end=len(observed)-validation_hours
        cumulative=np.r_[0,np.cumsum(observed)]
        starts=np.arange(0,end-context-horizon+1,24)
        valid=(cumulative[starts+context]-cumulative[starts]>0)&(cumulative[starts+context+horizon]-cumulative[starts+context]>0)
        if not valid.any():continue
        if validation_hours and not(observed[end-context:end].any() and observed[end:].any()):continue
        ids.append(uid)
    need(ids,'No series with usable training and validation windows')
    return frame.loc[frame.unique_id.isin(ids)].copy(),ids


def make_model(family, *, steps=200, selection=True, callbacks=None, horizon=HORIZON, context=CONTEXT):
    from neuralforecast import models
    from neuralforecast.losses.pytorch import MSE
    small = family == 'TFT'
    kwargs = dict(h=horizon, input_size=context, loss=MSE(), valid_loss=MSE(), max_steps=steps,
        learning_rate=0.001, num_lr_decays=0, early_stop_patience_steps=3 if selection else -1,
        val_check_steps=min(25, steps), batch_size=8, valid_batch_size=8,
        windows_batch_size=4 if small else 16, inference_windows_batch_size=4 if small else 16,
        start_padding_enabled=False, training_data_availability_threshold=0.0, step_size=24,
        scaler_type='standard', random_seed=20261009, alias=family, accelerator='gpu', devices=1,
        precision='32-true', enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, logger=False, num_sanity_val_steps=0,
        gradient_clip_val=1.0, callbacks=callbacks or [], dataloader_kwargs={'num_workers':0})
    config = {
        'DLinear': {'moving_avg_window':25},
        'LSTM': {'encoder_n_layers':2, 'encoder_hidden_size':64, 'decoder_hidden_size':64, 'decoder_layers':2, 'recurrent':False},
        'TCN': {'encoder_hidden_size':64, 'decoder_hidden_size':64, 'decoder_layers':2, 'kernel_size':3, 'dilations':[1,2,4,8,16,32,64]},
        'NHITS': {'mlp_units':[[128,128]]*3, 'n_blocks':[1,1,1], 'n_pool_kernel_size':[24,12,1], 'n_freq_downsample':[24,12,1]},
        'PatchTST': {'encoder_layers':2, 'n_heads':4, 'hidden_size':64, 'linear_hidden_size':128, 'patch_len':24, 'stride':12, 'dropout':0.1, 'fc_dropout':0.1},
        'TFT': {'hidden_size':32, 'n_head':4, 'dropout':0.1},
    }[family]
    if family not in ['DLinear','PatchTST']:
        kwargs['futr_exog_list']=list(EXOG)
    return getattr(models,family)(**kwargs,**config)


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
    selected.fit(df=selection_frame,val_size=HORIZON)
    # NeuralForecast deep-copies callbacks. The persisted curve is authoritative.
    persisted=[json.loads(line) for line in (out/'selection_curve.jsonl').read_text(encoding='utf-8').splitlines()]
    validations=[row for row in persisted if row['phase']=='validation' and 'ptl/val_loss' in row]
    need(validations,'No preceding-horizon validation checkpoints')
    best=min(validations,key=lambda x:x['ptl/val_loss']);steps=int(best['step']);need(0<steps<=800,'Invalid selected steps')
    write(out/'selected_steps.json',{'steps':steps,'best_validation_loss':best['ptl/val_loss'],
        'selection_final_step':max(r['step'] for r in persisted),'budget_cap_binding':steps==800,
        'selection_origin':str(frame.ds.max()+pd.Timedelta(hours=1)-pd.Timedelta(hours=HORIZON)),
        'scope':'Prior 62-day block only; no outer labels accessed.'})
    selection_seconds=time.perf_counter()-started
    del selected,selection_frame;gc.collect();torch.cuda.empty_cache()
    refit_trace=Trace(out/'refit_curve.jsonl');started=time.perf_counter()
    refit=NeuralForecast(models=[make_model(family,steps=steps,selection=False,callbacks=[refit_trace])],freq='h')
    refit_frame,refit_ids=fit_eligible_frame(frame,0)
    refit.fit(df=refit_frame,val_size=0)
    refit_seconds=time.perf_counter()-started
    started=time.perf_counter()
    prediction=refit.predict(df=frame,futr_df=future if len(keep)>4 else None)
    need(family in prediction and np.isfinite(prediction[family]).all(),'Invalid sequence forecast')
    prediction_seconds=time.perf_counter()-started
    refit.save(path=str(out/'model'),overwrite=False,save_dataset=False)
    # Checkpoint files are hashed by the caller; backend smoke checks verify save/load.
    details={'selected_steps':steps,'selection_seconds':selection_seconds,'refit_seconds':refit_seconds,
        'prediction_seconds':prediction_seconds,'future_covariates':keep[4:],'parameter_count':sum(p.numel() for p in refit.models[0].parameters()),
        'direct_horizon_hours':HORIZON,'observed_future_target_feedback':False,
        'selection_training_series':len(selection_ids),'refit_training_series':len(refit_ids),
        'forecast_series':int(frame.unique_id.nunique()),'training_series_filter':'At least one window with observed inputs and labels; selection also requires observed validation inputs and labels. All eligible forecast series retained.',
        'missing_inputs':'Native zero placeholders; loss and outer normalization use availability mask. Some architectures do not consume the mask explicitly.',
        'checkpoint_reload_prediction_verified':False}
    return prediction.rename(columns={family:'prediction_log'}),details


def foundation_predict(family, panel_root, meter, out):
    from panel import read
    m=read(panel_root/'manifest.json');catalog=pd.read_parquet(panel_root/'catalog.parquet')
    selected=catalog.loc[catalog.meter.eq(meter)&catalog.sequence_eligible]
    y=np.load(panel_root/'past_log.npy',mmap_mode='r');mask=np.load(panel_root/'past_mask.npy',mmap_mode='r')
    exog=np.load(panel_root/'calendar_weather.npy',mmap_mode='r');sites={s:i for i,s in enumerate(m['sites'])}
    times=pd.date_range(m['origin'],periods=HORIZON,freq='h');started=time.perf_counter()
    if family=='Chronos2':
        from chronos import Chronos2Pipeline
        model=Chronos2Pipeline.from_pretrained(str(HERE/'weights/chronos2'),device_map='cuda',local_files_only=True)
    else:
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        model=TimesFM3Evaluator(ModelConfig(checkpoint_path=str(HERE/'weights/timesfm3'),per_core_batch_size=4,device='cuda',local_files_only=True))
    load_seconds=time.perf_counter()-started;started=time.perf_counter();blocks=[]
    for offset in range(0,len(selected),4):
        part=selected.iloc[offset:offset+4];contexts=[];covariates=[]
        for row in part.itertuples():
            ix=int(row.series_index);context=y[ix,-CONTEXT:].copy();context[~mask[ix,-CONTEXT:]]=np.nan
            contexts.append(context);covariates.append(exog[sites[row.site_id],-CONTEXT-HORIZON:].T.copy())
        if family=='Chronos2':
            inputs=[{'target':ctx,'past_covariates':{c:w[j,:CONTEXT] for j,c in enumerate(EXOG)},
                'future_covariates':{c:w[j,CONTEXT:] for j,c in enumerate(EXOG)}} for ctx,w in zip(contexts,covariates)]
            _,points=model.predict_quantiles(inputs,prediction_length=HORIZON,quantile_levels=[0.5],batch_size=16,context_length=CONTEXT,limit_prediction_length=False)
            forecasts=[v.detach().cpu().numpy().reshape(-1) for v in points]
        else:
            # Native model rounds horizon to64; pad covariates by edge only, never with target values.
            rounded=int(np.ceil(HORIZON/64)*64)
            padded=[np.pad(w,((0,0),(0,rounded-HORIZON)),mode='edge') for w in covariates]
            outputs=list(model.predict_batch(contexts,horizon=HORIZON,past_future_covariates=padded,
                ts_ids=[str(x) for x in part.series_index],return_quantiles=False,use_symmetric_averaging=False))
            need([o.ts_id for o in outputs]==[str(x) for x in part.series_index],'TimesFM changed output identity')
            forecasts=[o.forecast.reshape(-1) for o in outputs]
        for row,p in zip(part.itertuples(),forecasts):
            need(len(p)==HORIZON and np.isfinite(p).all(),'Invalid foundation horizon')
            blocks.append(pd.DataFrame({'unique_id':str(row.series_index),'ds':times,'prediction_log':p}))
        print(f'{family} streams {min(offset+4,len(selected))}/{len(selected)}',flush=True)
    return pd.concat(blocks,ignore_index=True),{'load_seconds':load_seconds,'prediction_seconds':time.perf_counter()-started,
        'fine_tuning':False,'future_covariates':list(EXOG),'context_hours':CONTEXT,'horizon_hours':HORIZON,
        'point_prediction':'Median of predictive distribution on log target',
        'long_horizon':'Official native decoding; own predictions only beyond the native patch length.',
        'pretraining_overlap':'Unresolved; no clean zero-shot independence claim.',
        'missing_input':'Chronos native NaN handling; TimesFM native interpolation limited to preorigin history.'}
