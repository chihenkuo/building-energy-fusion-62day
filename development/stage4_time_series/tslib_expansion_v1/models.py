"""Author forecast networks in the existing masked, pooled training harness.

Each sample is one energy stream with ten historical calendar/weather variables.
Variables are NOT unrelated buildings. Loss uses only the energy target channel.
"""
import sys, importlib
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import CONTEXT,HORIZON,EXOG
from neuralforecast.common._base_model import BaseModel
from neuralforecast.losses.pytorch import MSE
from neuralforecast.core import MODEL_FILENAME_DICT
FAMILIES=['TimeXer','iTransformer','TimeMixer','TSMixer','TiDE']

class TSLibForecast(BaseModel):
    EXOGENOUS_FUTR=False
    EXOGENOUS_HIST=True
    EXOGENOUS_STAT=False
    MULTIVARIATE=False  # Harness output: one energy target; network input: eleven variables.
    RECURRENT=False

    def __init__(self, family, h, input_size, **kwargs):
        super().__init__(h=h,input_size=input_size,**kwargs)
        self.family=family
        config=SimpleNamespace(task_name='long_term_forecast',features='MS',seq_len=input_size,
            pred_len=h,label_len=0,enc_in=11,dec_in=11,c_out=11,d_model=64,d_ff=128,
            n_heads=4,e_layers=2,dropout=.1,activation='gelu',factor=3,embed='timeF',freq='h',
            use_norm=1,patch_len=24,down_sampling_layers=2,down_sampling_window=2,
            down_sampling_method='avg',channel_independence=0,decomp_method='moving_avg',
            moving_avg=25,top_k=5)
        self.network=importlib.import_module('tslib_vendor.models.'+family).Model(config)

    def forward(self, windows_batch):
        y=windows_batch['insample_y']
        x=windows_batch['hist_exog']
        if y.shape[-1]!=1 or x.shape[-1]!=10:raise ValueError('Changed variable order or input contract')
        # Preserve native placeholder behavior for this matched architecture screen.
        # Outer scaling/loss use availability masks; inner author normalization does not.
        inputs=torch.cat([x,y],dim=-1)
        return self.network(inputs,None,None,None)[:,:,-1:]

MODEL_FILENAME_DICT['tslibforecast']=TSLibForecast

def make_model(family, *, steps=200, selection=True, callbacks=None,horizon=HORIZON,context=CONTEXT):
    if family not in FAMILIES:raise ValueError(family)
    options=dict(h=horizon,input_size=context,loss=MSE(),valid_loss=MSE(),max_steps=steps,
        learning_rate=.001,num_lr_decays=0,early_stop_patience_steps=3 if selection else -1,
        val_check_steps=min(25,steps),batch_size=8,valid_batch_size=8,windows_batch_size=16,
        inference_windows_batch_size=16,start_padding_enabled=False,
        training_data_availability_threshold=0.,step_size=24,scaler_type='standard',
        random_seed=20261009,alias=family,accelerator='gpu',devices=1,precision='32-true',
        enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
        logger=False,num_sanity_val_steps=0,gradient_clip_val=1.,callbacks=callbacks or [],
        dataloader_kwargs={'num_workers':0})
    if family=='TiDE':
        from neuralforecast.models import TiDE
        return TiDE(**options,hidden_size=128,decoder_output_dim=16,temporal_decoder_dim=64,
            temporal_width=4,num_encoder_layers=2,num_decoder_layers=2,dropout=.1,layernorm=False,
            futr_exog_list=list(EXOG))
    return TSLibForecast(family=family,**options,hist_exog_list=list(EXOG))
