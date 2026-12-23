"""Pinned author ConvTimeNet and TimeMAE with explicitly adapted forecasting head."""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import CONTEXT,HORIZON,EXOG
from neuralforecast.common._base_model import BaseModel
from neuralforecast.losses.pytorch import MSE
from neuralforecast.core import MODEL_FILENAME_DICT
FAMILIES=['ConvTimeNet','TimeMAE_scratch','TimeMAE_SSL','TimeMAE_scratch400']

class PaperForecast(BaseModel):
    EXOGENOUS_FUTR=False
    EXOGENOUS_HIST=True
    EXOGENOUS_STAT=False
    MULTIVARIATE=False
    RECURRENT=False
    def __init__(self,family,h,input_size,**kwargs):
        super().__init__(h=h,input_size=input_size,**kwargs)
        self.family=family
        if family=='ConvTimeNet':
            from conv_vendor.models.ConvTimeNet import Model
            self.network=Model(SimpleNamespace(enc_in=1,seq_len=input_size,pred_len=h,e_layers=6,
                d_model=64,d_ff=256,dropout=.1,head_dropout=.1,patch_ks=24,patch_sd=12,
                padding_patch='end',revin=True,affine=True,subtract_last=False,
                dw_ks=[9,11,15,21,29,39],re_param=True,re_param_kernel=3,enable_res_param=True))
        else:
            from mae_vendor.TimeMAE import TimeMAE
            self.network=TimeMAE(SimpleNamespace(d_model=64,attn_heads=4,layers=8,dropout=.2,
                enable_res_parameter=1,momentum=.99,device='cpu',data_shape=(input_size,11),
                wave_length=24,mask_ratio=.6,vocab_size=192,reg_layers=4,num_class=h))
            self.network.linear_proba=False
            # Original copy_weight aliases .data, preventing a genuinely independent EMA teacher.
            # Initialize teacher by value, not shared storage. Freeze it in every arm.
            self.network.momentum_encoder.load_state_dict(self.network.encoder.state_dict())
            for p in self.network.momentum_encoder.parameters():p.requires_grad_(False)
    def forward(self,windows_batch):
        y=windows_batch['insample_y']
        if self.family=='ConvTimeNet':return self.network(y)
        x=torch.cat([windows_batch['hist_exog'],y],dim=-1)
        return self.network(x).unsqueeze(-1)

MODEL_FILENAME_DICT['paperforecast']=PaperForecast

def make_model(family,*,steps=None,selection=True,callbacks=None,horizon=HORIZON,context=CONTEXT):
    if family not in FAMILIES:raise ValueError(family)
    steps=(400 if family=='TimeMAE_scratch400' else 200) if steps is None else steps
    return PaperForecast(family=family,h=horizon,input_size=context,loss=MSE(),valid_loss=MSE(),
        max_steps=steps,learning_rate=.001,num_lr_decays=0,early_stop_patience_steps=3 if selection else -1,
        val_check_steps=min(25,steps),batch_size=8,valid_batch_size=8,windows_batch_size=16,
        inference_windows_batch_size=16,start_padding_enabled=False,training_data_availability_threshold=0.,
        step_size=24,scaler_type='standard',random_seed=20261009,alias=family,accelerator='gpu',devices=1,
        precision='32-true',enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
        logger=False,num_sanity_val_steps=0,gradient_clip_val=1.,callbacks=callbacks or [],
        dataloader_kwargs={'num_workers':0},hist_exog_list=list(EXOG) if family!='ConvTimeNet' else [])
