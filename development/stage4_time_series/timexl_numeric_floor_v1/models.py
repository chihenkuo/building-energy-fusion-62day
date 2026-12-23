"""TimeXL-inspired numerical regression component, NOT full TimeXL.

Author convolution and initialization functions are reused unchanged. Appendix G
does not specify all regression implementation details: normalized Gaussian
similarities, 24-bin temporal pooling and a softplus-positive head are our choices.
Text, class-specific losses, prototype projection and LLM stages are absent.
"""
import sys,importlib.util
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import CONTEXT,HORIZON,EXOG,need,sha
from neuralforecast.common._base_model import BaseModel
from neuralforecast.losses.pytorch import MSE
from neuralforecast.core import MODEL_FILENAME_DICT
from conditioning_v1.conditioning import TargetFloorNorm
AUTHOR=ROOT.parent.parent/'reference_sources/timexl_supplement_20261010/source/model_weather_mm.py'
need(sha(AUTHOR)=='9aae7ddf1d066193a7c912dd53b2575bcb23d39d58dc255410decdebebaa7db1','Changed author encoder')
spec=importlib.util.spec_from_file_location('timexl_author_numeric',AUTHOR)
author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
FAMILIES=['TimeXLNumAdapt','MatchedConvReg']

class NumericCore(nn.Module):
    def __init__(self,h,input_size,prototype=True):
        super().__init__();self.prototype=prototype;self.bins=24
        self.convs_ts=nn.ModuleList([nn.Conv2d(1,32,(k,11),bias=False) for k in [4,8]])
        self.prototypes=nn.ParameterList([nn.Parameter(author.glorot([20,32])) for _ in range(2)]) if prototype else nn.ParameterList()
        width=2*self.bins*32
        self.raw_weight=nn.Parameter(torch.full((h,width),-2.))
        self.bias=nn.Parameter(torch.zeros(h))
        self.input_size=input_size

    def convolution_ts(self,x):return author.cnn_pro_mm.convolution_ts(self,x)

    def representations(self,x):
        segments=self.convolution_ts(x);recon=[]
        for i,z in enumerate(segments):
            if self.prototype:
                p=self.prototypes[i]
                distance=(z.square().sum(-1,keepdim=True)+p.square().sum(-1)[None,None,:]-2*z@p.T).clamp_min(0)
                # Stable normalized exp(-squared distance), per historical segment.
                attention=torch.softmax(-distance,dim=-1)
                z=attention@p
            recon.append(F.adaptive_avg_pool1d(z.transpose(1,2),self.bins).flatten(1))
        return torch.cat(recon,dim=1)

    def forward(self,x):
        z=self.representations(x)
        return F.linear(z,F.softplus(self.raw_weight)/z.shape[1],self.bias).unsqueeze(-1)

class TimeXLNumericForecast(BaseModel):
    EXOGENOUS_FUTR=False
    EXOGENOUS_HIST=True
    EXOGENOUS_STAT=False
    MULTIVARIATE=False
    RECURRENT=False
    def __init__(self,family,h,input_size,**kwargs):
        super().__init__(h=h,input_size=input_size,**kwargs)
        need(family in FAMILIES,'Unsupported family');self.family=family
        self.network=NumericCore(h,input_size,prototype=family=='TimeXLNumAdapt')
        self.scaler=TargetFloorNorm(scaler_type='standard',dim=self.scaler.dim,eps=self.scaler.eps)

    def forward(self,windows_batch):
        y=windows_batch['insample_y'];x=windows_batch['hist_exog']
        need(y.shape[-1]==1 and x.shape[-1]==10,'Unexpected input contract')
        return self.network(torch.cat([x,y],dim=-1))

MODEL_FILENAME_DICT['timexlnumericforecast']=TimeXLNumericForecast

def make_model(family,*,steps=200,selection=True,callbacks=None,horizon=HORIZON,context=CONTEXT):
    return TimeXLNumericForecast(family=family,h=horizon,input_size=context,loss=MSE(),valid_loss=MSE(),
        max_steps=steps,learning_rate=.001,num_lr_decays=0,early_stop_patience_steps=3 if selection else -1,
        val_check_steps=min(25,steps),batch_size=8,valid_batch_size=8,windows_batch_size=16,
        inference_windows_batch_size=16,start_padding_enabled=False,training_data_availability_threshold=0.,
        step_size=24,scaler_type='standard',random_seed=20261009,alias=family,accelerator='cpu',devices=1,
        precision='32-true',enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
        logger=False,num_sanity_val_steps=0,gradient_clip_val=1.,callbacks=callbacks or [],
        dataloader_kwargs={'num_workers':0},hist_exog_list=list(EXOG))
