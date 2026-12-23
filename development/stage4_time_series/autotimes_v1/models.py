"""Author AutoTimes GPT-2 with masked next-token training and recursive forecasts."""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import CONTEXT,HORIZON,need
from neuralforecast.common._base_model import BaseModel
from neuralforecast.losses.pytorch import MSE
from neuralforecast.core import MODEL_FILENAME_DICT
FAMILIES=['AutoTimes_GPT2','AutoTimes_RandomFrozen','AutoTimes_NoLM']
TOKEN=96

class IdentityBackbone(nn.Module):
    def forward(self,inputs_embeds):return SimpleNamespace(last_hidden_state=inputs_embeds)

class AutoTimesForecast(BaseModel):
    EXOGENOUS_FUTR=False
    EXOGENOUS_HIST=False
    EXOGENOUS_STAT=False
    MULTIVARIATE=False
    RECURRENT=False
    def __init__(self,family,h,input_size,**kwargs):
        super().__init__(h=h,input_size=input_size,**kwargs)
        need(input_size%TOKEN==0 and h>=TOKEN,'Invalid token geometry')
        self.family=family
        from author_vendor.gpt2 import Model
        self.network=Model(SimpleNamespace(token_len=TOKEN,use_multi_gpu=False,gpu=0,
            llm_ckp_dir=str(ROOT.parent/'weights/autotimes_gpt2'),mix_embeds=False,
            mlp_hidden_layers=2,mlp_hidden_dim=512,dropout=.1,mlp_activation='tanh'))
        if family=='AutoTimes_RandomFrozen':
            from transformers import GPT2Model
            # Preserve the identical projector initializations in all three arms.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20261009)
                self.network.gpt2=GPT2Model(self.network.gpt2.config)
        elif family=='AutoTimes_NoLM':self.network.gpt2=IdentityBackbone()
        elif family!='AutoTimes_GPT2':raise ValueError(family)
        for p in self.network.gpt2.parameters():p.requires_grad_(False)

    def next_tokens(self,y):return self.network(y,None,None,None)

    def forward(self,windows_batch):
        history=windows_batch['insample_y'];outputs=[]
        for _ in range((self.h+TOKEN-1)//TOKEN):
            next_patch=self.next_tokens(history)[:,-TOKEN:,:]
            outputs.append(next_patch)
            history=torch.cat([history[:,TOKEN:,:],next_patch],dim=1)
        return torch.cat(outputs,dim=1)[:,:self.h,:]

    @staticmethod
    def shifted_targets(insample_y,outsample_y,insample_mask,outsample_mask):
        # Author seq_len672,label_len576,token_len96: targets span hours96:768.
        return (torch.cat([insample_y[:,TOKEN:,:],outsample_y[:,:TOKEN,:]],dim=1),
                torch.cat([insample_mask[:,TOKEN:,:],outsample_mask[:,:TOKEN,:]],dim=1))

    def training_step(self,batch,batch_idx):
        # Retain common 672+1488-hour sampling support. Only the next96 future
        # hours enter the author's shifted next-token objective, not outer labels.
        y_idx=batch['y_idx']
        temporal,static,static_cols,condition,weights,temporal_cols=self._create_windows(batch,step='train')
        condition=self._shard_multivariate_windows(condition);n=len(condition)
        need(n>0,'No valid fitting windows')
        size=self.windows_batch_size
        indices=(torch.randint(n,(size,),device=temporal.device) if n<size else torch.randperm(n,device=temporal.device)[:size])
        windows=self._sample_windows(windows_temporal=temporal,static=static,static_cols=static_cols,
            temporal_cols=temporal_cols,w_idxs=indices,final_condition=condition,sample_weight=weights)
        windows=self._normalization(windows=windows,y_idx=y_idx)
        iy,im,oy,om,_,_,_=self._parse_windows(batch,windows)
        target,mask=self.shifted_targets(iy,oy,im,om)
        if windows.get('sample_weight') is not None:mask=mask*windows['sample_weight']
        need(bool(mask.sum()>0),'Entire batch has no observed shifted targets')
        output=self.next_tokens(iy)
        loss=self.loss(y=target,y_hat=output,y_insample=iy,mask=mask)
        need(bool(torch.isfinite(loss)),'Nonfinite next-token loss')
        value=loss.detach().item()
        self.log('train_loss',value,batch_size=iy.size(0),prog_bar=False,on_epoch=True)
        self.train_trajectories.append((self.global_step,value))
        return loss

MODEL_FILENAME_DICT['autotimesforecast']=AutoTimesForecast

def make_model(family,*,steps=200,selection=True,callbacks=None,horizon=HORIZON,context=CONTEXT):
    return AutoTimesForecast(family=family,h=horizon,input_size=context,loss=MSE(),valid_loss=MSE(),
        max_steps=steps,learning_rate=.002,num_lr_decays=0,early_stop_patience_steps=3 if selection else -1,
        val_check_steps=min(25,steps),batch_size=8,valid_batch_size=8,windows_batch_size=16,
        inference_windows_batch_size=16,start_padding_enabled=False,training_data_availability_threshold=0.,
        step_size=24,scaler_type='standard',random_seed=20261009,alias=family,accelerator='gpu',devices=1,
        precision='32-true',enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
        logger=False,num_sanity_val_steps=0,gradient_clip_val=1.,callbacks=callbacks or [],
        dataloader_kwargs={'num_workers':0})
