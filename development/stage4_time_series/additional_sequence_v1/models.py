import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import HORIZON,CONTEXT,EXOG
from xlstm_v1.model import make_model as make_xlstm
FAMILIES=['xLSTM_mLSTM','TimesNet']

def make_model(family, *, steps=200, selection=True, callbacks=None,horizon=HORIZON,context=CONTEXT):
    if family=='xLSTM_mLSTM':
        return make_xlstm(family,steps=steps,selection=selection,callbacks=callbacks,horizon=horizon,context=context)
    if family!='TimesNet':raise ValueError(family)
    from neuralforecast.models import TimesNet
    from neuralforecast.losses.pytorch import MSE
    return TimesNet(h=horizon,input_size=context,hidden_size=64,conv_hidden_size=64,
        top_k=5,num_kernels=6,encoder_layers=2,dropout=.1,futr_exog_list=list(EXOG),
        loss=MSE(),valid_loss=MSE(),max_steps=steps,learning_rate=.001,num_lr_decays=0,
        early_stop_patience_steps=3 if selection else -1,val_check_steps=min(25,steps),
        batch_size=8,valid_batch_size=8,windows_batch_size=16,inference_windows_batch_size=16,
        start_padding_enabled=False,training_data_availability_threshold=0.,step_size=24,
        scaler_type='standard',random_seed=20261009,alias=family,accelerator='gpu',devices=1,
        precision='32-true',enable_checkpointing=False,enable_progress_bar=False,
        enable_model_summary=False,logger=False,num_sanity_val_steps=0,gradient_clip_val=1.,
        callbacks=callbacks or [],dataloader_kwargs={'num_workers':0})
