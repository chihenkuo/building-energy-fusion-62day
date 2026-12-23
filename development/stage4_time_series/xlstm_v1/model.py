"""Official xLSTM mLSTM backbone, direct project forecast and matched neural budget."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor/xlstm_official'))
sys.path.insert(0,str(ROOT.parent))
from panel import CONTEXT,HORIZON,EXOG

FAMILY='xLSTM_mLSTM'

def make_model(family=FAMILY, *, steps=200, selection=True, callbacks=None,
               horizon=HORIZON, context=CONTEXT):
    if family!=FAMILY:raise ValueError('Unexpected family')
    from neuralforecast.models import xLSTM
    from neuralforecast.losses.pytorch import MSE
    return xLSTM(h=horizon,input_size=context,backbone='mLSTM',
        encoder_n_blocks=2,encoder_hidden_size=64,decoder_hidden_size=64,decoder_layers=2,
        futr_exog_list=list(EXOG),loss=MSE(),valid_loss=MSE(),max_steps=steps,
        learning_rate=.001,num_lr_decays=0,early_stop_patience_steps=3 if selection else -1,
        val_check_steps=min(25,steps),batch_size=8,valid_batch_size=8,windows_batch_size=16,
        inference_windows_batch_size=16,start_padding_enabled=False,
        training_data_availability_threshold=0.,step_size=24,scaler_type='standard',
        random_seed=20261009,alias=FAMILY,accelerator='gpu',devices=1,precision='32-true',
        enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
        logger=False,num_sanity_val_steps=0,gradient_clip_val=1.,callbacks=callbacks or [],
        dataloader_kwargs={'num_workers':0})
