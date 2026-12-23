import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
os.environ.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',PYTHONUTF8='1')
import sys,argparse,traceback,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
import sequence_models_v2 as base
import sequence_job_v2 as worker
from models import make_model,FAMILIES

def run(family,meter,panel,out):
    from neuralforecast import NeuralForecast
    import torch
    base.make_model=make_model
    from training import train_predict as original
    def train(family,frame,future,out):
        pred,detail=original(family,frame,future,out)
        gc.collect();torch.cuda.empty_cache()
        restored=NeuralForecast.load(path=str(out/'model'))
        for m in restored.models:m.trainer_kwargs.update(accelerator='gpu',devices=1,logger=False,enable_progress_bar=False)
        again=restored.predict(df=frame,futr_df=future)
        left=pred.sort_values(['unique_id','ds']).reset_index(drop=True)
        right=again.sort_values(['unique_id','ds']).reset_index(drop=True)
        pd.testing.assert_frame_equal(left[['unique_id','ds']],right[['unique_id','ds']])
        np.testing.assert_allclose(left.prediction_log,right[family],rtol=1e-5,atol=1e-5)
        detail.update(checkpoint_reload_prediction_verified=True,
            checkpoint_reload_max_abs_difference=float(np.max(np.abs(left.prediction_log.to_numpy()-right[family].to_numpy()))),
            implementation='Pinned author AutoTimes GPT2, frozen backbone, trained two-layer MLP tokenizer/detokenizer; random-frozen and no-LM controls',
            training_budget='200 selector updates maximum, same preceding62day full recursive forecast validation; refit selected step count',
            objective='Masked shifted96hour next-token prediction across672hour context',
            adaptation='No timestamp embeddings, matching author GPT2 script; common1488hour training-window support; masked outer scaling plus author inner normalization; constant LR0.002 instead of author ten-epoch cosine schedule',
            pretraining='openai-community/gpt2 revision607a30d783dfa663caf39e06633721c8d4cfcd7e' if family=='AutoTimes_GPT2' else 'No pretrained weights in predictive backbone',
            future_covariates=[],historical_covariates=[])
        return pred,detail
    worker.train_predict=train
    worker.run(family,meter,panel,out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=FAMILIES,required=True)
    p.add_argument('--meter',type=int,required=True);p.add_argument('--panel',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:run(a.family,a.meter,a.panel,a.output)
    except Exception as e:
        if a.output.exists():write(a.output/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()})
        raise
