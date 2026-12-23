import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1',PYTHONUTF8='1')
import sys,argparse,traceback,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
import sequence_models_v2 as base
import sequence_job_cpu as worker
from models import make_model,FAMILIES

def run(family,meter,panel,out):
    from neuralforecast import NeuralForecast
    import torch
    base.make_model=make_model
    original=base.train_predict
    def train(family,frame,future,out):
        pred,detail=original(family,frame,future,out)
        gc.collect();torch.cuda.empty_cache()
        restored=NeuralForecast.load(path=str(out/'model'))
        for m in restored.models:m.trainer_kwargs.update(accelerator='cpu',devices=1,logger=False,enable_progress_bar=False)
        again=restored.predict(df=frame,futr_df=future)
        left=pred.sort_values(['unique_id','ds']).reset_index(drop=True)
        right=again.sort_values(['unique_id','ds']).reset_index(drop=True)
        pd.testing.assert_frame_equal(left[['unique_id','ds']],right[['unique_id','ds']])
        np.testing.assert_allclose(left.prediction_log,right[family],rtol=1e-5,atol=1e-5)
        detail.update(checkpoint_reload_prediction_verified=True,
            checkpoint_reload_max_abs_difference=float(np.max(np.abs(left.prediction_log.to_numpy()-right[family].to_numpy()))),
            implementation='TimeXL-inspired numeric regression adaptation' if family=='TimeXLNumAdapt' else 'Matched CNN regression control',
            training_budget='200 selector steps maximum; refit preceding-validation selected step count; single seed')
        detail.update(target_scale_floor=0.1, target_floor_applied_on_reload=True, future_covariates=[],historical_covariates=list(EXOG),full_TimeXL_reproduction=False,
            text_used=False,LLM_used=False,prototype_regularizers=False,prototype_projection=False,
            exogenous_contract='Historical EXOG10 plus energy, target-channel masked MSE; no future covariates.',
            adaptation='Author tanh convolutions4/8, channels32;20 non-class-associated prototypes per kernel; normalized Gaussian reconstruction;24 time bins; nonnegative softplus linear head. MSE only; no multimodal or LLM stages.')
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
