import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='2'
os.environ.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',PYTHONUTF8='1')
import sys,argparse,traceback,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
import sequence_models_v2 as base
import sequence_job_v2 as worker
from conditioning import configure,recipe,ARMS


def run(arm,family,meter,panel,out):
    from neuralforecast import NeuralForecast
    import torch
    factory=base.make_model
    base.make_model=lambda *args,**kw:configure(factory(*args,**kw),arm)
    original_train=base.train_predict
    def train(family,frame,future,out):
        predictions,details=original_train(family,frame,future,out)
        gc.collect();torch.cuda.empty_cache()
        write(out/'conditioning_recipe.json',recipe(arm))
        restored=NeuralForecast.load(path=str(out/'model'))
        for model in restored.models:
            configure(model,arm)
            model.trainer_kwargs.update(accelerator='gpu',devices=1,logger=False,enable_progress_bar=False)
        again=restored.predict(df=frame,futr_df=future if family not in ['DLinear','PatchTST'] else None)
        left=predictions.sort_values(['unique_id','ds']).reset_index(drop=True)
        right=again.sort_values(['unique_id','ds']).reset_index(drop=True)
        pd.testing.assert_frame_equal(left[['unique_id','ds']],right[['unique_id','ds']])
        np.testing.assert_allclose(left.prediction_log,right[family],rtol=1e-5,atol=1e-5)
        details.update(conditioning=recipe(arm),checkpoint_reload_prediction_verified=True,
                       checkpoint_reload_max_abs_difference=float(np.max(np.abs(left.prediction_log.to_numpy()-right[family].to_numpy()))))
        details['missing_inputs']=recipe(arm)['missing_inputs']
        return predictions,details
    worker.train_predict=train
    worker.run(family,meter,panel,out)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--arm',choices=ARMS[1:],required=True);a.add_argument('--family',choices=base.FAMILIES[:6],required=True)
    a.add_argument('--meter',type=int,required=True);a.add_argument('--panel',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args()
    try:run(args.arm,args.family,args.meter,args.panel,args.output)
    except Exception as e:
        if args.output.exists():write(args.output/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()})
        raise
