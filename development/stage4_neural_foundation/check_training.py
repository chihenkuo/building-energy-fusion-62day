"""Run only after the existing project CPU lane is free. Synthetic data only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import tempfile
import numpy as np
from common import *
from models import neural_fit

def main():
    rng=np.random.default_rng(SEED);rows=256;arrays={}
    for r in ['train','early','eval']:arrays[r]=(rng.normal(size=(rows,5)).astype('float32'),rng.integers(0,3,size=(rows,2),dtype='int64'))
    y={r:(2+.2*pair[0][:,0]+.1*pair[1][:,0]).astype('float32') for r,pair in arrays.items()}
    results=[]
    with tempfile.TemporaryDirectory() as td:
        for family in ['mlp','resnet','ft_transformer','tabm']:
            out=Path(td)/family;out.mkdir();pred,receipt=neural_fit(family,arrays,y['train'],y['early'],[3,3],out,max_epochs=12,patience=6)
            need(pred.shape==(rows,) and np.isfinite(pred).all(),'Invalid synthetic predictions')
            curve=read(out/'training_curve.json')
            need(min(x['early_rmsle'] for x in curve)<=curve[0]['early_rmsle'],'Early-stop minimum mismatch')
            need(curve[-1]['train_standardized_mse']<curve[0]['train_standardized_mse'],'Optimizer failed to learn synthetic signal')
            results.append({'family':family,'synthetic_eval_rmsle':float(np.sqrt(np.mean((y['eval']-pred)**2))),'receipt':receipt})
    write(HERE/'supervision_v1/training_checks.json',{'status':'PASS_FOUR_SYNTHETIC_NEURAL_TRAINING_CHECKS','results':results,'synthetic_fits':4,'project_fits':0})

if __name__=='__main__':main()
