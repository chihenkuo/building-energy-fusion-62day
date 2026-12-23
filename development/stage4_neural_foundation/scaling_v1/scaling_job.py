import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='0'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['TABPFN_DISABLE_TELEMETRY']='1';os.environ['DO_NOT_TRACK']='1'
import argparse,time,traceback
import numpy as np
import pandas as pd
import pyarrow as pa
from common import *

def run(family,meter,size,out):
    out.mkdir(parents=True,exist_ok=False);timer=time.perf_counter()
    root=Path(__file__).resolve().parent/'prepared_v1';manifest=read(root/'manifest.json');verify(manifest['artifact_pins'])
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    dest=root/f'meter{meter}';xs={};ys={};meta={}
    for role in ['train','early','eval']:
        xs[role]=pd.read_parquet(dest/(role+'_features.parquet'));ys[role]=np.load(dest/(role+'_target.npy'),allow_pickle=False);meta[role]=pd.read_parquet(dest/(role+'_metadata.parquet'))
        if role=='train':xs[role]=xs[role].iloc[:size].reset_index(drop=True);ys[role]=ys[role][:size];meta[role]=meta[role].iloc[:size].reset_index(drop=True)
    roles_disjoint(meta);pre=Preprocessor().fit(xs['train']);arrays={r:pre.transform(x) for r,x in xs.items()}
    write(out/'preprocessing.json',pre.state())
    sys.path.insert(0,str(HERE/'gpu_v1'))
    from gpu_models import neural_fit,tree_fit,foundation_fit
    if family in ['mlp','resnet','ft_transformer','tabm']:pred,details=neural_fit(family,arrays,ys['train'],ys['early'],pre.cardinalities,out)
    elif family in ['lightgbm','xgboost']:pred,details=tree_fit(family,arrays,ys['train'],ys['early'],out)
    else:pred,details=foundation_fit(family,arrays,ys['train'],out)
    need(len(pred)==len(meta['eval']) and np.isfinite(pred).all(),'Invalid model output')
    frame=meta['eval'].copy();frame['prediction_log']=pred;frame.to_parquet(out/'predictions.parquet',index=False)
    score=metrics(ys['eval'],pred,meta['eval'],meta['train'])
    result={'status':'COMPLETE_GPU_NESTED_SCALING_DEVELOPMENT_JOB','family':family,'meter':meter,'train_rows':size,
        'early_rows':len(ys['early']),'evaluation_rows':len(pred),'seed':SEED,'metrics':score,'details':details,
        'wall_seconds':time.perf_counter()-timer,'cpu_threads':2,'GPU_used':True,'GPU_name':'NVIDIA GeForce RTX 3090','outer_targets_read':False,
        'full_data_validation':False,'predictions_sha256':sha(out/'predictions.parquet'),'model_artifact_bytes':sum(p.stat().st_size for p in out.iterdir() if p.name.startswith(('model.','context.')))}
    write(out/'result.json',result);print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--meter',type=int,required=True);p.add_argument('--size',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:run(a.family,a.meter,a.size,a.output)
    except Exception as e:
        if a.output.exists() and not (a.output/'failure.json').exists():write(a.output/'failure.json',{'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()})
        raise
