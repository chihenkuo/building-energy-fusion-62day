"""Prediction-only worker: evaluation labels are never loaded."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys,time,argparse,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent;NF=ROOT.parent
sys.path.insert(0,str(NF));sys.path.insert(0,str(NF/'cpu_recovery_v2'))
from common import *
from models_v2 import neural_fit,tree_fit,mixed_frame
import lightgbm as lgb

def probability_fit(arrays,y,early,out,cap=1200):
    frames={r:mixed_frame(x) for r,x in arrays.items()}
    for col in frames['train'].select_dtypes('category').columns:
        cats=sorted(set(frames['train'][col].astype(int))|{0})
        for f in frames.values():f[col]=pd.Categorical(f[col].astype(int),categories=cats)
    model=lgb.LGBMClassifier(n_estimators=cap,num_leaves=127,learning_rate=.05,n_jobs=2,verbosity=-1,random_state=SEED)
    model.fit(frames['train'],(y>0).astype(int),eval_set=[(frames['early'],(early>0).astype(int))],eval_metric='binary_logloss',callbacks=[lgb.early_stopping(60,verbose=False)])
    path=out/'model.txt';path.write_text(model.booster_.model_to_string(),encoding='utf-8')
    probability=model.predict_proba(frames['eval'])[:,1]
    restored=lgb.Booster(model_str=path.read_text(encoding='utf-8'))
    np.testing.assert_allclose(restored.predict(frames['eval'],num_threads=2),probability,rtol=0,atol=1e-12)
    need(np.isfinite(probability).all() and ((probability>=0)&(probability<=1)).all(),'Invalid probability')
    return probability,{'selected_rounds':int(model.best_iteration_),'calibration':'Uncalibrated predicted probability; no threshold optimization.','reloaded_prediction_parity':True}

def conditional_arrays(arrays,y,early):
    masks={'train':y>0,'early':early>0}
    need(all(m.any() for m in masks.values()),'Empty positive subset')
    return {role:tuple(a[masks[role]] for a in pair) if role in masks else pair for role,pair in arrays.items()}

def combine(full,positive,positive_tree,probability,tree):
    for a in [full,positive,positive_tree,probability,tree]:need(np.isfinite(a).all() and np.asarray(a).shape==full.shape,'Invalid component')
    need(((probability>=0)&(probability<=1)).all(),'Invalid probability bounds')
    return {'tabm_cpu':full,'tabm_positive_ungated':positive,'lgb_positive_ungated':positive_tree,
            'hurdle_tabm':probability*positive,'hurdle_lgb':probability*positive_tree,'half_lgb_tabm':.5*(tree+full)}

def run(meter,out):
    for k,v in read(ROOT/'release.json')['versions'].items():need(importlib.metadata.version(k)==v,'Changed worker package '+k)
    out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();base=NF/'scaling_v1/prepared_v1'/f'meter{meter}'
    x={r:pd.read_parquet(base/(r+'_features.parquet')) for r in ['train','early','eval']}
    meta={r:pd.read_parquet(base/(r+'_metadata.parquet')) for r in x};roles_disjoint(meta)
    y=np.load(base/'train_target.npy');early=np.load(base/'early_target.npy')
    need(len(y)==65536 and len(early)==1024 and len(meta['eval'])==2048,'Wrong sample size')
    pre=Preprocessor().fit(x['train']);arrays={r:pre.transform(f) for r,f in x.items()};write(out/'preprocessing.json',pre.state())
    details={}
    for name in ['occurrence','tabm_all','tabm_positive','lgb_positive']:(out/name).mkdir()
    probability,details['occurrence']=probability_fit(arrays,y,early,out/'occurrence')
    full,details['tabm_all']=neural_fit('tabm',arrays,y,early,pre.cardinalities,out/'tabm_all')
    positive_arrays=conditional_arrays(arrays,y,early)
    positive,details['tabm_positive']=neural_fit('tabm',positive_arrays,y[y>0],early[early>0],pre.cardinalities,out/'tabm_positive')
    positive_tree,details['lgb_positive']=tree_fit('lightgbm',positive_arrays,y[y>0],early[early>0],out/'lgb_positive')
    prior=NF/'cpu_recovery_v2/scaling'/f'lightgbm_n65536_meter{meter}'
    old=read(prior/'result.json');need(sha(prior/'predictions.parquet')==old['predictions_sha256'],'Changed tree control')
    tree=pd.read_parquet(prior/'predictions.parquet');pd.testing.assert_frame_equal(tree[meta['eval'].columns],meta['eval'])
    frame=meta['eval'].copy();frame['probability_positive']=probability
    for name,p in combine(full,positive,positive_tree,probability,tree.prediction_log.to_numpy()).items():frame[name]=p
    frame.to_parquet(out/'predictions.parquet',index=False)
    write(out/'result.json',{'status':'COMPLETE_SIX_NEURAL_HURDLE_DEVELOPMENT_PREDICTIONS','meter':meter,'new_fits':4,'details':details,'wall_seconds':time.perf_counter()-started,'train_rows':len(y),'early_rows':len(early),'train_positive':int((y>0).sum()),'early_positive':int((early>0).sum()),'predictions_sha256':sha(out/'predictions.parquet'),'evaluation_targets_read':False,'outer_targets_read':False,'GPU_used':False,'CPU_threads':2,'seed':SEED})
    print('COMPLETE',meter,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--meter',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.meter,a.output)
