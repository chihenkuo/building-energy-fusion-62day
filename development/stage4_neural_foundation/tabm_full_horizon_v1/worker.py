"""Reload frozen models; seven predictions, without access to target arrays."""
from protocol import *
import argparse,time,importlib.metadata
import numpy as np,pandas as pd,torch,lightgbm as lgb,pyarrow.parquet as pq
sys.path.insert(0,str(NF/'cpu_recovery_v2'))
from models_v2 import make_neural,mixed_frame
torch.set_num_threads(2);torch.set_num_interop_threads(1)
def main(meter):
    release=read(H/'release.json')
    for k,v in release['versions'].items():need(importlib.metadata.version(k)==v,'Package version changed '+k)
    verify({p:h for p,h in release['pins'].items() if not any(str(c)==p for c in CACHES)})
    prepared=read(H/'prepared/completion.json');need(prepared['release_sha256']==sha(H/'release.json'),'Wrong preparation')
    base=H/'prepared'/f'meter{meter}';verify({p:h for p,h in prepared['pins'].items() if Path(p).parent==base})
    root=NF/'tabm_hurdle_v1/runs'/f'meter{meter}';tree=NF/'cpu_recovery_v2/scaling'/f'lightgbm_n65536_meter{meter}'
    pre=Preprocessor();s=read(root/'preprocessing.json')
    pre.columns=s['columns'];pre.cats=s['categoricals'];pre.nums=s['numericals'];pre.vocab=s['vocab']
    for k in ['median','mean','std']:setattr(pre,k,np.array(s[k],dtype='float32'))
    boosters={name:lgb.Booster(model_str=path.read_text(encoding='utf8')) for name,path in [('lgb_all',tree/'model.txt'),('occurrence',root/'occurrence/model.txt'),('lgb_positive_ungated',root/'lgb_positive/model.txt')]}
    networks={}
    for name,folder in [('tabm_cpu','tabm_all'),('tabm_positive_ungated','tabm_positive')]:
        loaded=torch.load(root/folder/'model.pt',map_location='cpu',weights_only=True);need(loaded['family']=='tabm','Wrong checkpoint')
        model=make_neural('tabm',loaded['n_num'],loaded['cardinalities']).cpu();model.load_state_dict(loaded['state_dict'],strict=True);model.eval();networks[name]=(model,loaded)
    def predict(x):
        arrays=pre.transform(x);out={}
        for name,booster in boosters.items():
            f=mixed_frame(arrays);cols=list(f.select_dtypes('category'))
            need(len(cols)==len(booster.pandas_categorical),'Bad categorical count')
            for c,values in zip(cols,booster.pandas_categorical):f[c]=pd.Categorical(f[c].astype(int),categories=values)
            out[name]=np.maximum(booster.predict(f,num_threads=2),0)
        tensors=tuple(torch.from_numpy(v) for v in arrays)
        with torch.inference_mode():
            for name,(model,loaded) in networks.items():
                parts=[]
                for i in range(0,len(x),256):
                    raw=model(*(v[i:i+256] for v in tensors)).mean(dim=1)
                    parts.append(raw[:,0].numpy()*loaded['target_std']+loaded['target_mean'])
                out[name]=np.maximum(np.concatenate(parts),0)
        need(((out['occurrence']>=0)&(out['occurrence']<=1)).all(),'Invalid occurrence probability')
        out['half_lgb_tabm']=.5*(out['lgb_all']+out['tabm_cpu'])
        out['hurdle_tabm']=out['occurrence']*out['tabm_positive_ungated']
        out['hurdle_lgb']=out['occurrence']*out['lgb_positive_ungated']
        return {k:out[k] for k in ARMS}
    sample=NF/'scaling_v1/prepared_v1'/f'meter{meter}';expected=pd.read_parquet(root/'predictions.parquet');old_tree=pd.read_parquet(tree/'predictions.parquet')
    sample_predictions=predict(pd.read_parquet(sample/'eval_features.parquet'));errors={}
    for name,value in sample_predictions.items():
        truth=old_tree.prediction_log.to_numpy() if name=='lgb_all' else expected[name].to_numpy()
        np.testing.assert_allclose(value,truth,rtol=1e-7,atol=1e-7);errors[name]=float(np.max(np.abs(value-truth)))
    dest=H/'predictions'/f'meter{meter}';dest.mkdir(parents=True,exist_ok=False);meta=pd.read_parquet(base/'metadata.parquet');pieces=[];start=0;timer=time.perf_counter()
    for batch in pq.ParquetFile(base/'features.parquet').iter_batches(batch_size=32768,use_threads=False):
        x=batch.to_pandas();frame=meta.iloc[start:start+len(x)].reset_index(drop=True).copy()
        for k,v in predict(x).items():need(np.isfinite(v).all() and (v>=0).all(),'Invalid prediction');frame[k]=v.astype('float64')
        pieces.append(frame);start+=len(x);event('PREDICTION_PROGRESS',meter=meter,rows=start,total=len(meta))
    need(start==len(meta),'Incomplete predictions');out=pd.concat(pieces,ignore_index=True)
    pd.testing.assert_frame_equal(out[meta.columns],meta)
    positions=pd.Index(out.original_row_id).get_indexer(expected.original_row_id);need((positions>=0).all(),'Full predictions lost sample IDs')
    full_errors={}
    for name in ARMS:
        truth=old_tree.prediction_log.to_numpy() if name=='lgb_all' else expected[name].to_numpy()
        value=out[name].to_numpy()[positions]
        np.testing.assert_allclose(value,truth,rtol=1e-6,atol=1e-6);full_errors[name]=float(np.max(np.abs(value-truth)))
    out.to_parquet(dest/'predictions.parquet',index=False)
    write(dest/'completion.json',{'status':'PASS_FULL_HORIZON_PREDICTIONS_AND_7_REPLAYS','meter':meter,'rows':len(out),'sample_replay_max_abs':errors,'full_batch_sample_replay_max_abs':full_errors,'release_sha256':sha(H/'release.json'),'predictions_sha256':sha(dest/'predictions.parquet'),'seconds':time.perf_counter()-timer,'target_arrays_read':False,'new_fits':0})
    event('METER_PREDICTIONS_COMPLETE',meter=meter,rows=len(out))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--meter',type=int,choices=range(4),required=True);main(parser.parse_args().meter)
