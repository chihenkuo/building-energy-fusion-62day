"""Explicit CPU adapters; use official TabM/FT-Transformer/TFM implementations."""
import copy
import time
import numpy as np
import torch
from torch import nn
from common import HERE, SEED, need, write

class DenseNet(nn.Module):
    def __init__(self,n_num,cards,residual=False):
        super().__init__();self.residual=residual
        dims=[min(16,max(2,int(c**0.5))) for c in cards]
        self.emb=nn.ModuleList([nn.Embedding(c,d,padding_idx=0) for c,d in zip(cards,dims)])
        self.input=nn.Linear(n_num+sum(dims),128)
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,128)) for _ in range(3)]) if residual else nn.ModuleList([nn.Sequential(nn.Linear(128,128),nn.ReLU(),nn.Dropout(.1)) for _ in range(2)])
        self.output=nn.Linear(128,1)
    def forward(self,n,c):
        x=torch.relu(self.input(torch.cat([n]+[e(c[:,i]) for i,e in enumerate(self.emb)],dim=1)))
        for block in self.blocks: x=x+block(x) if self.residual else block(x)
        return self.output(x)

def make_neural(family,n_num,cards):
    if family in ['mlp','resnet']: return DenseNet(n_num,cards,family=='resnet')
    if family=='tabm':
        from tabm import TabM
        return TabM.make(n_num_features=n_num,cat_cardinalities=cards,d_out=1,k=16,n_blocks=3,d_block=128,dropout=.1)
    if family=='ft_transformer':
        from rtdl_revisiting_models import FTTransformer
        return FTTransformer(n_cont_features=n_num,cat_cardinalities=cards,d_out=1,n_blocks=2,d_block=32,
            attention_n_heads=4,attention_dropout=.1,ffn_d_hidden_multiplier=4/3,ffn_dropout=.1,residual_dropout=0.)
    raise ValueError(family)

def neural_fit(family,arrays,y,early_y,cards,out,max_epochs=80,patience=10):
    torch.manual_seed(SEED);torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    model=make_neural(family,arrays['train'][0].shape[1],cards).cpu()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    mean=float(y.mean());std=max(float(y.std()),1e-6);target=torch.tensor((y-mean)/std)
    tensors={k:(torch.from_numpy(n),torch.from_numpy(c)) for k,(n,c) in arrays.items()}
    batch=64 if family=='ft_transformer' else 256
    def predict(role):
        model.eval();pred=[]
        with torch.inference_mode():
            for start in range(0,len(tensors[role][0]),batch):
                raw=model(*(v[start:start+batch] for v in tensors[role]))
                if raw.ndim==3: raw=raw.mean(dim=1)
                pred.append(raw[:,0].numpy()*std+mean)
        return np.maximum(np.concatenate(pred),0)
    curve=[];best=float('inf');best_epoch=0;best_state=None;timer=time.perf_counter()
    for epoch in range(1,max_epochs+1):
        model.train();order=torch.randperm(len(y));running=0
        for start in range(0,len(y),batch):
            idx=order[start:start+batch];raw=model(*(v[idx] for v in tensors['train']))
            truth=target[idx].reshape((-1,)+(1,)*(raw.ndim-1))
            # TabM members learn independently; inference averages predictions.
            loss=((raw-truth)**2).mean();need(torch.isfinite(loss).item(),'Nonfinite neural loss')
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            running+=float(loss.detach())*len(idx)
        ep=predict('early');score=float(np.sqrt(np.mean((ep.astype('float64')-early_y)**2)))
        curve.append({'epoch':epoch,'train_standardized_mse':running/len(y),'early_rmsle':score})
        if score<best:
            best=score;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
        print(f'{family} epoch={epoch} early_rmsle={score:.6f}',flush=True)
        if epoch-best_epoch>=patience: break
    need(best_state is not None,'No finite checkpoint');model.load_state_dict(best_state)
    torch.save({'family':family,'state_dict':best_state,'n_num':arrays['train'][0].shape[1],
        'cardinalities':cards,'target_mean':mean,'target_std':std,'best_epoch':best_epoch},out/'model.pt')
    # Validate serialization, rather than assuming torch.save succeeded.
    loaded=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
    for k,v in best_state.items(): need(torch.equal(v,loaded['state_dict'][k]),'Changed serialized checkpoint')
    write(out/'training_curve.json',curve)
    fit_seconds=time.perf_counter()-timer;timer=time.perf_counter();pred=predict('eval')
    return pred,{'best_epoch':best_epoch,'epochs_run':len(curve),'cap_binding':len(curve)==max_epochs,
        'early_rmsle':best,'parameter_count':sum(p.numel() for p in model.parameters()),
        'fit_and_validation_seconds':fit_seconds,'prediction_seconds':time.perf_counter()-timer,'checkpoint_roundtrip_exact':True}

def mixed_frame(pair):
    import pandas as pd
    n,c=pair;d=pd.DataFrame(n,columns=[f'n{i}' for i in range(n.shape[1])])
    for i in range(c.shape[1]):d[f'c{i}']=pd.Categorical(c[:,i])
    return d

def tree_fit(family,arrays,y,early_y,out):
    train=mixed_frame(arrays['train']);early=mixed_frame(arrays['early']);ev=mixed_frame(arrays['eval'])
    # Match train categorical vocabulary across roles, including unknown bucket0.
    for c in train.select_dtypes('category').columns:
        cats=sorted(set(train[c].astype(int))|{0})
        for frame in [train,early,ev]: frame[c]=__import__('pandas').Categorical(frame[c].astype(int),categories=cats)
    timer=time.perf_counter()
    if family=='lightgbm':
        import lightgbm as lgb
        model=lgb.LGBMRegressor(n_estimators=1200,num_leaves=127,learning_rate=.05,n_jobs=2,verbosity=-1,random_state=SEED)
        model.fit(train,y,eval_set=[(early,early_y)],callbacks=[lgb.early_stopping(60,verbose=False)])
        best=int(model.best_iteration_)
        path=out/'model.txt';path.write_text(model.booster_.model_to_string(num_iteration=best),encoding='utf-8')
        restored=lgb.Booster(model_str=path.read_text(encoding='utf-8'))
        np.testing.assert_allclose(restored.predict(ev.iloc[:256],num_threads=2),model.predict(ev.iloc[:256]),rtol=0,atol=1e-12)
        write(out/'serialization_check.json',{'unicode_path':str(path),'reloaded_prediction_parity':True,'rows':min(256,len(ev))})
    else:
        import xgboost as xgb
        # XGB2.0 pandas3 category compatibility is avoided by explicit codes.
        for frame in [train,early,ev]:
            for c in frame.select_dtypes('category').columns:frame[c]=frame[c].cat.codes.astype('float32')
        model=xgb.train({'max_depth':6,'eta':.05,'nthread':2,'tree_method':'hist','seed':SEED,'objective':'reg:squarederror','eval_metric':'rmse'},
            xgb.DMatrix(train.to_numpy(),label=y,nthread=2),num_boost_round=1200,
            evals=[(xgb.DMatrix(early.to_numpy(),label=early_y,nthread=2),'early')],early_stopping_rounds=60,verbose_eval=False)
        model.save_model(out/'model.json');best=int(model.best_iteration)+1;ev=xgb.DMatrix(ev.to_numpy(),nthread=2)
    elapsed=time.perf_counter()-timer;timer=time.perf_counter()
    pred=np.maximum(model.predict(ev,iteration_range=(0,best)) if family=='xgboost' else model.predict(ev),0)
    return pred,{'selected_rounds':best,'fit_and_validation_seconds':elapsed,'prediction_seconds':time.perf_counter()-timer}

def foundation_fit(family,arrays,y,out):
    torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    timer=time.perf_counter();n,c=arrays['train'];ne,ce=arrays['eval']
    if family=='tabfm':
        from tabfm import TabFMRegressor,tabfm_v1_0_0_pytorch
        base=tabfm_v1_0_0_pytorch.load(model_type='regression',checkpoint_path=str(HERE/'weights/tabfm'),device='cpu',dtype=torch.float32)
        model=TabFMRegressor(model=base,n_estimators=1,max_num_rows=len(y),use_amp=False,batch_size=1,random_state=SEED,cache_context=True,maybe_quantize_kv_cache=False)
        train=mixed_frame(arrays['train']);test=mixed_frame(arrays['eval'])
        for f in [train,test]:
            for col in f.select_dtypes('category').columns:f[col]=f[col].astype(str)
    elif family=='tabicl':
        from tabicl import TabICLRegressor
        model=TabICLRegressor(n_estimators=1,model_path=str(HERE/'weights/tabicl/tabicl-regressor-v2-20260212.ckpt'),allow_auto_download=False,
            device='cpu',use_amp=False,use_fa3=False,n_jobs=1,random_state=SEED,kv_cache=True)
        train=np.column_stack([n,c]).astype('float32');test=np.column_stack([ne,ce]).astype('float32')
    elif family=='tabpfn_v2':
        from tabpfn import TabPFNRegressor
        model=TabPFNRegressor(n_estimators=1,model_path=str(HERE/'weights/tabpfn_v2/tabpfn-v2-regressor.ckpt'),device='cpu',n_jobs=1,
            random_state=SEED,categorical_features_indices=list(range(n.shape[1],n.shape[1]+c.shape[1])),inference_precision=torch.float32)
        train=np.column_stack([n,c]).astype('float32');test=np.column_stack([ne,ce]).astype('float32')
    else:raise ValueError(family)
    model.fit(train,y);elapsed=time.perf_counter()-timer;timer=time.perf_counter();parts=[]
    for start in range(0,len(test),64):
        batch=test.iloc[start:start+64] if hasattr(test,'iloc') else test[start:start+64]
        parts.append(np.asarray(model.predict(batch)).reshape(-1))
        print(f'{family} predictions {min(start+64,len(test))}/{len(test)}',flush=True)
    # ICL context + exact weights + preprocessing are the reproducible model artifact.
    np.savez_compressed(out/'context.npz',numerical=n,categorical=c,target=y)
    return np.maximum(np.concatenate(parts),0),{'context_rows':len(y),'n_estimators':1,'weight_initialization_and_context_fit_seconds':elapsed,
        'prediction_seconds':time.perf_counter()-timer,'fine_tuning':False,'compute_dtype':'float32'}
