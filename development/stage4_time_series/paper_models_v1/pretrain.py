"""TimeMAE pretraining from complete historical windows, before selector/refit cutoff."""
import random,time
import numpy as np
import torch
from models import CONTEXT,EXOG
from panel import need,write

def pretrain(model,frame,cutoff,out,*,steps=200,device='cuda'):
    need((frame.ds<cutoff).all(),'Pretraining contains held-out timestamps')
    need(model.family=='TimeMAE_SSL','Wrong pretraining arm')
    random.seed(20261009);np.random.seed(20261009);torch.manual_seed(20261009)
    rng=np.random.default_rng(20261009)
    arrays=[];starts=[];counts=[]
    for uid,g in frame.groupby('unique_id',sort=False):
        g=g.sort_values('ds');mask=g.available_mask.to_numpy()>0
        candidate=np.arange(0,len(g)-CONTEXT+1,24)
        cumulative=np.r_[0,np.cumsum(mask)]
        valid=candidate[cumulative[candidate+CONTEXT]-cumulative[candidate]==CONTEXT]
        if len(valid):
            a=g[list(EXOG)+['y']].to_numpy(dtype='float32')
            need(np.isfinite(a).all(),'Nonfinite historical pretraining values')
            arrays.append(a);starts.append(valid);counts.append(len(valid))
    need(arrays,'No complete pretraining windows; do not substitute missing zeros')
    net=model.network.to(device);net.train()
    for a,b in zip(net.encoder.parameters(),net.momentum_encoder.parameters()):
        need(a.data_ptr()!=b.data_ptr(),'EMA teacher aliases student')
    optimizer=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001,weight_decay=.01)
    cumulative=np.cumsum(counts);history=[];started=time.perf_counter()
    for step in range(1,steps+1):
        sampled=rng.integers(0,cumulative[-1],size=16);batch=[]
        for k in sampled:
            i=int(np.searchsorted(cumulative,k,side='right'));j=int(k-(cumulative[i-1] if i else 0))
            t=starts[i][j];batch.append(arrays[i][t:t+CONTEXT])
        x=torch.as_tensor(np.stack(batch),device=device)
        # Complete windows: every energy value is observed, including genuine zero.
        x=(x-x.mean(1,keepdim=True))/(x.std(1,keepdim=True,unbiased=False)+1e-6)
        optimizer.zero_grad(set_to_none=True)
        (target,pred),(logits,tokens)=net.pretrain_forward(x)
        mse=torch.nn.functional.mse_loss(pred,target)
        ce=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),tokens.reshape(-1),label_smoothing=.2)
        loss=5*mse+ce
        need(bool(torch.isfinite(loss)),'Nonfinite TimeMAE pretraining loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step();net.momentum_update()
        if step==1 or step%25==0 or step==steps:
            row={'step':step,'loss':float(loss.detach().cpu()),'mrr_mse':float(mse.detach().cpu()),'mcc_ce':float(ce.detach().cpu())}
            history.append(row);print('TIMEMAE_SSL',row,flush=True)
    report={'status':'COMPLETE_PAST_ONLY_TIMEMAE_PRETRAINING','steps':steps,'seconds':time.perf_counter()-started,
        'cutoff_exclusive':str(cutoff),'max_input_timestamp':str(frame.ds.max()),'rows':len(frame),
        'series_with_complete_windows':len(arrays),'complete_windows':int(sum(counts)),
        'window_hours':CONTEXT,'window_stride_hours':24,'mask_ratio':.6,
        'loss':'5 * masked representation MSE + masked codeword cross entropy, label smoothing0.2',
        'teacher':'Independent copied encoder; EMA0.99; no shared parameter storage',
        'missing_data':'Only fully observed energy windows; coverage differs from supervised masked-loss support.',
        'future_labels_read':False,'curve':history}
    if out is not None:write(out,report)
    net.cpu()
    return report
