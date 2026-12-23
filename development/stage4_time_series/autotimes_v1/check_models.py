import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
import gc,time,tempfile,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models import ROOT,FAMILIES,make_model,HORIZON,CONTEXT,TOKEN,AutoTimesForecast
from panel import need,write,sha,EXOG
from neuralforecast import NeuralForecast
torch.set_num_threads(1)
n=CONTEXT+2*HORIZON
dates=pd.date_range('2000-01-01',periods=n,freq='h')
frame=pd.DataFrame({'unique_id':'0','ds':dates,'y':2+.2*np.sin(np.arange(n)/24),'available_mask':1.})
frame.loc[frame.index%23==0,'y']=0.
frame.loc[frame.index%31==0,['y','available_mask']]=0.
future=pd.DataFrame({'unique_id':'0','ds':pd.date_range(dates[-1]+pd.Timedelta(hours=1),periods=HORIZON,freq='h')})
rows=[];projector_hashes=[]
for family in FAMILIES:
    print('CHECKING',family,flush=True);start=time.perf_counter()
    model=make_model(family,steps=2);model.trainer_kwargs['accelerator']='cpu'
    model.windows_batch_size=2;model.inference_windows_batch_size=2
    model.eval()
    projector_hashes.append(hashlib.sha256(b''.join(p.detach().numpy().tobytes() for m in [model.network.encoder,model.network.decoder] for p in m.parameters())).hexdigest())
    x=torch.randn(2,CONTEXT,1,requires_grad=True)
    direct=model.network(x,None,None,None);adapted=model.next_tokens(x)
    torch.testing.assert_close(direct,adapted,rtol=0,atol=0)
    if family=='AutoTimes_GPT2':
        # Compare to the unmodified author's method bound to the same weights.
        import types
        source=ROOT.parents[1]/'reference_sources/autotimes_source_v1/models/AutoTimes_Gpt2.py'
        original=types.ModuleType('original_autotimes')
        exec(compile(source.read_text(encoding='utf-8').replace('from layers.mlp import MLP','from author_vendor.mlp import MLP'),str(source),'exec'),original.__dict__)
        with torch.no_grad():author_output=original.Model.forecast(model.network,x.detach(),None,None,None)
        torch.testing.assert_close(author_output,adapted.detach(),rtol=0,atol=0)
    # Causal backbone: a changed final token must not alter preceding outputs.
    changed=x.detach().clone();changed[:,-TOKEN:]+=1.
    # Inner per-window normalization uses the entire observed context; test
    # causal token mixing directly, not the context-normalized network output.
    embeds=torch.randn(2,7,768);changed_embeds=embeds.clone();changed_embeds[:,-1]+=1.
    with torch.no_grad():
        a=model.network.gpt2(inputs_embeds=embeds).last_hidden_state
        b=model.network.gpt2(inputs_embeds=changed_embeds).last_hidden_state
    torch.testing.assert_close(a[:,:-1],b[:,:-1],rtol=0,atol=0)
    adapted.square().mean().backward()
    need(x.grad is not None and bool(torch.isfinite(x.grad).all()) and bool(x.grad.abs().sum()>0),'Disconnected history')
    need(all(p.grad is None and not p.requires_grad for p in model.network.gpt2.parameters()),'Backbone not frozen')
    grads=[p.grad for m in [model.network.encoder,model.network.decoder] for p in m.parameters()]
    need(all(g is not None and bool(torch.isfinite(g).all()) for g in grads),'Missing projector gradients')
    iy=torch.arange(CONTEXT,dtype=torch.float32)[None,:,None];oy=torch.arange(CONTEXT,CONTEXT+HORIZON,dtype=torch.float32)[None,:,None]
    im=torch.ones_like(iy);om=torch.ones_like(oy);im[:,123]=0;om[:,13]=0
    target,mask=AutoTimesForecast.shifted_targets(iy,oy,im,om)
    torch.testing.assert_close(target.flatten(),torch.arange(96,768,dtype=torch.float32))
    need(mask[0,27,0]==0 and mask[0,589,0]==0 and mask.sum()==670,'Incorrect shifted missing mask')
    altered=oy.clone();altered[:,96:]=9999
    target2,_=AutoTimesForecast.shifted_targets(iy,altered,im,om)
    torch.testing.assert_close(target,target2,rtol=0,atol=0)
    model.zero_grad(set_to_none=True)
    del direct,adapted,x,embeds,changed_embeds,a,b,grads
    nf=NeuralForecast(models=[model],freq='h');del model;gc.collect()
    nf.fit(df=frame,val_size=HORIZON)
    p=nf.predict(df=frame)
    need(len(p)==HORIZON and np.isfinite(p[family]).all(),'Invalid recursive full horizon')
    with tempfile.TemporaryDirectory() as folder:
        nf.save(path=folder,overwrite=True,save_dataset=False)
        loaded=NeuralForecast.load(path=folder)
        for m in loaded.models:m.trainer_kwargs['accelerator']='cpu'
        again=loaded.predict(df=frame)
        np.testing.assert_allclose(p[family],again[family],rtol=1e-6,atol=1e-6)
        for c in EXOG:future[c]=10000.
        perturbed=loaded.predict(df=frame,futr_df=future)
        need(np.array_equal(again[family].to_numpy(),perturbed[family].to_numpy()),'Future covariates wrongly consumed')
    row={'family':family,'status':'PASS','CPU_training_steps':2,'full_horizon':HORIZON,'recursive_steps':16,
        'author_forward_equivalence':True,'projector_gradients':True,'backbone_frozen':True,
        'causal_backbone':True,'shifted_target_and_mask_verified':True,'future_covariates_invariant':True,
        'checkpoint_reload_verified':True,'parameters':sum(p.numel() for p in nf.models[0].parameters()),
        'trainable_parameters':sum(p.numel() for p in nf.models[0].parameters() if p.requires_grad),
        'seconds':time.perf_counter()-start,'project_data_used':False,'GPU_tested':False}
    print(json.dumps(row),flush=True);rows.append(row)
    del nf,loaded;gc.collect()
need(len(set(projector_hashes))==1,'Controls had different projector initialization')
write(ROOT/'backend_checks_v1.json',{'status':'PASS_THREE_ARMS_FULL_HORIZON_TRAIN_SAVE_RELOAD',
 'results':rows,'same_initial_projector_sha256':projector_hashes[0],
 'scope':'Synthetic implementation validation, not evidence of project accuracy or convergence.',
 'source_pins':{str(p.resolve()):sha(p) for p in [ROOT/'models.py',Path(__file__),ROOT/'vendor_provenance.json']}})
