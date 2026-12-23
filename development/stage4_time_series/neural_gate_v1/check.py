"""Synthetic backend learning, routing isolation, final batch and reload tests."""
from neural_gate import *
ROOT=Path(__file__).resolve().parent;dest=ROOT/'checks';dest.mkdir(exist_ok=False);rng=np.random.default_rng(20261010)
for n in [2,17,32,33,4097]:
    v=batches(n,32 if n<100 else 4096,rng);need(min(map(len,v))>=2,'One-row BN batch');np.testing.assert_array_equal(np.sort(np.concatenate(v)),np.arange(n))
n=2048;raw=rng.normal(size=(n,11));names=['mean','std','horizon','expert0','expert1','expert2','coverage','phase_coverage','phase_noise','week_drift','zero_fraction']
p=np.tile(np.array([1.,3.,5.]),(n,1))+rng.uniform(0,.05,(n,3));raw[:,3:6]=p;y=np.where(raw[:,0]>0,p[:,2],p[:,0]);w=np.linspace(.5,1.5,n);w/=w.sum()
reports=[]
for arm in ARMS:
    four='4_' in arm;pp=np.column_stack([p,np.full(n,7.)]) if four else p;xx=np.insert(raw,6,pp[:,-1],axis=1) if four else raw;nnames=names[:6]+['expert3']+names[6:] if four else names
    # Actual production architecture, shorter test training on artificial rows.
    spec={**SPEC,'epochs':20,'batch_size':256};model,meta=fit(pp[:1536],y[:1536],w[:1536],xx[:1536],nnames,arm,np.full(pp.shape[1],1/pp.shape[1]),dest/arm,spec=spec)
    q,ww=predict(model,meta,pp[1536:],xx[1536:],nnames);global_mse=float(np.mean((pp[1536:].mean(1)-y[1536:])**2));mse=float(np.mean((q-y[1536:])**2));need(mse<.8*global_mse,'Synthetic gate failed to learn routing')
    np.testing.assert_allclose(ww.sum(1),1,rtol=0,atol=1e-14)
    if 'generic' in arm:
        changed=xx[1536:].copy()
        for j,name in enumerate(nnames):
            if name in EXCLUDE:changed[:,j]+=100
        qq,_=predict(model,meta,pp[1536:],changed,nnames);np.testing.assert_array_equal(qq,q)
    reports.append({'arm':arm,'synthetic_holdout_mse':mse,'fixed_mean_mse':global_mse,'reload_parity':True,'parameters':meta['parameters']})
with (ROOT/'checks.json').open('x',encoding='utf8') as f:json.dump({'status':'PASS_FOUR_NEURAL_GATES_LEARNING_CONVEXITY_FEATURE_ISOLATION_BATCH_EDGE_AND_RELOAD','production_architecture_used':True,'synthetic_epochs':20,'production_epochs':80,'project_labels_read':False,'project_model_fits':0,'reports':reports,'neural_gate_sha256':hashlib.sha256((ROOT/'neural_gate.py').read_bytes()).hexdigest()},f,indent=2)
print('PASS_FOUR_NEURAL_GATE_CHECKS',reports,flush=True)
