import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
SEED = 20261009
CATS = ['building_id', 'meter', 'site_id', 'primary_use', 'building_meter']

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, x):
    with Path(p).open('x', encoding='utf-8') as f: json.dump(x, f, indent=2, ensure_ascii=False, allow_nan=False)
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def need(ok, msg):
    if not ok: raise ValueError(msg)
def verify(pins):
    for p, h in pins.items(): need(sha(p) == h, 'Changed artifact: '+str(p))

def positions(meta, meter, start, end, n, seed):
    mask = meta.meter.eq(meter) & meta.timestamp.ge(start) & meta.timestamp.lt(end)
    idx = np.flatnonzero(mask.to_numpy())
    need(len(idx) >= n, 'Insufficient eligible rows')
    # Random order retained so the first512 is nested within the first4096.
    return np.random.default_rng(seed).permutation(idx)[:n]

def roles_disjoint(parts):
    seen = set()
    for name, m in parts.items():
        ids = set(m.original_row_id)
        need(len(ids)==len(m) and not seen.intersection(ids), 'Overlapping or duplicate roles: '+name)
        seen.update(ids)
    need(parts['train'].timestamp.max() < parts['early'].timestamp.min(), 'Nonforward early stopping')
    need(parts['early'].timestamp.max() < parts['eval'].timestamp.min(), 'Nonforward screening')
    need(parts['eval'].timestamp.max() < pd.Timestamp('2016-07-01'), 'Outer target access')

class Preprocessor:
    def fit(self, x):
        self.columns = list(x)
        self.cats = [c for c in self.columns if c in CATS]
        self.nums = [c for c in self.columns if c not in self.cats]
        self.vocab = {c:list(pd.unique(x[c].dropna().astype(object))) for c in self.cats}
        a = x[self.nums].to_numpy(dtype='float32', copy=True)
        a[~np.isfinite(a)] = np.nan
        self.median = np.array([np.nanmedian(a[:, j]) if np.isfinite(a[:,j]).any() else 0 for j in range(a.shape[1])],dtype='float32')
        z = np.where(np.isfinite(a), a, self.median)
        self.mean = z.mean(0); self.std = z.std(0); self.std[self.std < 1e-6] = 1
        return self
    @property
    def cardinalities(self): return [len(self.vocab[c])+1 for c in self.cats]
    def transform(self, x):
        need(list(x)==self.columns,'Changed feature columns')
        a=x[self.nums].to_numpy(dtype='float32',copy=True)
        missing=~np.isfinite(a); a=np.where(missing,self.median,a)
        numerical=np.concatenate([(a-self.mean)/self.std,missing.astype('float32')],axis=1).astype('float32')
        categorical=np.stack([x[c].astype(object).map({v:i+1 for i,v in enumerate(self.vocab[c])}).fillna(0).to_numpy(dtype='int64') for c in self.cats],axis=1)
        need(np.isfinite(numerical).all(),'Nonfinite processed features')
        return numerical,categorical
    def state(self):
        return {'columns':self.columns,'categoricals':self.cats,'numericals':self.nums,
                'vocab':{c:[v.item() if isinstance(v,np.generic) else v for v in vals] for c,vals in self.vocab.items()},
                'median':self.median.tolist(),'mean':self.mean.tolist(),'std':self.std.tolist()}

def metrics(y,p,meta,train_meta):
    y=np.asarray(y,dtype='float64');p=np.maximum(np.asarray(p,dtype='float64'),0)
    need(y.shape==p.shape and np.isfinite(p).all(),'Invalid predictions')
    keys=list(zip(meta.building_id.astype(int),meta.meter.astype(int)))
    known=set(zip(train_meta.building_id.astype(int),train_meta.meter.astype(int)))
    seen=np.array([k in known for k in keys])
    se=(y-p)**2
    groups=pd.DataFrame({'key':keys,'se':se}).groupby('key').se.mean()
    result={'n':len(y),'rmsle':float(np.sqrt(se.mean())),'macro_stream_rmsle':float(np.sqrt(groups).mean())}
    for name,mask in [('seen_stream',seen),('unseen_stream',~seen),('zero',y==0),('positive',y>0)]:
        result[name]={'n':int(mask.sum()),'rmsle':float(np.sqrt(se[mask].mean())) if mask.any() else None}
    return result
