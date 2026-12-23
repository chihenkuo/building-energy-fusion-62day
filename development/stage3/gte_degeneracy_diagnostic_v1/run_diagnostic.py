"""Bounded table/covariate-only GTE fallback audit; no target/prediction reader."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='2'
import hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(2);pa.set_io_thread_count(2)
OUT=Path(__file__).resolve().parent
PREP=OUT.parent/'rank1_comparator'/'prepared_v1'
META=['original_row_id','building_id','meter','site_id','timestamp']
GRAPH=[
 ('gte_hour',['hour'],[]),('gte_weekday',['weekday'],[]),
 ('gte_building_id',['building_id'],[]),('gte_meter',['meter'],[]),
 ('gte_meter_hour',['meter','hour'],['gte_meter','gte_hour']),
 ('gte_meter_weekday',['meter','weekday'],['gte_meter','gte_weekday']),
 ('gte_meter_building_id',['meter','building_id'],['gte_meter','gte_building_id']),
 ('gte_meter_building_id_hour',['meter','building_id','hour'],['gte_meter_building_id','gte_meter_hour']),
 ('gte_meter_building_id_weekday',['meter','building_id','weekday'],['gte_meter_building_id','gte_meter_weekday'])]
FINAL=[GRAPH[-2][0],GRAPH[-1][0]]
KINDS=['valid_positive_variance','singleton','zero_variance_n_ge2','other_invalid_statistics','unseen']

def sha(p):
    d=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):d.update(b)
    return d.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def classify(table):
    n=table.n.to_numpy();v=table.sig2_mle.to_numpy();p=table.posterior.to_numpy()
    assert (n>=1).all() and np.isfinite(table.mu_mle).all()
    out=np.full(len(table),3,dtype='int8')
    out[n==1]=1
    out[(n>=2)&(v==0)]=2
    out[(n>=2)&np.isfinite(v)&(v>0)&np.isfinite(p)]=0
    assert np.array_equal(np.isfinite(p),out==0)
    return out
def summary(values):
    a=np.asarray(values,dtype='float64');assert np.isfinite(a).all()
    if not len(a):return {'n':0}
    absval=np.abs(a)
    return {'n':len(a),'mean':float(a.mean()),'mean_absolute':float(absval.mean()),
        'root_mean_square':float(np.sqrt(np.mean(a*a))),
        'signed_quantiles':dict(zip(['min','p01','p05','p50','p95','p99','max'],map(float,np.quantile(a,[0,.01,.05,.5,.95,.99,1])))),
        'absolute_quantiles':dict(zip(['p50','p90','p95','p99','max'],map(float,np.quantile(absval,[.5,.9,.95,.99,1])))),
        'abs_gt_counts':{str(t):int((absval>t).sum()) for t in [1e-6,.01,.1,.5,1.]},
        'positive_count':int((a>0).sum()),'negative_count':int((a<0).sum()),'zero_count':int((a==0).sum())}

def main():
    assert not (OUT/'manifest.json').exists(),'Preserve earlier result'
    started=time.perf_counter();pm=read(PREP/'manifest.json')
    assert pm['status']=='completed_actual_feature_preparation' and pm['dev_energy_targets_read'] is False
    names=[n+'.parquet' for n,_,_ in GRAPH]+['gte_state.json']+[f'dev_meter{k}_rows.parquet' for k in range(4)]
    frozen={str(PREP/n):sha(PREP/n) for n in names}
    for n in names:assert frozen[str(PREP/n)]==pm['artifacts_sha256'][n],n
    frozen[str(PREP/'manifest.json')]=sha(PREP/'manifest.json')
    frozen[str(Path(__file__))]=sha(Path(__file__))
    frozen[str(OUT/'protocol.md')]=sha(OUT/'protocol.md')
    dump(OUT/'input_hashes_before.json',frozen)
    state=read(PREP/'gte_state.json');assert state['variance_ddof']==1
    glob=float(state['global_mean']);assert np.isfinite(glob)
    tables={n:pd.read_parquet(PREP/(n+'.parquet')) for n,_,_ in GRAPH}
    categories={n:classify(t) for n,t in tables.items()}
    group_counts=[]
    for name,cols,_ in GRAPH:
        t=tables[name];kind=categories[name]
        assert not t.duplicated(cols).any() and t.n.sum()==state['fit_rows']
        for code,label in enumerate(KINDS[:-1]):
            mask=kind==code
            group_counts.append({'table':name,'category':label,'groups':int(mask.sum()),
                'fitting_row_support':int(t.loc[mask,'n'].sum()),'table_groups':len(t),
                'table_fitting_rows':int(t.n.sum()),
                'zero_mean_groups':int((mask & t.mu_mle.eq(0).to_numpy()).sum()),
                'positive_mean_groups':int((mask & t.mu_mle.gt(0).to_numpy()).sum())})
    pd.DataFrame(group_counts).to_csv(OUT/'fitting_table_support.csv',index=False)
    coverage=[];distributions=[];unions=[];total_rows=0;total_dist={}
    for meter in range(4):
        p=PREP/f'dev_meter{meter}_rows.parquet'
        assert set(pq.read_schema(p).names)==set(META+['unit_factor'])
        df=pd.read_parquet(p,columns=META)
        assert df.meter.eq(meter).all() and df.original_row_id.is_unique
        assert df.timestamp.ge('2016-07-01').all() and df.timestamp.lt('2016-09-01').all()
        n=len(df);total_rows+=n
        keys=df[['building_id','meter']].copy()
        keys['hour']=df.timestamp.dt.hour;keys['weekday']=df.timestamp.dt.dayofweek
        encoded={};final_masks={};final_status={}
        for name,cols,parents in GRAPH:
            prior=np.full(n,glob) if not parents else (encoded[parents[0]]+encoded[parents[1]])/2
            table=tables[name]
            if len(cols)==1:
                idx=pd.Index(table[cols[0]]).get_indexer(keys[cols[0]])
            else:
                idx=pd.MultiIndex.from_frame(table[cols]).get_indexer(pd.MultiIndex.from_frame(keys[cols]))
            found=idx>=0;kind=np.full(n,4,dtype='int8');kind[found]=categories[name][idx[found]]
            value=prior.copy();good=kind==0
            value[good]=table.posterior.to_numpy()[idx[good]]
            assert np.isfinite(value).all();encoded[name]=value
            for code,label in enumerate(KINDS):
                mask=kind==code
                coverage.append({'table':name,'meter':meter,'category':label,'dev_rows':int(mask.sum()),
                    'meter_dev_rows':n,'dev_fraction':float(mask.mean()),
                    'distinct_query_groups':len(keys.loc[mask,cols].drop_duplicates()),
                    'building_meter_pairs':len(df.loc[mask,['building_id','meter']].drop_duplicates())})
            if name in FINAL:
                mu=np.full(n,np.nan);mu[found]=table.mu_mle.to_numpy()[idx[found]]
                groups={KINDS[c]:kind==c for c in [1,2,3]}
                groups['known_fallback_combined']=(kind>0)&(kind<4)
                groups['zero_variance_zero_mean']=(kind==2)&(mu==0)
                groups['zero_variance_positive_mean']=(kind==2)&(mu>0)
                for label,mask in groups.items():
                    assert np.array_equal(value[mask],prior[mask])
                    delta=value[mask]-mu[mask]
                    rec={'field':name,'meter':meter,'category':label,
                         'distinct_fitted_groups':int(len(np.unique(idx[mask]))),
                         'building_meter_pairs':len(df.loc[mask,['building_id','meter']].drop_duplicates()),
                         'dev_fraction':float(mask.mean()),'delta_definition':'source_parent_fallback_minus_stored_group_mean',
                         **summary(delta)}
                    distributions.append(rec)
                    total_dist.setdefault((name,label),[]).append(delta)
                final_masks[name]=kind==2;final_status[name]=kind
        zero_union=final_masks[FINAL[0]]|final_masks[FINAL[1]]
        fallback_union=(final_status[FINAL[0]]>0)|(final_status[FINAL[1]]>0)
        known_union=((final_status[FINAL[0]]>0)&(final_status[FINAL[0]]<4))|((final_status[FINAL[1]]>0)&(final_status[FINAL[1]]<4))
        for label,mask in [('either_final_zero_variance',zero_union),('either_final_any_fallback_including_unseen',fallback_union),('either_final_known_fallback',known_union)]:
            unions.append({'meter':meter,'category':label,'dev_rows':int(mask.sum()),'meter_dev_rows':n,
                           'dev_fraction':float(mask.mean()),'building_meter_pairs':len(df.loc[mask,['building_id','meter']].drop_duplicates())})
        print(f'meter {meter}: {n} metadata rows; final zero-variance union {int(zero_union.sum())}',flush=True)
    assert total_rows==3460272
    for (field,label),arrays in total_dist.items():
        distributions.append({'field':field,'meter':'all','category':label,**summary(np.concatenate(arrays))})
    cf=pd.DataFrame(coverage)
    for (name,meter),g in cf.groupby(['table','meter']):assert g.dev_rows.sum()==g.meter_dev_rows.iloc[0]
    cf.to_csv(OUT/'development_table_coverage.csv',index=False)
    pd.DataFrame(unions).to_csv(OUT/'development_final_union_coverage.csv',index=False)
    dump(OUT/'fallback_difference_distributions.json',distributions)
    for p,digest in frozen.items():assert sha(p)==digest,p
    result={'status':'completed_covariate_only_diagnostic','dev_rows':total_rows,
        'training_rows_represented_by_each_table':int(state['fit_rows']),
        'development_columns_decoded':META,'development_targets_read':False,'predictions_read':False,
        'raw_energy_caches_read':False,'features_changed':False,'models_fitted':0,
        'source_prepared_hashes_unchanged':True,'threads':2,
        'fitting_table_support':group_counts,'final_union_coverage':unions,
        'continuous_limit':'For fixed n>0, finite prior and group mean, (lambda*prior*v+n*mean)/(lambda*v+n) tends to mean as v tends to zero. This applies to n>=2 zero sample variance; n1/unseen are separate cases.',
        'scope':'Quantifies source-faithful feature fallback, not its predictive consequences or a fitted repair.',
        'elapsed_seconds':time.perf_counter()-started,
        'artifacts_sha256':{p.name:sha(p) for p in OUT.iterdir() if p.is_file()}}
    dump(OUT/'manifest.json',result)
    print(json.dumps({'status':result['status'],'manifest_sha256':sha(OUT/'manifest.json')}),flush=True)

if __name__=='__main__':main()
