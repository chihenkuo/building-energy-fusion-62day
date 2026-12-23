"""Descriptive paired uncertainty from saved, independently scored stream errors."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import argparse
from panel import *

def contrast(family,origin):
    root=HERE/'scoring_v2'/f'{origin}_{family}';receipt=read(root/'summary.json')
    need(receipt['status']=='COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING','Incomplete scores')
    left=root/'fixed_LGB127_groups.csv';right=root/'sequence_plus_fixed_fallback_groups.csv'
    b=pd.read_csv(left);p=pd.read_csv(right);keys=['building_id','meter','site_id']
    need(not b.duplicated(keys).any() and not p.duplicated(keys).any(),'Duplicate groups')
    g=b.merge(p,on=keys,validate='one_to_one',suffixes=('_base','_model'))
    need(len(g)==len(b)==len(p) and np.array_equal(g.n_base,g.n_model),'Different paired groups')
    g['base_rmsle']=np.sqrt(g.sse_base/g.n_base);g['model_rmsle']=np.sqrt(g.sse_model/g.n_model)
    for tag,name in [('base','fixed_LGB127'),('model','sequence_plus_fixed_fallback')]:
        expected=receipt['metrics'][name]
        np.testing.assert_allclose([np.sqrt(g['sse_'+tag].sum()/g.n_base.sum()),g[tag+'_rmsle'].mean()],[expected['rmsle'],expected['macro_stream_rmsle']],rtol=1e-12,atol=1e-12)
    g['sse_change']=g.sse_model-g.sse_base;g['n_streams']=1
    rng=np.random.default_rng(20261009);bootstrap={}
    for cluster in ['building_id','site_id']:
        sums=g.groupby(cluster)[['n_base','sse_base','sse_model','base_rmsle','model_rmsle','n_streams']].sum().to_numpy()
        n=len(sums);samples=[]
        for _ in range(2000):
            total=sums[rng.integers(0,n,n)].sum(0)
            pooled=100*(1-np.sqrt(total[2]/total[0])/np.sqrt(total[1]/total[0]))
            macro=100*(1-total[4]/total[3])
            samples.append([pooled,macro])
        a=np.asarray(samples)
        bootstrap[cluster]={'clusters':n,'replicates':2000,'paired':True,'pooled_gain_pct_CI95':np.quantile(a[:,0],[.025,.975]).tolist(),
            'macro_stream_gain_pct_CI95':np.quantile(a[:,1],[.025,.975]).tolist()}
    strata=pd.read_csv(root/'strata.csv');bb=strata.loc[strata.system.eq('fixed_LGB127')].set_index('stratum');mm=strata.loc[strata.system.eq('sequence_plus_fixed_fallback')].set_index('stratum')
    per_stratum=[]
    for label in bb.index:
        need(bb.loc[label,'rows']==mm.loc[label,'rows'],'Stratum populations differ')
        per_stratum.append({'stratum':label,'rows':int(bb.loc[label,'rows']),'reference_rmsle':float(bb.loc[label,'rmsle']),
             'candidate_rmsle':float(mm.loc[label,'rmsle']),'gain_pct':float(100*(1-mm.loc[label,'rmsle']/bb.loc[label,'rmsle'])),'sse_change':float(mm.loc[label,'sse']-bb.loc[label,'sse'])})
    bysite=g.groupby('site_id',as_index=False)[['n_base','sse_base','sse_model','sse_change','n_streams']].sum().sort_values('sse_change',ascending=False)
    dest=HERE/'descriptive_contrasts_v1'/f'{origin}_{family}';dest.mkdir(parents=True,exist_ok=False)
    bysite.to_csv(dest/'site_error_change.csv',index=False);g.sort_values('sse_change',ascending=False).to_csv(dest/'all_stream_error_change.csv',index=False)
    pd.DataFrame(per_stratum).to_csv(dest/'strata_comparison.csv',index=False)
    result={'status':'COMPLETE_DESCRIPTIVE_PAIRED_SEQUENCE_CONTRAST','origin':origin,'family':family,'streams':len(g),
        'fraction_streams_lower_error':float((g.model_rmsle<g.base_rmsle).mean()),'pooled_rmsle_gain_pct':100*receipt['relative_rmsle_gain_vs_LGB127'],
        'macro_stream_rmsle_gain_pct':float(100*(1-g.model_rmsle.mean()/g.base_rmsle.mean())),
        'bootstrap':bootstrap,'strata':per_stratum,'largest_site_sse_increases':bysite.head(5).to_dict('records'),
        'source_pins':{str(f.resolve()):sha(f) for f in [left,right,root/'summary.json',root/'strata.csv',Path(__file__)]},
        'limitations':['Previously inspected single-origin development contrast.','Percentile cluster bootstrap describes sampling uncertainty;does not undo model selection.','Only16sites;site bootstrap precision limited.','Macro gain cannot substitute for a loss on the declared pooled metric.','No ensemble or subgroup model selection is fitted from these errors.'],
        'final_test_read':False,'primary_promoted':False}
    write(dest/'summary.json',result);print(json.dumps({k:result[k] for k in ['family','origin','fraction_streams_lower_error','pooled_rmsle_gain_pct','macro_stream_rmsle_gain_pct','bootstrap','strata']}),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--family',required=True);a.add_argument('--origin',required=True);x=a.parse_args();contrast(x.family,x.origin)
