"""Paired uncertainty preserves each cluster across the three origins."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from panel import *
from history_baselines_v1 import ARMS
from score_sequence_family import ORIGINS


def main():
    root=HERE/'history_baselines_v1/scoring_v1';receipt=read(root/'summary.json')
    need(receipt['status']=='COMPLETE_THREE_ORIGIN_HISTORY_BASELINE_COMPARISON','Incomplete history scoring')
    dest=HERE/'history_baselines_v1/paired_analysis_v1';dest.mkdir(exist_ok=False)
    pins={str(root/'summary.json'):sha(root/'summary.json')};contrasts={};tables=[]
    for arm in ARMS:
        origins=[]
        for origin in ORIGINS:
            files=[root/f'{origin}_{m}_groups.csv' for m in ['fixed_LGB127',arm]]
            b,p=[pd.read_csv(f) for f in files];keys=['building_id','meter','site_id']
            need(not b.duplicated(keys).any() and not p.duplicated(keys).any(),'Duplicate groups')
            g=b.merge(p,on=keys,validate='one_to_one',suffixes=('_b','_p'))
            need(len(g)==len(b)==len(p),'Unequal paired group coverage')
            np.testing.assert_array_equal(g.n_b,g.n_p)
            g['rms_b']=np.sqrt(g.sse_b/g.n_b);g['rms_p']=np.sqrt(g.sse_p/g.n_p);g['streams']=1
            for suffix,method in [('b','fixed_LGB127'),('p',arm)]:
                expected=next(x for x in receipt['per_origin'] if x['origin']==origin and x['arm']==method)
                np.testing.assert_allclose([np.sqrt(g['sse_'+suffix].sum()/g.n_b.sum()),g['rms_'+suffix].mean()],
                    [expected['rmsle'],expected['macro_stream_rmsle']],rtol=1e-12,atol=1e-12)
            origins.append(g)
            for f in files:pins[str(f)]=sha(f)
        comparisons={}
        for cluster in ['building_id','site_id']:
            union=sorted(set().union(*(set(g[cluster]) for g in origins)))
            arrays=np.stack([g.groupby(cluster)[['n_b','sse_b','sse_p','rms_b','rms_p','streams']].sum().reindex(union,fill_value=0).to_numpy() for g in origins])
            rng=np.random.default_rng(20261009);samples=[]
            for _ in range(2000):
                counts=rng.integers(0,len(union),len(union));a=arrays[:,counts].sum(1)
                rms_b=np.mean(np.sqrt(a[:,1]/a[:,0]));rms_p=np.mean(np.sqrt(a[:,2]/a[:,0]))
                macro_b=np.mean(a[:,3]/a[:,5]);macro_p=np.mean(a[:,4]/a[:,5])
                samples.append([100*(1-rms_p/rms_b),100*(1-macro_p/macro_b)])
            a=np.asarray(samples)
            comparisons[cluster]={'clusters':len(union),'same_resampled_clusters_across_origins':True,
                'replicates':2000,'equal_origin_pooled_gain_pct_CI95':np.quantile(a[:,0],[.025,.975]).tolist(),
                'equal_origin_macro_gain_pct_CI95':np.quantile(a[:,1],[.025,.975]).tolist()}
        b=next(x for x in receipt['equal_origin_metrics'] if x['arm']=='fixed_LGB127')
        p=next(x for x in receipt['equal_origin_metrics'] if x['arm']==arm)
        contrasts[arm]={'equal_origin_rmsle_gain_pct':100*(1-p['rmsle']/b['rmsle']),
            'equal_origin_macro_gain_pct':100*(1-p['macro_stream_rmsle']/b['macro_stream_rmsle']),'paired_bootstrap':comparisons}
    # Descriptive comparison against every completed neural/foundation family, never select a subgroup blend.
    for f in sorted((HERE/'scoring_v2').glob('*/summary.json')):
        s=read(f)
        need(s['status']=='COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING','Incomplete family score')
        origin=s['origin'];pins[str(f)]=sha(f)
        for arm in ARMS:
            h=next(x for x in receipt['per_origin'] if x['origin']==origin and x['arm']==arm)
            m=s['metrics']['sequence_plus_fixed_fallback'];need(h['rows']==m['rows'],'Different scoring coverage')
            tables.append({'origin':origin,'family':s['family'],'history_baseline':arm,'rows':h['rows'],
                'family_rmsle':m['rmsle'],'history_baseline_rmsle':h['rmsle'],
                'family_gain_pct_vs_history_baseline':100*(1-m['rmsle']/h['rmsle'])})
    pd.DataFrame(tables).to_csv(dest/'completed_family_comparison.csv',index=False)
    pins[str(Path(__file__).resolve())]=sha(__file__)
    write(dest/'summary.json',{'status':'PASS_PAIRED_THREE_ORIGIN_HISTORY_BASELINE_REPLAY','contrasts':contrasts,
        'source_pins':pins,'limitations':['Three origins partially overlap in outcome dates;joint cluster resampling preserves reusedbuilding/site identity but doesnotestimate independentseason uncertainty.',
            'Only16sites;sitepercentileintervals are descriptive.','Previouslyinspecteddevelopment;not correctedforadaptivesearch.',
            'Foundation/neural comparison table is snapshot-only;weatherinput and globaltraining differ.'],
        'model_fits':0,'primary_promoted':False,'final_test_read':False})
    print(contrasts,flush=True)


if __name__=='__main__':main()
