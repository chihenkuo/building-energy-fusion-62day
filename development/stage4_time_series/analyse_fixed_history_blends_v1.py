"""Cluster-paired three-origin comparisons against BOTH ensemble parents."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from panel import *
from history_baselines_v1 import ARMS
from score_sequence_family import ORIGINS


def contrast(root,reference,candidate):
    data=[];pins={}
    for origin in ORIGINS:
        files=[root/f'{origin}_{m}_groups.csv' for m in [reference,candidate]]
        b,p=[pd.read_csv(f) for f in files];keys=['building_id','meter','site_id']
        need(not b.duplicated(keys).any() and not p.duplicated(keys).any(),'Duplicategroups')
        g=b.merge(p,on=keys,validate='one_to_one',suffixes=('_b','_p'))
        need(len(g)==len(b)==len(p),'Unequalgroups');np.testing.assert_array_equal(g.n_b,g.n_p)
        g['rms_b']=np.sqrt(g.sse_b/g.n_b);g['rms_p']=np.sqrt(g.sse_p/g.n_p);g['streams']=1
        data.append(g)
        for f in files:pins[str(f)]=sha(f)
    cols=['n_b','sse_b','sse_p','rms_b','rms_p','streams']
    def metrics(a):
        b=float(np.mean(np.sqrt(a[:,1]/a[:,0])));p=float(np.mean(np.sqrt(a[:,2]/a[:,0])))
        bm=float(np.mean(a[:,3]/a[:,5]));pm=float(np.mean(a[:,4]/a[:,5]))
        return [b,p,100*(1-p/b),bm,pm,100*(1-pm/bm)]
    point=metrics(np.stack([g[cols].sum().to_numpy() for g in data]));intervals={}
    for cluster in ['building_id','site_id']:
        union=sorted(set().union(*(set(g[cluster]) for g in data)))
        matrices=np.stack([g.groupby(cluster)[cols].sum().reindex(union,fill_value=0).to_numpy() for g in data])
        rng=np.random.default_rng(20261009);results=[]
        for _ in range(2000):
            indices=rng.integers(0,len(union),len(union));a=matrices[:,indices].sum(1)
            values=metrics(a);results.append([values[2],values[5]])
        x=np.asarray(results)
        intervals[cluster]={'clusters':len(union),'replicates':2000,'same_weights_across_origins':True,
            'pooled_gain_pct_CI95':np.quantile(x[:,0],[.025,.975]).tolist(),
            'macro_gain_pct_CI95':np.quantile(x[:,1],[.025,.975]).tolist()}
    return {'reference':reference,'candidate':candidate,'reference_equal_origin_rmsle':point[0],
        'candidate_equal_origin_rmsle':point[1],'pooled_gain_pct':point[2],
        'reference_equal_origin_macro':point[3],'candidate_equal_origin_macro':point[4],'macro_gain_pct':point[5],
        'paired_cluster_intervals':intervals},pins


def main():
    root=HERE/'fixed_history_blends_v1/main_scoring_v1';r=read(root/'summary.json')
    need(r['status']=='COMPLETE_MAIN_FIXED_HISTORY_BLEND_COMPARISON','Incompletecomparison')
    dest=root.parent/'main_paired_analysis_v1';dest.mkdir(exist_ok=False);comparisons={};pins={str(root/'summary.json'):sha(root/'summary.json')}
    strata=pd.read_csv(root/'strata.csv');meterchanges=[]
    for arm in ARMS:
        candidate='half_'+arm;comparisons[candidate]={}
        for reference in ['reference',arm]:
            result,newpins=contrast(root,reference,candidate);comparisons[candidate][reference]=result;pins.update(newpins)
            for label in ['all','zero','positive','site0_electricity','meter0','meter1','meter2','meter3']:
                b=strata.loc[(strata.arm==reference)&(strata.stratum==label)].sort_values('origin')
                p=strata.loc[(strata.arm==candidate)&(strata.stratum==label)].sort_values('origin')
                np.testing.assert_array_equal(b.rows,p.rows)
                meterchanges.append({'candidate':candidate,'reference':reference,'stratum':label,
                    'equal_origin_reference_rmsle':float(b.rmsle.mean()),'equal_origin_candidate_rmsle':float(p.rmsle.mean()),
                    'gain_pct':100*(1-p.rmsle.mean()/b.rmsle.mean())})
        p=next(x for x in r['equal_origin_metrics'] if x['arm']==candidate)
        np.testing.assert_allclose([comparisons[candidate]['reference']['candidate_equal_origin_rmsle'],comparisons[candidate]['reference']['candidate_equal_origin_macro']],
                                  [p['rmsle'],p['macro_stream_rmsle']],rtol=1e-12,atol=1e-12)
    pd.DataFrame(meterchanges).to_csv(dest/'all_stratum_contrasts.csv',index=False)
    pins[str(Path(__file__).resolve())]=sha(__file__)
    write(dest/'summary.json',{'status':'PASS_FIXED_BLEND_BOTH_PARENT_PAIRED_REPLAY','comparisons':comparisons,'source_pins':pins,
        'limitations':['Adaptivedevelopment;parentscoresseenbeforedeclaringequalweightblends.',
            'Jointbuilding/sitebootstrap preservesidentityacrossoverlappingforecastorigins;notindependentseasonuncertainty.',
            'Conventionalensembles;performancealoneestablishesneithernoveltynorSOTA.'],
        'final_test_read':False,'primary_promoted':False})
    print({k:v['reference'] for k,v in comparisons.items()},flush=True)


if __name__=='__main__':main()
