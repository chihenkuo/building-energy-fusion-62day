"""Compare complete three-origin methods with both direct and history-aware controls.

Reads only already-scored development group errors. Never fills a missing origin,
fits a selection rule, changes a running recipe, or opens sealed target files.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import datetime
from panel import *
from analyse_fixed_history_blends_v1 import contrast
from sequence_models_v2 import FAMILIES

ORIGINS=['2016-06-01','2016-07-01','2016-08-01']
KEYS=['building_id','meter','site_id']

def load_groups(path,expected):
    g=pd.read_csv(path).sort_values(KEYS).reset_index(drop=True)
    need(list(g)==KEYS+['n','sse'] and not g.duplicated(KEYS).any(),'Wrong group schema')
    need((g.n>0).all() and np.isfinite(g.sse).all() and (g.sse>=0).all(),'Invalid errors')
    np.testing.assert_allclose([np.sqrt(g.sse.sum()/g.n.sum()),np.sqrt(g.sse/g.n).mean()],
                              [expected['rmsle'],expected['macro_stream_rmsle']],rtol=1e-12,atol=1e-12)
    return g

def run():
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    dest=HERE/'three_origin_comparisons_v1'/stamp;dest.mkdir(parents=True,exist_ok=False)
    blend_root=HERE/'fixed_history_blends_v1/main_scoring_v1'
    summary=read(blend_root/'summary.json')
    need(summary['status']=='COMPLETE_MAIN_FIXED_HISTORY_BLEND_COMPARISON','Incomplete history comparator')
    # Snapshot the roster before collecting any results; no partial-origin mean.
    available={family:[o for o in ORIGINS if (HERE/'scoring_v2'/f'{o}_{family}'/'summary.json').exists()] for family in FAMILIES}
    complete=[f for f,v in available.items() if v==ORIGINS]
    need(complete,'No complete neural family')
    pins={str((blend_root/'summary.json').resolve()):sha(blend_root/'summary.json')}
    per_origin=pd.read_csv(blend_root/'per_origin_metrics.csv')
    pins[str((blend_root/'per_origin_metrics.csv').resolve())]=sha(blend_root/'per_origin_metrics.csv')
    groups={};records=[];cost=[]
    for origin in ORIGINS:
        for name,source in [('LGB127','reference'),('LGB127_weekly_half','half_weekly_mean28d'),('weekly_mean28d','weekly_mean28d')]:
            expected=per_origin.loc[(per_origin.origin==origin)&(per_origin.arm==source)].iloc[0].to_dict()
            path=blend_root/f'{origin}_{source}_groups.csv';g=load_groups(path,expected)
            groups[origin,name]=g;pins[str(path.resolve())]=sha(path)
        for family in complete:
            root=HERE/'scoring_v2'/f'{origin}_{family}';receipt=read(root/'summary.json')
            need(receipt['status']=='COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING' and not receipt['final_test_read'],'Invalid score receipt')
            path=root/'sequence_plus_fixed_fallback_groups.csv'
            g=load_groups(path,receipt['metrics']['sequence_plus_fixed_fallback']);groups[origin,family]=g
            control=load_groups(root/'fixed_LGB127_groups.csv',receipt['metrics']['fixed_LGB127'])
            pd.testing.assert_frame_equal(control,groups[origin,'LGB127'],check_exact=False,rtol=1e-12,atol=1e-12)
            for p in [path,root/'summary.json',root/'fixed_LGB127_groups.csv']:pins[str(p.resolve())]=sha(p)
            for i,d in enumerate(receipt['fit_details']):
                cost.append({'origin':origin,'family':family,'meter':i,'selected_steps':d.get('selected_steps'),
                    'selector_seconds':d.get('selection_seconds'),'refit_seconds':d.get('refit_seconds'),
                    'prediction_seconds':d.get('prediction_seconds'),'parameters':d.get('parameter_count'),
                    'checkpoint_reload_verified':d.get('checkpoint_reload_prediction_verified',False)})
        for method in ['LGB127','LGB127_weekly_half','weekly_mean28d']+complete:
            g=groups[origin,method]
            pd.testing.assert_frame_equal(g[KEYS+['n']],groups[origin,'LGB127'][KEYS+['n']])
            g.to_csv(dest/f'{origin}_{method}_groups.csv',index=False)
            records.append({'origin':origin,'method':method,'rows':int(g.n.sum()),'streams':len(g),
                'rmsle':float(np.sqrt(g.sse.sum()/g.n.sum())),
                'macro_stream_rmsle':float(np.sqrt(g.sse/g.n).mean())})
    intervals={};strata=[];shares=[]
    for family in complete:
        intervals[family]={}
        for reference in ['LGB127','LGB127_weekly_half','weekly_mean28d']:
            result,extra=contrast(dest,reference,family);intervals[family][reference]=result
            for origin in ORIGINS:
                b,p=groups[origin,reference],groups[origin,family]
                masks={'all':np.ones(len(b),bool),
                    'site0_electricity':(b.site_id.eq(0)&b.meter.eq(0)).to_numpy(),
                    'exclude_site0_electricity':(~(b.site_id.eq(0)&b.meter.eq(0))).to_numpy(),
                    **{f'meter{m}':b.meter.eq(m).to_numpy() for m in range(4)},
                    **{f'site{s}':b.site_id.eq(s).to_numpy() for s in sorted(b.site_id.unique())}}
                for name,mask in masks.items():
                    n=b.loc[mask,'n'].sum();bs=b.loc[mask,'sse'].sum();ps=p.loc[mask,'sse'].sum()
                    need(n>0 and bs>0,'Empty comparison stratum')
                    strata.append({'origin':origin,'reference':reference,'candidate':family,'stratum':name,
                        'rows':int(n),'reference_rmsle':float(np.sqrt(bs/n)),
                        'candidate_rmsle':float(np.sqrt(ps/n)),'gain_pct':float(100*(1-np.sqrt(ps/bs))),
                        'sse_improvement':float(bs-ps)})
                shares.append({'origin':origin,'reference':reference,'candidate':family,
                    'fraction_streams_lower_error':float((p.sse<b.sse).mean()),
                    'fraction_streams_equal_error':float((p.sse==b.sse).mean())})
    frame=pd.DataFrame(records);frame.to_csv(dest/'per_origin_metrics.csv',index=False)
    ranking=frame.groupby('method')[['rmsle','macro_stream_rmsle']].mean().sort_values('rmsle').reset_index()
    ranking.to_csv(dest/'equal_origin_metrics.csv',index=False)
    pd.DataFrame(strata).to_csv(dest/'strata.csv',index=False)
    pd.DataFrame(shares).to_csv(dest/'fraction_streams_improved.csv',index=False)
    pd.DataFrame(cost).to_csv(dest/'compute_and_selection.csv',index=False)
    pins[str(Path(__file__).resolve())]=sha(__file__)
    write(dest/'summary.json',{'status':'COMPLETE_AVAILABLE_THREE_ORIGIN_PAIRED_COMPARISON','snapshot':stamp,
        'complete_neural_families':complete,'available_origin_roster':available,'equal_origin_metrics':ranking.to_dict('records'),
        'comparisons':intervals,'source_pins':pins,'new_model_fits':0,'final_test_read':False,'primary_promoted':False,
        'limitations':['Only fully completed three-origin families enter the ranking. Missing families remain pending, not failed or ranked last.',
            'All outcomes are reused development data; cluster intervals do not correct adaptive model selection.',
            'Shared building/site bootstrap weights preserve identity across overlapping origins; only16sites.',
            'Site0 exclusion is a descriptive sensitivity analysis, not a prespecified alternative primary population.',
            'History-aware conventional comparator is required before attributing improvements to a neural architecture.',
            'Single configuration/seed and200step selector cap do not establish full convergence or intrinsic architecture inferiority.',
            'Mixed meter units remain on log scale; no aggregate kWh interpretation.']})
    print(str(dest),flush=True);print(ranking.to_string(index=False),flush=True)
    for family in complete:
        r=intervals[family]['LGB127_weekly_half']
        print(family,'gain_vs_strong_history_baseline',r['pooled_gain_pct'],'siteCI',r['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95'],flush=True)

if __name__=='__main__':run()
