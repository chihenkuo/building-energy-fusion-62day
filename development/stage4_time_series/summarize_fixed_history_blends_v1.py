"""Persist an honest decision and descriptive complementarity attribution."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from panel import *


def main():
    root=HERE/'fixed_history_blends_v1';completion=read(root/'completion.json')
    need(completion['status']=='COMPLETE_BOTH_DATASET_FIXED_HISTORY_BLEND_COMPARISON','Incomplete run')
    main=read(root/'main_scoring_v1/summary.json');external=read(root/'external_scoring_v1/summary.json')
    paired=read(root/'main_paired_analysis_v1/summary.json');candidate='half_weekly_mean28d';rows=[]
    pins={}
    for f in [root/'completion.json',root/'main_scoring_v1/summary.json',root/'external_scoring_v1/summary.json',root/'main_paired_analysis_v1/summary.json']:
        pins[str(f)]=sha(f)
    for origin in ['2016-06-01','2016-07-01','2016-08-01']:
        frames={}
        for method in ['reference','weekly_mean28d',candidate]:
            file=root/'main_scoring_v1'/f'{origin}_{method}_groups.csv'
            frames[method]=pd.read_csv(file).sort_values(['building_id','meter','site_id']).reset_index(drop=True)
            pins[str(file)]=sha(file)
        b,h,p=[frames[m] for m in ['reference','weekly_mean28d',candidate]]
        for frame in [h,p]:pd.testing.assert_frame_equal(frame[['building_id','meter','site_id','n']],b[['building_id','meter','site_id','n']])
        site0=(b.site_id==0)&(b.meter==0)
        for label,mask in [('all',np.ones(len(b),bool)),('site0_electricity',site0),('other_streams',~site0)]:
            n=int(b.loc[mask,'n'].sum());sb=float(b.loc[mask,'sse'].sum());sh=float(h.loc[mask,'sse'].sum());sp=float(p.loc[mask,'sse'].sum())
            cross=(4*sp-sb-sh)/2
            need(abs(cross)<=np.sqrt(sb*sh)+1e-6,'Error inner product violates Cauchy-Schwarz')
            rows.append({'origin':origin,'stratum':label,'rows':n,'reference_rmsle':float(np.sqrt(sb/n)),
                'history_rmsle':float(np.sqrt(sh/n)),'blend_rmsle':float(np.sqrt(sp/n)),
                'gain_pct_vs_reference':100*(1-np.sqrt(sp/sb)),
                'error_cosine_similarity':float(cross/np.sqrt(sb*sh)),
                'squared_prediction_disagreement_per_row':float((sb+sh-2*cross)/n),
                'blend_minus_reference_sse':sp-sb})
    pd.DataFrame(rows).to_csv(root/'weekly_mean_complementarity.csv',index=False)
    ext_compare=external['paired_weekly_intervals'][candidate]['reference']
    point=paired['comparisons'][candidate]['reference']
    write(root/'research_decision_v1.json',{'status':'PROMISING_CONVENTIONAL_COMPARATOR_NOT_NOVEL_METHOD',
        'candidate':candidate,'main_equal_origin_rmsle':point['candidate_equal_origin_rmsle'],
        'main_gain_pct_vs_LGB127':point['pooled_gain_pct'],'main_paired_cluster_intervals':point['paired_cluster_intervals'],
        'external_equal_origin_rmsle_kw':external['equal_origin_metrics'][candidate]['rmsle_kw'],
        'external_gain_pct_vs_LGB127':ext_compare['relative_improvement_percent'],
        'external_weekly_block_gain_pct_CI95':ext_compare['relative_improvement_percent_ci95_percentile'],
        'all_seven_origins_improve_vs_reference':all(x['rmsle']<next(y['rmsle'] for y in main['per_origin'] if y['origin']==x['origin'] and y['arm']=='reference') for x in main['per_origin'] if x['arm']==candidate) and
            all(x['rmsle_kw']<y['rmsle_kw'] for x,y in zip(read(root/'external_scoring_v1/per_origin_metrics.json')[candidate],read(root/'external_scoring_v1/per_origin_metrics.json')['reference'])),
        'main_complementarity':rows,
        'interpretation':[
            'Equal-weight log-space ensemble improves the declared pooled metric against both parents on average;it is a stronger conventional comparator for subsequent models.',
            'External dailyenergy andsubmeterpeak errors improve versusLGB127 but remainworse thanweeklyhistory alone;it doesnotdominate everymetric.',
            'July ensembleRMSLE0.9933035714 is worse than the existing ordinaryhurdle0.9718578543;hurdlethreeorigin replication stillrequired.',
            'Both datasets previously explored;bootstrapintervals do not repair adaptive selection and are not final-test evidence.',
            'Conventional averaging cannot substantiate an algorithmic noveltyclaim or superiority to every published paper.'],
        'next_method_requirements':[
            'Any learned mixing weight or gate must use only preorigin forecast-validation residuals,not residuals from the scored JuneJulyAugust horizons.',
            'Use temporalout-of-sample baseforecasts for gatelearning;fittedtrainingpredictions are not adequate.',
            'Compare to fixedhalf blend andboth parents under identicalhistory,weather,rowcoverage,andfallbackconditions.',
            'Ablate historicalsupport,recentweek variation,horizonconditioning andzero-reading handling separately;recordzeros are not verified equipmentstates.',
            'Report log-scaleaccuracy and nativeunit dailyenergy/peak jointly;declare objective-specific outputs if different.',
            'Finish neural/foundation conditioning,fine-tuning andexternalreplication before narrowing the proposed primarymethod.'],
        'source_pins':pins,'model_fits':0,'final_test_read':False,'primary_promoted':False,'SOTA_proven':False})
    print(pd.DataFrame(rows).to_csv(index=False),flush=True)


if __name__=='__main__':main()
