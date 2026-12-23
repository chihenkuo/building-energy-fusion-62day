"""Validate the fixed LSTM fusion comparison and report all candidates."""
from experiment import *


def main():
    d=ROOT/'gate_scoring_v1';s=read(d/'summary.json');done=read(ROOT/'prediction_completion.json')
    need(s['status']=='COMPLETE35_FIXED_LSTM_FUSION_COMPARISONS' and s['release_sha256']==sha(ROOT/'release.json'),'Incomplete study')
    verify(read(ROOT/'release.json')['pins']);verify(done['pins']);f=pd.read_csv(d/'per_origin.csv');old=pd.read_csv(ROOT/'control_replay.csv')
    need(len(f)==35 and not f.duplicated(['dataset','origin','arm']).any(),'Wrong roster')
    need(set(f[['dataset','origin','arm']].itertuples(index=False,name=None))=={(ds,o,a) for ds,origins in ORIGINS.items() for o in origins for a in ARMS},'Missing study cell')
    control=f[f.arm.isin(CONTROLS)].merge(old,on=['dataset','origin','arm'],suffixes=('_new','_old'),validate='one_to_one');need(len(control)==21,'Incomplete replays')
    for k in ['rows','rmsle','macro_stream_rmsle']:np.testing.assert_allclose(control[k+'_new'],control[k+'_old'],rtol=1e-12,atol=1e-12)
    mean=f.groupby(['dataset','arm'])[['rmsle','macro_stream_rmsle']].mean().sort_index();reported=pd.read_csv(d/'comparison.csv').set_index(['dataset','arm'])
    np.testing.assert_allclose(mean,reported.loc[mean.index,mean.columns],rtol=1e-12)
    context_path=TS/'reliability_hybrid_v1/scoring_v1/per_origin.csv';context=pd.read_csv(context_path);context=context[context.arm=='equal3_chronos']
    need(len(context)==7,'Incomplete three-expert reference')
    for row in context.itertuples():
        matched=f[(f.dataset==row.dataset)&(f.origin==row.origin)&(f.arm=='equal4')].iloc[0]
        need(row.rows==matched.rows,'Different context cohort')
    context_mean=context.groupby('dataset').rmsle.mean()
    strata=pd.read_csv(d/'strata.csv')
    for r in f[f.dataset=='main'].itertuples():
        g=pd.read_csv(d/'main'/f'{r.origin}_{r.arm}_groups.csv');need(int(g.n.sum())==r.rows,'Wrong group count')
        np.testing.assert_allclose([g.sse.sum(),np.sqrt(g.sse/g.n).mean()],[r.sse,r.macro_stream_rmsle],rtol=1e-12)
        q=strata[(strata.origin==r.origin)&(strata.arm==r.arm)].set_index('stratum')
        for labels in [['zero','positive'],['meter0','meter1','meter2','meter3'],['days1_7','days8_28','days29_62']]:
            need(int(q.loc[labels,'rows'].sum())==r.rows,'Wrong stratum count');np.testing.assert_allclose(q.loc[labels,'sse'].sum(),r.sse,rtol=1e-12)
    contrasts=[]
    for arm,refs in s['comparisons'].items():
        for ref,results in refs.items():
            for ds,v in results.items():
                b=mean.loc[(ds,ref),'rmsle'];p=mean.loc[(ds,arm),'rmsle']
                if ds=='main':
                    np.testing.assert_allclose([v['reference_equal_origin_rmsle'],v['candidate_equal_origin_rmsle']],[b,p],rtol=1e-12);lo,hi=v['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95']
                else:
                    np.testing.assert_allclose([v['reference_primary'],v['candidate_primary']],[b,p],rtol=1e-12);lo,hi=v['relative_improvement_percent_ci95_percentile']
                contrasts.append(dict(dataset=ds,candidate=arm,reference=ref,gain_pct=100*(1-p/b),lower95=lo,upper95=hi))
    c=pd.DataFrame(contrasts);need(len(c)==12 and not c.duplicated(['dataset','candidate','reference']).any(),'Wrong paired roster');c.to_csv(d/'checked_contrasts.csv',index=False)
    lines=['LSTM與基礎模型固定融合：兩資料集結果','',
        '四專家＝LightGBM、週期歷史平均、Chronos2、TimesFM3。兩個資料集都使用已完成的原始設定LSTM，沒有把僅主資料集已驗證的target_floor版本當成外部驗證。',
        'equal5_lstm：五個專家各占20%；half_lstm_equal4：LSTM占50%，其餘四個各占12.5%。預先固定這兩個比例，沒有搜尋權重。',
        'equal4與lstm_native為父模型；half_hurdle_equal4是既有候選對照，並非每個資料集的最佳方法。所有新預測完成後才評分。','']
    for ds,label in [('main','主資料集（三個起點）'),('external','CU-BEMS（四個起點、同一實體建築）')]:
        lines.append(label+'；RMSLE等權平均，越低越好：')
        for a in ARMS:lines.append(f'{a}: {mean.loc[(ds,a),"rmsle"]:.6f}')
        lines.append(f'另列相同觀測列的既有equal3_chronos：{context_mean[ds]:.6f}（本輪未對此另算配對區間）。')
        for r in c[c.dataset==ds].itertuples():lines.append(f'{r.candidate} 對 {r.reference}：改善{r.gain_pct:.3f}%，探索性95%區間[{r.lower95:.3f}, {r.upper95:.3f}]%。')
        for o,g in f[(f.dataset==ds)&f.arm.isin(NEW)].groupby('origin'):
            q=g.set_index('arm');lines.append(o+'；'+'；'.join(f'{a}={q.loc[a,"rmsle"]:.6f}' for a in NEW))
        lines.append('')
    lines+=['主資料集相對equal4的分層變化：']
    for label in ['zero','positive','days1_7','days8_28','days29_62']:
        q=strata[strata.stratum==label].groupby('arm').rmsle.mean()
        lines.append(label+'；'+'；'.join(f'{a}改善{100*(1-q[a]/q["equal4"]):.3f}%' for a in NEW))
    daily=pd.read_csv(d/'daily_metrics.csv');need(len(daily)==20,'Wrong daily roster')
    for o,g in daily.groupby('origin'):need(g.complete_stream_days.nunique()==1,'Different daily coverage')
    dm=daily.groupby('arm')[['daily_energy_mae_kwh','daily_peak_mae_kw']].mean();lines+=['','CU-BEMS次要能源指標：']
    for a in ARMS:lines.append(f'{a}: 每分表每日能源MAE={dm.loc[a,"daily_energy_mae_kwh"]:.6f} kWh；每日最大小時平均功率MAE={dm.loc[a,"daily_peak_mae_kw"]:.6f} kW。')
    lines+=['','限制：',
        'LSTM是在觀察過先前結果後選入，這是適應式開發比較，不是最終測試或演算法創新性的證據。14組新融合預測、21組控制預測；本輪沒有新增訓練。',
        'equal4、LSTM及新融合的不足歷史fallback相同；既有hurdle融合保留不同fallback，因此不能把該對照差異全歸因於可訓練專家。',
        '主資料集按site配對重抽樣；CU-BEMS按7日時間區塊重抽樣，不代表跨建築不確定性；區間未校正多重比較與反覆選模。',
        '使用觀測未來天氣；native LSTM僅有緊湊訓練預算，結果不代表充分調參後的架構上限。',
        '每日指標僅使用完整24小時的分表日；不是全棟同時尖峰，也不能推論實際節能或電費收益。']
    report=d/'LSTM基礎模型融合結果_20261010.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(d/'report_validation.json',dict(status='PASS35_SCORES_21_CONTROL_REPLAYS_15_GROUP_PARTITIONS_12_PAIRED_POINTS',source_pins={str(p):sha(p) for p in [Path(__file__),d/'summary.json',d/'per_origin.csv',d/'strata.csv',d/'daily_metrics.csv',ROOT/'control_replay.csv',context_path]},
        output_pins={str(p):sha(p) for p in [report,d/'checked_contrasts.csv']},new_fits=0,target_reads=False))
    print(report,flush=True)


if __name__=='__main__':main()
