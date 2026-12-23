"""Reconcile completed results and report the foundation-removal ablation."""
from experiment import *


def main():
    d=ROOT/'gate_scoring_v1'; s=read(d/'summary.json'); release=read(ROOT/'release.json')
    need(s['status']=='COMPLETE28_TWO_EXPERT_ABLATION_COMPARISON' and s['release_sha256']==sha(ROOT/'release.json'),'Incomplete study')
    verify(release['pins']); done=read(ROOT/'prediction_completion.json'); verify(done['pins']); verify(done['historical_expert_pins'])
    frame=pd.read_csv(d/'per_origin.csv'); means=pd.read_csv(d/'comparison.csv'); strata=pd.read_csv(d/'strata.csv')
    need(len(frame)==28 and not frame.duplicated(['dataset','origin','arm']).any(),'Wrong comparison roster')
    expected={(ds,o,a) for ds,origins in release['origins'].items() for o in origins for a in ARMS}
    need(set(frame[['dataset','origin','arm']].itertuples(index=False,name=None))==expected,'Missing forecast case')
    recomputed=frame.groupby(['dataset','arm'])[['rmsle','macro_stream_rmsle']].mean().sort_index()
    reported=means.set_index(['dataset','arm']).sort_index()
    np.testing.assert_allclose(recomputed.to_numpy(),reported[recomputed.columns].to_numpy(),rtol=1e-12)
    reconciled=0
    for row in frame[frame.dataset=='main'].itertuples():
        g=pd.read_csv(d/'main'/f'{row.origin}_{row.arm}_groups.csv')
        need(int(g.n.sum())==row.rows,'Wrong group counts')
        np.testing.assert_allclose([g.sse.sum(),np.sqrt(g.sse.sum()/g.n.sum()),np.sqrt(g.sse/g.n).mean()], [row.sse,row.rmsle,row.macro_stream_rmsle],rtol=1e-12)
        q=strata[(strata.origin==row.origin)&(strata.arm==row.arm)].set_index('stratum')
        for partition in [['zero','positive'],['meter0','meter1','meter2','meter3'],['days1_7','days8_28','days29_62']]:
            need(int(q.loc[partition,'rows'].sum())==row.rows,'Wrong stratum counts')
            np.testing.assert_allclose(q.loc[partition,'sse'].sum(),row.sse,rtol=1e-12)
        reconciled+=1
    intervals=[]
    for arm,comparisons in s['comparisons'].items():
        for ref,result in comparisons.items():
            for ds in ['main','external']:
                b=reported.loc[(ds,ref),'rmsle']; p=reported.loc[(ds,arm),'rmsle']; v=result[ds]
                if ds=='main':
                    np.testing.assert_allclose([v['reference_equal_origin_rmsle'],v['candidate_equal_origin_rmsle']],[b,p],rtol=1e-12)
                    gain=v['pooled_gain_pct']; lo,hi=v['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95']; kind='paired_site'
                else:
                    np.testing.assert_allclose([v['reference_primary'],v['candidate_primary']],[b,p],rtol=1e-12)
                    gain=v['relative_improvement_percent']; lo,hi=v['relative_improvement_percent_ci95_percentile']; kind='paired_7day_block'
                np.testing.assert_allclose(gain,100*(1-p/b),rtol=1e-10,atol=1e-10)
                intervals.append(dict(dataset=ds,candidate=arm,reference=ref,gain_pct=gain,lower95=lo,upper95=hi,interval=kind))
    ci=pd.DataFrame(intervals)
    expected_pairs={(ds,a,b) for ds in ['main','external'] for a,b in [('global2','half_control'),('generic2','half_control'),('conditional2','half_control'),('conditional2','global2'),('conditional2','generic2')]}
    need(len(ci)==10 and set(ci[['dataset','candidate','reference']].itertuples(index=False,name=None))==expected_pairs,'Missing paired contrast')
    ci.to_csv(d/'checked_contrasts.csv',index=False)
    old_path=TS/'reliability_hybrid_v1/scoring_v1/per_origin.csv'; old=pd.read_csv(old_path)
    added=old[old.arm.isin(['equal3_chronos','equal4'])].copy()
    for row in added.itertuples():
        matched=frame[(frame.dataset==row.dataset)&(frame.origin==row.origin)&(frame.arm=='half_control')].iloc[0]
        need(row.rows==matched.rows,'Different historical comparison cohort')
    context=pd.concat([frame[['dataset','origin','arm','rows','rmsle']],added[['dataset','origin','arm','rows','rmsle']]],ignore_index=True)
    context.to_csv(d/'matched_foundation_context.csv',index=False)
    context_means=context.groupby(['dataset','arm']).rmsle.mean()
    names={'main':'主資料集（三個起點）','external':'CU-BEMS（四個起點、同一實體建築）'}
    lines=['移除基礎模型：兩專家條件式融合結果','',
        '專家只有LightGBM與週期歷史平均；全域、一般條件及負載條件版本沿用既有融合方法的歷史切分、抽樣與最佳化設定。',
        'half_control＝固定各半；global2＝學習全域固定權重；generic2＝使用歷史均值、變異、預測距離及兩專家預測；conditional2＝再加入歷史覆蓋率、週期穩定度與零負載比例。',
        '21個實際模型擬合、28組完整預測均完成後才評分。以下均為開發分析，不是最終測試。','']
    for ds,label in names.items():
        lines += [label,'各起點RMSLE先計算，再等權平均；越低越好。']
        for arm in ARMS+['equal3_chronos','equal4']:
            lines.append(f'{arm}: {context_means.loc[(ds,arm)]:.6f}')
        lines.append('各起點：')
        for origin,part in frame[frame.dataset==ds].groupby('origin'):
            q=part.set_index('arm'); lines.append(origin+'；'+'；'.join(f'{a}={q.loc[a,"rmsle"]:.6f}' for a in ARMS))
        lines.append('配對探索性改善區間（正值較好）：')
        for row in ci[ci.dataset==ds].itertuples():
            lines.append(f'{row.candidate} 對 {row.reference}: {row.gain_pct:.3f}%，95%區間[{row.lower95:.3f}, {row.upper95:.3f}]%。')
        a=context_means.loc[(ds,'conditional2')]; b=context_means.loc[(ds,'generic2')]
        lines.append('加入負載條件的平均分數'+('優於' if a<b else '未優於')+'一般條件融合；是否穩定仍須結合上述區間與各起點差異判斷。')
        lines.append('')
    lines += ['主資料集條件融合相對固定平均的分層變化：']
    for label in ['zero','positive','days1_7','days8_28','days29_62','meter0','meter1','meter2','meter3']:
        q=strata[strata.stratum==label].groupby('arm').rmsle.mean();gain=100*(1-q['conditional2']/q['half_control'])
        lines.append(f'{label}: conditional2={q["conditional2"]:.6f}，half_control={q["half_control"]:.6f}，改善{gain:.3f}%。')
    daily=pd.read_csv(d/'daily_metrics.csv')
    need(len(daily)==16 and not daily.duplicated(['origin','arm']).any(),'Wrong daily metric roster')
    for origin,g in daily.groupby('origin'):
        for key in ['observed_stream_days','complete_stream_days','incomplete_observed_stream_days']:
            need(g[key].nunique()==1,'Unmatched daily coverage')
        need(int(g.iloc[0].complete_stream_days)>0,'No complete stream-days')
    dm=daily.groupby('arm')[['daily_energy_mae_kwh','daily_peak_mae_kw']].mean()
    lines += ['', 'CU-BEMS能源應用次要指標（四個起點等權平均）：']
    for arm in ARMS:
        lines.append(f'{arm}: 每分表每日能源MAE={dm.loc[arm,"daily_energy_mae_kwh"]:.6f} kWh；每日最大小時平均功率MAE={dm.loc[arm,"daily_peak_mae_kw"]:.6f} kW。')
    lines += ['僅計入具完整24小時觀測的分表日；不以零補缺失負載。這不是全棟建築同時尖峰，也不能直接推論電費或節能收益。', '', '解讀界線：',
        'equal3_chronos與equal4來自相同觀測列及相同預測起點的既有固定融合，提供方法選擇背景；此報告沒有為這兩個跨實驗對照新增配對信賴區間。',
        '本對照移除了基礎模型，能與稍後完成的三／四／五專家學習融合一起檢查基礎模型的增益。單靠本結果不能判定基礎模型無用。',
        '跨資料集仍包含各資料集自己的歷史校準，不是完全不調整權重的轉移。CU-BEMS的區間反映單棟建築內時間變異，不是建築間外推不確定性。',
        '預測起點的評估區間重疊，資料已用於開發；區間未校正反覆選模或多重比較。觀測未來天氣仍是既有資訊條件。',
        '條件式專家融合是既有方法類型，是否具足夠研究貢獻需由完整消融、泛化與能耗應用分析支持；目前不能據此主張演算法首創或全球最佳。']
    report=d/'兩專家條件融合結果_20261010.txt'; report.write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(d/'interpretation_validation.json',dict(status='PASS28_RESULTS_12_MAIN_GROUP_STRATUM_RECONCILIATIONS_AND10_PAIRED_POINT_REPLAYS',
        main_reconciliations=reconciled,paired_contrasts=len(ci),daily_metric_rows=len(daily),source_pins={str(p):sha(p) for p in [d/'summary.json',d/'per_origin.csv',d/'comparison.csv',d/'strata.csv',d/'daily_metrics.csv',old_path,Path(__file__)]},
        output_pins={str(p):sha(p) for p in [report,d/'checked_contrasts.csv',d/'matched_foundation_context.csv']},new_fits=0,target_reads=False))
    print(report,flush=True)


if __name__=='__main__': main()
