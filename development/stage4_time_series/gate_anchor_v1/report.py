"""Validate completed aggregate evidence for the uniform-anchor ablation."""
from experiment import *


def main():
    d=ROOT/'gate_scoring_v1';s=read(d/'summary.json');done=read(ROOT/'prediction_completion.json')
    need(s['status']=='COMPLETE42_UNIFORM_REFERENCE_ABLATION_COMPARISONS' and s['release_sha256']==sha(ROOT/'release.json'),'Incomplete scoring')
    need(done['gate_model_fits']==14 and len(done['predictions'])==42,'Incomplete predictions')
    verify(done['pins']);verify(done['historical_expert_pins']);release=read(ROOT/'release.json');verify(release['pins'])
    f=pd.read_csv(d/'per_origin.csv');old=pd.read_csv(PARENT/'gate_scoring_v1/per_origin.csv');means=pd.read_csv(d/'comparison.csv').set_index(['dataset','arm'])
    need(len(f)==42 and not f.duplicated(['dataset','origin','arm']).any(),'Wrong comparison roster')
    roster={(ds,o,a) for ds,origins in release['origins'].items() for o in origins for a in ARMS}
    need(set(f[['dataset','origin','arm']].itertuples(index=False,name=None))==roster,'Wrong origin/arm combinations')
    control=f[f.arm.isin(parent.ARMS)].merge(old,on=['dataset','origin','arm'],suffixes=('_new','_old'),validate='one_to_one')
    need(len(control)==28,'Missing controls')
    for key in ['rows','rmsle','macro_stream_rmsle']:
        np.testing.assert_allclose(control[key+'_new'],control[key+'_old'],rtol=1e-12,atol=1e-12)
    computed=f.groupby(['dataset','arm'])[['rmsle','macro_stream_rmsle']].mean().sort_index()
    np.testing.assert_allclose(computed,means.loc[computed.index,computed.columns],rtol=1e-12)
    for row in f[f.dataset=='main'].itertuples():
        g=pd.read_csv(d/'main'/f'{row.origin}_{row.arm}_groups.csv')
        need(int(g.n.sum())==row.rows,'Wrong group rows');np.testing.assert_allclose([g.sse.sum(),np.sqrt(g.sse.sum()/g.n.sum())],[row.sse,row.rmsle],rtol=1e-12)
    contrasts=[]
    for arm,refs in s['comparisons'].items():
        for ref,results in refs.items():
            for ds,v in results.items():
                b=means.loc[(ds,ref),'rmsle'];p=means.loc[(ds,arm),'rmsle']
                if ds=='main':
                    np.testing.assert_allclose([v['reference_equal_origin_rmsle'],v['candidate_equal_origin_rmsle']],[b,p],rtol=1e-12)
                    lo,hi=v['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95']
                else:
                    np.testing.assert_allclose([v['reference_primary'],v['candidate_primary']],[b,p],rtol=1e-12)
                    lo,hi=v['relative_improvement_percent_ci95_percentile']
                contrasts.append(dict(dataset=ds,candidate=arm,reference=ref,gain_pct=100*(1-p/b),lower95=lo,upper95=hi))
    c=pd.DataFrame(contrasts)
    expected={(ds,a,b) for ds in ['main','external'] for a,b in [('uniform_generic2','half_control'),('uniform_generic2','generic2'),('uniform_conditional2','half_control'),('uniform_conditional2','conditional2'),('uniform_conditional2','uniform_generic2')]}
    need(len(c)==10 and set(c[['dataset','candidate','reference']].itertuples(index=False,name=None))==expected,'Missing contrasts')
    c.to_csv(d/'checked_contrasts.csv',index=False)
    weights=[]
    for item in done['weight_diagnostics']:
        ds,o,a=item['dataset'],item['origin'],item['arm'];path=ROOT/'models'/f'{ds}_{o}'/(a+'.json');m=read(path)
        np.testing.assert_array_equal(m['prior'],[.5,.5]);need(m['optimizer_success'] is True,'Unconverged model')
        weights.append(dict(dataset=ds,origin=o,arm=a,mean_LGB_weight=item['mean_eligible_weights'][0],mean_weekly_weight=item['mean_eligible_weights'][1],iterations=m['iterations']))
    need(len(weights)==14,'Wrong fitted model count');pd.DataFrame(weights).to_csv(d/'weights_checked.csv',index=False)
    lines=['融合正則化基準消融：學得權重與各半權重','',
        '這項實驗在前一輪開發結果之後提出；不是獨立確認試驗。沒有改變訓練資料、抽樣、特徵、模型可表達的函數範圍、正則化強度或最佳化預算。',
        '原先以歷史資料學得的全域權重作為softmax與ridge基準；本次改為固定[0.5,0.5]。截距也受ridge約束，因此這不只是改變初始值。',
        '兩版都從零係數開始，但零係數對應的專家權重不同；因此本對照同時改變初始化的預測權重與正則化基準，不能把差異單獨歸因於其中一者。',
        'half_control＝固定平均；generic2／conditional2＝原基準的一般／負載條件模型；uniform_generic2／uniform_conditional2＝各半基準的對應模型。','']
    for ds,label in [('main','主資料集'),('external','CU-BEMS')]:
        lines.append(label+'：各起點RMSLE的等權平均（越低越好）')
        for a in ARMS:lines.append(f'{a}: {means.loc[(ds,a),"rmsle"]:.6f}')
        for row in c[c.dataset==ds].itertuples():
            lines.append(f'{row.candidate} 對 {row.reference}：改善{row.gain_pct:.3f}%，探索性95%區間[{row.lower95:.3f}, {row.upper95:.3f}]%。')
        lines.append('各起點的新模型：')
        for o,g in f[(f.dataset==ds)&f.arm.isin(NEW)].groupby('origin'):
            q=g.set_index('arm');lines.append(o+'；'+'；'.join(f'{a}={q.loc[a,"rmsle"]:.6f}' for a in NEW))
        lines.append('')
    daily=pd.read_csv(d/'daily_metrics.csv');need(len(daily)==24,'Wrong daily metric roster')
    for o,g in daily.groupby('origin'):
        need(g.complete_stream_days.nunique()==1,'Different daily coverage')
    dm=daily.groupby('arm')[['daily_energy_mae_kwh','daily_peak_mae_kw']].mean()
    lines+=['CU-BEMS次要能源指標：']
    for a in ['half_control','conditional2']+NEW:
        lines.append(f'{a}: 每分表每日能源MAE={dm.loc[a,"daily_energy_mae_kwh"]:.6f} kWh；每日最大小時平均功率MAE={dm.loc[a,"daily_peak_mae_kw"]:.6f} kW。')
    lines+=['','解讀限制：這項對照檢查權重基準設定（含其初始化），不能證明全新演算法或最佳文獻成績。',
        '主要比較看相同特徵下uniform與原基準的差異；負載特徵的額外價值看uniform_conditional2與uniform_generic2。',
        '主資料集使用site配對bootstrap；CU-BEMS使用7日區塊bootstrap，僅反映單棟建築內的時間變異。未校正多重比較與反覆開發。',
        '所有模型仍使用觀測未來天氣；各起點期間重疊，外部資料亦使用其自己的歷史校準。次要能源指標不代表實際節能或電費收益。']
    report=d/'融合權重基準消融_20261010.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf8')
    sources=[Path(__file__),d/'summary.json',d/'per_origin.csv',d/'comparison.csv',d/'daily_metrics.csv',PARENT/'gate_scoring_v1/per_origin.csv']
    write(d/'report_validation.json',dict(status='PASS42_SCORES_28_CONTROL_REPLAYS_18_GROUP_CHECKS_10_INTERVAL_POINTS_14_MODELS',
        source_pins={str(p):sha(p) for p in sources},output_pins={str(p):sha(p) for p in [report,d/'checked_contrasts.csv',d/'weights_checked.csv']},target_reads=False,new_fits=0))
    print(report,flush=True)


if __name__=='__main__':main()
