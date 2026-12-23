"""Review saved scores only; no target decoding or model selection."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'gate_scoring_v1'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
done=read(ROOT/'prediction_completion.json');summary=read(OUT/'summary.json')
assert done['status']=='COMPLETE28_FIXED_INTERACTION_FORECASTS'
assert summary['status']=='COMPLETE28_FIXED_INTERACTION_COMPARISONS'
assert done['release_sha256']==summary['release_sha256']==sha(ROOT/'release.json')
assert done['new_fits']==0 and done['outer_targets_read'] is False
f=pd.read_csv(OUT/'per_origin.csv');controls=pd.read_csv(ROOT/'control_replay.csv');s=pd.read_csv(OUT/'strata.csv')
assert len(f)==28 and len(controls)==21 and not f.duplicated(['dataset','origin','arm']).any()
for row in controls.to_dict('records'):
    cur=f[(f.dataset==row['dataset'])&(f.origin==row['origin'])&(f.arm==row['arm'])].iloc[0]
    for k in ['rows','rmsle','macro_stream_rmsle']:np.testing.assert_allclose(cur[k],row[k],rtol=1e-12,atol=1e-12)
partitions=0
for row in f[f.dataset=='main'].to_dict('records'):
    np.testing.assert_allclose(row['rmsle'],np.sqrt(row['sse']/row['rows']),rtol=1e-12)
    for labels in [['meter0','meter1','meter2','meter3'],['zero','positive'],['days1_7','days8_28','days29_62']]:
        x=s[(s.origin==row['origin'])&(s.arm==row['arm'])&s.stratum.isin(labels)]
        assert len(x)==len(labels) and x.rows.sum()==row['rows']
        np.testing.assert_allclose(x.sse.sum(),row['sse'],rtol=1e-12);partitions+=1
means=f.groupby(['dataset','arm']).rmsle.mean();contrasts=[]
for candidate,refs in summary['comparisons'].items():
    for reference,pair in refs.items():
        for ds,result in pair.items():
            point=100*(1-means[ds,candidate]/means[ds,reference])
            if ds=='main':
                reported=result['pooled_gain_pct'];ci=result['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95']
            else:
                reported=result['relative_improvement_percent'];ci=result['relative_improvement_percent_ci95_percentile']
            np.testing.assert_allclose(point,reported,rtol=1e-10,atol=1e-10)
            contrasts.append(dict(dataset=ds,candidate=candidate,reference=reference,gain_pct=point,lower95=ci[0],upper95=ci[1]))
assert partitions==36 and len(contrasts)==6
pd.DataFrame(contrasts).to_csv(OUT/'checked_contrasts.csv',index=False)
p=f.pivot(index=['dataset','origin'],columns='arm',values='rmsle')**2
interaction=pd.DataFrame({'lstm_change_without_hurdle':p.equal5_lstm-p.equal4,
    'lstm_change_with_hurdle':p.half_hurdle_equal5_lstm-p.half_hurdle_equal4})
interaction['descriptive_difference_of_changes']=interaction.lstm_change_with_hurdle-interaction.lstm_change_without_hurdle
interaction.to_csv(OUT/'descriptive_mse_interaction.csv')
stratum=s.groupby(['arm','stratum']).rmsle.mean().unstack(0)
stratum['both_vs_hurdle_gain_pct']=100*(1-stratum.half_hurdle_equal5_lstm/stratum.half_hurdle_equal4)
stratum.to_csv(OUT/'main_stratum_comparison.csv')
lines=['hurdle 與 LSTM 固定組合消融結果','',
 '設計：四模型均值、加入 LSTM 的五模型均值、hurdle＋四模型均值，以及新增 hurdle＋五模型均值。hurdle 權重固定 0.5，其餘五個模型各 0.1；未搜尋比例。',
 '範圍：主資料集 3 個起點、CU-BEMS 4 個起點；7 組新增預測與 21 組舊對照，共 28 組評分、0 次新模型擬合。所有新預測先存檔再評分。',
 '這是依既有結果提出的開發階段消融，尚未使用保留最終測試資料。','',
 '各起點 RMSLE 等權平均，越低越好：']
for arm in ['equal4','equal5_lstm','half_hurdle_equal4','half_hurdle_equal5_lstm']:
    lines.append(f'{arm}: ASHRAE {means["main",arm]:.6f}; CU-BEMS {means["external",arm]:.6f}')
lines+=['','新增組合相對既有對照的改善百分比（正值較好）；主資料以 16 個場址重抽樣，CU-BEMS 以 7 天區塊重抽樣：']
for r in contrasts:lines.append(f'{r["dataset"]} vs {r["reference"]}: {r["gain_pct"]:+.3f}% [{r["lower95"]:+.3f}, {r["upper95"]:+.3f}]')
lines+=['','主資料集新增組合相對 hurdle＋四模型的分層改善：']
for label in ['zero','positive','days1_7','days8_28','days29_62']:
    lines.append(f'{label}: {stratum.loc[label,"both_vs_hurdle_gain_pct"]:+.3f}%')
lines+=['',
 '判讀界限：固定平均本身不構成新架構。此消融可檢查兩個組件是否值得共同保留，不能直接證明可發表的創新性。',
 '描述性交互作用表使用各起點 MSE 的差中之差。加入 hurdle 後 LSTM 的權重改變幅度被減半，因此不能把該量當成因果交互作用或純粹機制證據。',
 '同一 hurdle 條件內兩組的歷史不足回退相同；不同 hurdle 條件之間回退不同。全部區間未校正多重比較、反覆模型搜尋或訓練隨機性。',
 'CU-BEMS 為單一實體建築的多計量序列，使用外部訓練資料重新擬合基模型；不代表未調整權重的跨建築泛化。樹模型使用實際未來天氣；基礎模型预訓練資料獨立性未經證明。',
 '驗證：21 組對照評分吻合、36 組分層筆數與 SSE 加總吻合、6 個成對比較點估計吻合。本判讀只讀已完成統計，不另讀目標資料。']
report=OUT/'hurdle_LSTM組合消融判讀_20261010.txt';report.write_text('\n'.join(lines).replace('预訓練','預訓練'),encoding='utf8')
sources=[ROOT/'release.json',ROOT/'prediction_completion.json',ROOT/'control_replay.csv',OUT/'summary.json',OUT/'per_origin.csv',OUT/'strata.csv',Path(__file__)]
validation=dict(status='PASS28_SCORES_21_CONTROL_REPLAYS_36_PARTITIONS_6_PAIRED_POINTS',source_pins={str(x):sha(x) for x in sources},report_sha256=sha(report),new_target_reads=False,new_fits=0,novelty_proven=False)
(OUT/'review_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf8')
print(validation['status']);print('\n'.join(lines))
