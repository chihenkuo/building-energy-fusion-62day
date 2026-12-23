"""Post-completion numerical replay and interpretation; reads scored artifacts only."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent;OUT=H/'gate_scoring_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
done=read(H/'prediction_completion.json');summary=read(OUT/'summary.json')
assert done['status']=='COMPLETE63_THREE_EXPERT_FORECASTS_28_FITS'
assert summary['status']=='COMPLETE63_THREE_EXPERT_HURDLE_COMPARISONS'
assert done['gate_model_fits']==summary['gate_fits']==28
assert done['release_sha256']==summary['release_sha256']==sha(H/'release.json')
assert done['outer_targets_read'] is False and done['final_test_read'] is False
frame=pd.read_csv(OUT/'per_origin.csv');controls=pd.read_csv(H/'control_replay.csv');strata=pd.read_csv(OUT/'strata.csv')
assert len(frame)==63 and not frame.duplicated(['dataset','origin','arm']).any()
assert set(frame.arm)==set(read(H/'release.json')['arms'])
for row in controls.to_dict('records'):
    current=frame[(frame.dataset==row['dataset'])&(frame.origin==row['origin'])&(frame.arm==row['arm'])].iloc[0]
    for key in ['rows','rmsle','macro_stream_rmsle']:np.testing.assert_allclose(current[key],row[key],rtol=1e-12,atol=1e-12)
partitions=[['meter0','meter1','meter2','meter3'],['zero','positive'],['days1_7','days8_28','days29_62']]
partition_count=0
for row in frame[frame.dataset=='main'].to_dict('records'):
    np.testing.assert_allclose(row['rmsle'],np.sqrt(row['sse']/row['rows']),rtol=1e-12)
    for labels in partitions:
        s=strata[(strata.origin==row['origin'])&(strata.arm==row['arm'])&strata.stratum.isin(labels)]
        assert len(s)==len(labels) and s.rows.sum()==row['rows']
        np.testing.assert_allclose(s.sse.sum(),row['sse'],rtol=1e-12);partition_count+=1
means=frame.groupby(['dataset','arm']).rmsle.mean();rows=[]
for candidate,refs in summary['comparisons'].items():
    for reference,pair in refs.items():
        for dataset,result in pair.items():
            point=100*(1-means[dataset,candidate]/means[dataset,reference])
            if dataset=='main':
                reported=result['pooled_gain_pct'];ci=result['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95'];unit='site_id_16'
            else:
                reported=result['relative_improvement_percent'];ci=result['relative_improvement_percent_ci95_percentile'];unit='7_day_temporal_block'
            np.testing.assert_allclose(point,reported,rtol=1e-10,atol=1e-10)
            rows.append(dict(dataset=dataset,candidate=candidate,reference=reference,gain_pct=point,lower95=ci[0],upper95=ci[1],resampling=unit))
assert len(rows)==34 and partition_count==81
pd.DataFrame(rows).to_csv(OUT/'checked_contrasts.csv',index=False)
def mean(ds,arm):return means[ds,arm]
lines=['三專家 hurdle 融合實驗結果','',
 '範圍：LightGBM、四週相同週期歷史均值與 ordinary hurdle 三個專家；28 次實際權重擬合、63 組完整預測。主資料集三個起點、CU-BEMS 四個起點。全部預測先完成再評分。',
 '這是反覆使用開發資料後新增的模型池對照，不是独立最終測試，也不是 TimeXL 實驗。','',
 '各起點 RMSLE 等權平均，越低越好：']
for arm in ['half_control','hurdle','equal3_hurdle','global3','generic3','conditional3','head_conditional3','half_hurdle_equal4','equal3_chronos']:
    lines.append(f'{arm}: ASHRAE {mean("main",arm):.6f}; CU-BEMS {mean("external",arm):.6f}')
lines+=['','关键成對比較，相對改善百分比；正值代表候選較好：']
for candidate,reference in [('conditional3','generic3'),('conditional3','equal3_hurdle'),('conditional3','half_hurdle_equal4'),('conditional3','equal3_chronos'),('head_conditional3','conditional3')]:
    for row in rows:
        if (row['candidate'],row['reference'])==(candidate,reference):
            lines.append(f'{row["dataset"]} {candidate} vs {reference}: {row["gain_pct"]:+.3f}% [{row["lower95"]:+.3f}, {row["upper95"]:+.3f}]')
lines+=['',
 '判讀：條件權重相對一般權重在主資料集有小幅改善，但未在 CU-BEMS 重現。相對固定三專家均值，主資料集區間跨零；外部資料有改善。這兩種對照回答不同問題，不能混為一項通用機制證據。',
 '加入兩個 hurdle 預測分支資訊未改善目前條件式三專家模型；CU-BEMS 的成對區間為負，主資料集跨零。這是特定模型池下的結果，不能替尚未完成的五專家試驗下結論。',
 '條件式三專家模型在主資料集遜於既有 half_hurdle_equal4，在 CU-BEMS 遜於既有 equal3_chronos，因此不提升為主方法。保留為模型池及資訊增量的消融證據。',
 '限制：區間未校正多重比較或全專案模型搜尋，條件於已擬合模型，尚無訓練種子重複。CU-BEMS 是單一實體建築中的多個計量序列。新五組方案共同使用 2/3 LightGBM + 1/3 hurdle 的歷史不足回退；既有對照保留不同回退規則。原樹模型仍有實際未來天氣輸入，不能當成可部署天氣預報設定。',
 '驗證：28 組舊對照重算吻合、81 組分層筆數與平方誤差和吻合、34 個成對改善點估計吻合。此判讀只讀既有分數及統計檔，未另讀原始目標值。']
report=OUT/'三專家hurdle融合判讀_20261010.txt';report.write_text('\n'.join(lines).replace('独立','獨立').replace('关键','關鍵'),encoding='utf8')
inputs=[H/'release.json',H/'prediction_completion.json',H/'control_replay.csv',OUT/'summary.json',OUT/'per_origin.csv',OUT/'strata.csv',Path(__file__)]
outputs=[report,OUT/'checked_contrasts.csv']
validation=dict(status='PASS63_SCORES_28_CONTROL_REPLAYS_81_PARTITIONS_34_PAIRED_POINTS',source_pins={str(p):sha(p) for p in inputs},output_pins={str(p):sha(p) for p in outputs},new_fits_in_review=0,new_target_reads=False,primary_promoted=False)
(OUT/'review_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf8')
print(validation['status']);print(report)
