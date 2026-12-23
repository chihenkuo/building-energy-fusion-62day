"""Derive reviewable findings from completed fixed-checkpoint sensitivity scores."""
from pathlib import Path
import json,hashlib,csv
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=read(ROOT/'energy_completion_v3.json')
assert receipt['status']=='COMPLETE_TWO_DATASET_FIXED_CHECKPOINT_WEATHER_SENSITIVITY'
assert receipt['all_seven_forecasts_preceded_energy_scores'] and not receipt['final_test_read']
assert all(sha(Path(p))==h for p,h in receipt['score_pins'].items())
main=read(ROOT/'main_energy_scoring_v3/summary.json')
external=read(ROOT/'external_energy_scoring_v3/summary.json')
rows=[{'dataset':'ASHRAE','arm':r['arm'],'equal_origin_rmsle':r['rmsle'],'macro_stream_rmsle':r['macro_stream_rmsle']} for r in main['equal_origin_metrics']]
rows += [{'dataset':'CU-BEMS','arm':arm,'equal_origin_rmsle':r['rmsle_kw'],'macro_stream_rmsle':r['macro_stream_rmsle_kw']} for arm,r in external['equal_origin_metrics'].items()]
with (ROOT/'weather_comparison_v1.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
a=main['paired_cluster_intervals']['reference_climatology_to_blend_climatology']
b=external['paired_weekly_intervals']['reference_climatology_to_blend_climatology']
c=external['paired_daily_intervals']['reference_climatology_to_blend_climatology']['metrics']
report=f'''氣象可用性敏感度實驗：已完成結果（2026-10-09）

範圍：48個既有LightGBM檢查點、7個開發期預測起點；新增訓練0次。
先完成所有情境預測，再評分。未讀取最終封存測試資料。
比較未來已觀測氣象與僅依起點之前672小時建立的日內氣象平均替代值。
週期混合為既定50%對數尺度LightGBM/週歷史預測混合，非本次新發明。

相同氣象替代情境內，週期混合相對LightGBM的RMSLE改善：
ASHRAE：{a['pooled_gain_pct']:.4f}%；站點叢集95%區間{a['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95']}。
CU-BEMS：{b['relative_improvement_percent']:.4f}%；7日區塊95%區間{b['relative_improvement_percent_ci95_percentile']}。
CU-BEMS日累積能耗MAE改善{c['energy_absolute_error_kwh']['relative_mae_improvement_pct']:.4f}%；日尖峰MAE改善{c['peak_absolute_error_kw']['relative_mae_improvement_pct']:.4f}%。

替換氣象使週期混合的主資料RMSLE由1.014325升至1.039919（惡化2.52%），
外部RMSLE由0.345637升至0.347174（惡化0.44%）。
兩個資料集的對應站點/時間區塊95%區間均包含零變化；不能據此宣稱氣象
不重要或各站点都不敏感。僅有16個主資料站點，外部為單一實體建築。

解讀：歷史型態增益在這個過去資訊情境中仍存在，值得納入方法消融。
限制：模型原先用已觀測氣象訓練，此處只替換推論輸入；不是以實際氣象
預報訓練和校準的部署系統。日內平均不是精確的62天氣象預報。既有開發
資料已被反覆檢視，上述區間未校正模型搜尋與適應性決策，不是最終驗證。
CU-BEMS之其他簡單季節基線仍須同表保留，不能只對LightGBM報喜。
ASHRAE包含多種meter單位，不得將全體用量加總為kWh。

下一步：結合已排程的歷史資訊、零值機制、深度模型與自監督對照結果，
決定需要的新機制；定案後再獨立進行封存測試，不以本分析宣稱SOTA。
'''
(ROOT/'氣象可用性分析_20261009.txt').write_text(report,encoding='utf-8-sig')
(ROOT/'findings_receipt_v1.json').write_text(json.dumps({'status':'COMPLETE_DERIVED_FINDINGS','input_pins':receipt['score_pins'],
 'output_pins':{str(ROOT/n):sha(ROOT/n) for n in ['weather_comparison_v1.csv','氣象可用性分析_20261009.txt']},
 'analysis_scope':'Previously evaluated development origins; fixed-model sensitivity; no new fit or final-test access.'},ensure_ascii=False,indent=2),encoding='utf-8')
print(report)
