import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
df=pd.read_csv(ROOT/'scoring_v1/comparison.csv');per=pd.read_csv(ROOT/'scoring_v1/per_origin.csv')
daily=pd.read_csv(ROOT/'scoring_v1/external_daily.csv');s=read(ROOT/'scoring_v1/summary.json')
assert s['all77_predictions_before_scoring'] and s['control_metrics_replayed']
assert len(per)==77 and len(df)==22
wide=df.pivot(index='arm',columns='dataset',values='rmsle')
for ds in ['main','external']:wide[ds+'_gain_pct']=100*(1-wide[ds]/wide.loc['half_control',ds])
wide.to_csv(ROOT/'hybrid_comparison.csv',encoding='utf-8-sig')
both=wide.index[(wide.main_gain_pct>0)&(wide.external_gain_pct>0)].tolist()
means=daily.groupby('arm')[['daily_energy_mae_kwh','daily_peak_mae_kw']].mean()
means.to_csv(ROOT/'external_daily_comparison.csv',encoding='utf-8-sig')
lines=['組合模型第一輪實驗（2026-10-09）','',
 '已完成：11個版本 × 7個預測起點 = 77組完整預測與評分；主資料3起點、CU-BEMS外部資料4起點。',
 '使用已完成的LightGBM、週期歷史、TimesFM3、Chronos2預測。沒有重新訓練專家模型。',
 '先凍結組合規則並產生所有預測，再評分。原始資料與封存最終測試保持不變。','',
 'RMSLE越低越好；各資料集內比較，不可把兩者絕對值合併。',
 '版本 | 主資料RMSLE | 外部RMSLE(kW) | 主資料改善% | 外部改善%（相對原固定混合）']
for arm in ['half_control','equal3_chronos','equal3_timesfm','equal4','reliability2','reliability3_chronos','reliability3_timesfm','reliability4','no_support','no_stability','no_horizon']:
    r=wide.loc[arm];lines.append(f'{arm} | {r.main:.6f} | {r.external:.6f} | {r.main_gain_pct:.3f} | {r.external_gain_pct:.3f}')
lines+=['','版本定義：',
 'half_control：LightGBM與週期歷史的log預測各占一半。',
 'equal3_chronos / equal3_timesfm：在上述兩個分支加入指定基礎模型，三分支等權。',
 'equal4：四個分支等權。',
 'reliability：歷史分支權重由過去28天的觀測完整度、相同週時段變異、相鄰週變化與預測距離決定；其餘權重在非歷史分支等分。',
 '歷史權重限制在0.25至0.75。這是預先指定的啟發式公式，並非訓練出的權重，也不是已校準的不確定性。',
 'no_support / no_stability / no_horizon：從reliability4分別移除完整度、穩定度（含相鄰週變化）、預測距離因素。',
 '歷史不足的樣本全部沿用相同LightGBM回退預測，不因模型而刪除評分樣本。','',
 '主要判讀：',
 '1. 三分支Chronos組合與四分支平均都在兩資料集降低RMSLE；前者外部較佳，後者主資料較佳。',
 '2. 手寫動態權重尚未優於最佳固定平均。單純LightGBM／歷史的動態權重甚至在兩資料集都較差，不能宣稱權重機制已成功。',
 '3. 移除穩定度或距離項會使reliability4的RMSLE變差，但移除完整度項略好；目前完整度項的增益不成立。',
 '4. 不同損失有取捨，最低RMSLE未必同時有最低原單位MAE。外部每日電量與每小時平均功率最大值誤差另存external_daily_comparison.csv。','',
 '相對原固定混合的95%配對bootstrap區間（改善百分比；未做多重比較或模型搜尋調整）：']
for arm in ['equal3_chronos','equal4','reliability4']:
    v=s['contrasts_vs_half_control'][arm]
    a=v['main']['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95'];b=v['external']['relative_improvement_percent_ci95_percentile']
    lines.append(f'{arm}：主資料站點群集 [{a[0]:.3f}, {a[1]:.3f}]；外部7日區塊 [{b[0]:.3f}, {b[1]:.3f}]。')
lines+=['','限制與下一步：',
 '上述為已反覆使用的開發資料，不是封存測試；外部資料只有一棟實體建築。',
 '三分支Chronos組合的兩個区間均高於零，但不能消除搜尋選擇偏差，亦不是所有文獻的SOTA證據。',
 '基礎模型預訓練資料獨立性未完全確認，專家模型的天氣輸入也不同。',
 '集成、殘差修正及動態路由已有2025–2026相關研究，詳見prior_art_review.json。',
 '下一階段應用真正預測起點之前的時間外預測，學習全域凸組合與條件式權重；用相同資料量對照上述固定平均與一般gate。',
 '貢獻需落在可驗證的建築負載機制與泛化，例如週期失穩、歷史不足、停載／非零行為、預測距離；不能只依模型名稱拼接命名新模型。',
 'COFACTOR 45棟建築已有資料準備及12組歷史基線預測；本輪組合尚未在COFACTOR驗證。']
(ROOT/'組合模型實驗結果_20261009.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
write(ROOT/'decision_v1.json',{'status':'COMPLETE_FIRST_HYBRID_SCREEN','prediction_sets':77,'both_dataset_point_improvements':both,
 'main_best':wide.main.idxmin(),'external_best':wide.external.idxmin(),'heuristic_gate_beats_best_fixed_average':False,
 'promising_conventional_control':'equal3_chronos','new_primary_promoted':False,'algorithmic_novelty_proven':False,'final_test_read':False,
 'source_pins':{str(p):sha(p) for p in [ROOT/'release_v1.json',ROOT/'prediction_completion.json',ROOT/'scoring_v1/summary.json',ROOT/'scoring_v1/comparison.csv',ROOT/'scoring_v1/per_origin.csv',ROOT/'prior_art_review.json',Path(__file__)]}})
print(wide.to_string());print('BOTH',both)
