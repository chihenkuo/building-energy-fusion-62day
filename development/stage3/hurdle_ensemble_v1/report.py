from pathlib import Path
import json,hashlib
import pandas as pd
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
s=json.loads((HERE/'scoring/summary.json').read_text(encoding='utf8'))
assert s['status']=='PASS_TWELVE_SCORE_FIXED_HURDLE_ENSEMBLE_SCREEN' and s['control_replays']==6
d=pd.read_csv(HERE/'scoring/per_origin.csv')
assert len(d)==12 and not d.duplicated(['origin','arm']).any()
labels={'hurdle':'零負載分離模型','equal4':'原四專家平均','half_hurdle_equal4':'分離模型與四專家各半','replace_direct_quarter':'以分離模型替換直接回歸分支'}
lines=['較佳模型的結合實驗與下一步貢獻方向','日期：2026-10-10','','一、已實際完成的融合比較','在相同三個 ASHRAE 開發起點，新增兩種固定組合。先凍結公式與輸入雜湊，產生全部六組新預測，再啟動獨立評分。原四專家與分離模型的六組對照分數全部重現。沒有新擬合或權重搜尋。','','起點           原四專家      分離模型      各半融合      替換回歸分支']
for origin,g in d.groupby('origin'):
    a=g.set_index('arm').rmsle
    lines.append(origin+'    '+'      '.join(f'{a[k]:.6f}' for k in ['equal4','hurdle','half_hurdle_equal4','replace_direct_quarter']))
m=s['equal_origin_rmsle']
lines.append('起點等權平均   '+'      '.join(f'{m[k]:.6f}' for k in ['equal4','hurdle','half_hurdle_equal4','replace_direct_quarter']))
lines+=['','數字為 RMSLE，越低越好。所有融合都在 log(1+y) 預測空間進行，並非原始能耗的算術平均。',
'原四專家為 LightGBM、四週同時段歷史、Chronos2、TimesFM3。各半融合給分離模型 50% 權重、原四個專家各 12.5%。替換版給分離模型 25%，其餘三個原專家各 25%。對歷史不足資料，原三個專家的既有 LightGBM 回退保留，因此替換版在這些列等於 25% 分離模型加 75% 原 LightGBM。',
'兩個新版本都按事先固定公式計算，没有根據本輪分數最佳化權重。這仍是看過先前開發結果後提出的自適應開發實驗。','','二、相對改善與探索性區間']
for c in s['comparisons']:
    lines.append(f"{labels[c['arm']]} 相對 {labels[c['baseline']]}：改善 {c['gain_pct']:.2f}%；95% 區間 {c['low95']:.2f}%–{c['high95']:.2f}%。")
lines+=['區間以 16 個 site 成對重抽樣 2,000 次，跨起點共用權重。三起點區間重疊，並非三個獨立群體；區間未納入訓練種子變異或校正模型搜尋、多重比較。',
'若區間跨零，只能說點估計改善，不能宣稱優勢已獲穩健支持；即使區間未跨零，也只是目前開發程序下、固定模型的探索性結果。','','三、元件消融提供的設計依據',
'另完成三起點×四版本的 12 組元件比較：直接回歸 1.086473、出現機率乘直接回歸 1.140281、只用正負載回歸 1.225028、出現機率乘正負載回歸 0.986039。兩個單獨元件在三起點整體均退步，配合才改善。',
'正負載回歸的非零部分準確，但對零負載高估；出現機率修正其中部分誤差。元件可解釋性已有證據，但條件期望分解與 hurdle 都是既有概念，不應包裝成新演算法。',
'元件細節與數值位於 ../hurdle_factorial_v1/零負載分離元件消融_20261010.txt。','','四、正在推進的新增機制',
'下一個研究候選是依建築負載狀況學習專家權重：觀測完整度、週期穩定性、相鄰週變化、零負載比例與預測距離。已有實作與流程檢查，專案所需的歷史時間外預測仍待排程完成，尚不能聲稱這個學習式機制有效。',
'權重模型只能以預測起點之前的時間外預測與目標訓練，需對照固定平均、全域學習權重、一般條件式權重，以及逐項移除建築負載資訊。相關排程與版本位於 stage4_time_series/learned_hybrid_v2。',
'TabM 的分類／正負載分離對照及 CU-BEMS 外部分離模型正在訓練。新的兩種固定融合尚未完成外部重現；不能把本報告 ASHRAE 的改善推論成跨資料集成果。',
'COFACTOR 的第三資料集評估與來源權重轉移已有獨立排程。需區分在新資料重新訓練模型、只轉移融合權重、以及整個系統零樣本泛化。','','五、可用於論文的主張邊界',
'目前新增了可重現的模型互補性比較和元件消融。平均或替換分支本身不足以構成演算法創新；需等条件式機制相對強基線與一般 gating 的額外收益、外部驗證、失敗條件與計算成本證据。',
'所有本報告數值仍為反覆使用的開發資料結果，並非封存最終測試，也不代表已超過同資料集所有文獻。不同資料切分、預測距離、負載單位與目標不可直接排名。',
'保留零／正負載、meter 類別與 macro 指標，避免只挑整體 RMSLE 的有利結果。機率品質及六月零負載仍是需討論的限制。','','追溯：release.json、prediction_completion.json、scoring/summary.json、scoring/per_origin.csv、scoring/strata.csv、scoring/paired_site_intervals.csv。']
out=HERE/'較佳模型融合與消融結果_20261010.txt'
with out.open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'release.json',HERE/'prediction_completion.json',HERE/'scoring/summary.json',HERE/'scoring/per_origin.csv',out,Path(__file__)]}
with (HERE/'report_qa.json').open('x',encoding='utf8') as f:json.dump({'status':'PASS_REPORT_BOUND_TO_TWELVE_SCORE_COMPLETED_SCREEN','created_at':datetime.now(timezone.utc).isoformat(),'pins':pins,'scores':12,'control_replays':6},f,ensure_ascii=False,indent=2)
print('\n'.join(lines[:25]))
