"""Interpret completed validation-policy ablations; no labels or new fits."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
path=ROOT/'scoring_v1/scoring_receipt.json';r=read(path)
assert r['status']=='PASS_VALIDATION_SUPPORT_DEVELOPMENT_SCORING' and all(r['checks'].values())
cost=pd.read_csv(ROOT/'scoring_v1/fit_cost.csv');assert len(cost)==24
rows=[]
for system,value in r['equal_origin_metrics'].items():
    parent=system.split('__')[-1]
    p=r['equal_origin_metrics'][parent]
    rows.append({'system':system,'rmsle':value['equal_origin_rmsle'],'macro':value['equal_origin_macro'],
      'gain_pct_vs_own_original':100*(1-value['equal_origin_rmsle']/p['equal_origin_rmsle']),
      'meter0_rmsle':value['equal_origin_per_meter_rmsle']['0']})
df=pd.DataFrame(rows);df.to_csv(ROOT/'validation_policy_comparison.csv',index=False,encoding='utf-8-sig')
changed=[]
for origin,metrics in r['origin_metrics'].items():
    for system,v in metrics.items():
        if '__' not in system:continue
        parent=system.split('__')[-1]
        for meter in ['1','2','3']:np.testing.assert_equal(v['per_meter_rmsle'][meter],metrics[parent]['per_meter_rmsle'][meter])
        if v['rmsle']!=metrics[parent]['rmsle']:changed.append({'origin':origin,'system':system,'delta_rmsle':v['rmsle']-metrics[parent]['rmsle']})
fit_summary=cost.groupby('arm')[['seconds','training_and_backend_preparation_wall_seconds','restored_model_prediction_wall_seconds']].sum()
fit_summary.to_csv(ROOT/'validation_policy_compute.csv')
blend='fixed_half_lgb_xgb_family_winners';a=df.set_index('system')
lines=['早停驗證資料控制：完整24次擬合結果（2026-10-09）','',
 '問題：只改變早停驗證樣本的清理與已見電表條件，能否解釋原樹模型組合的六月失敗？',
 '保持訓練與重訓樣本、特徵、超參數不變；僅重新訓練電表類型0，其餘電表預測完全沿用。',
 '主資料三個預測起點，各評估完整62天。所有原始評分樣本仍保留。','',
 '三起點等權平均RMSLE：',f"原LightGBM255／XGBoost10固定組合：{a.loc[blend,'rmsle']:.9f}",
 f"清理驗證資料後：{a.loc['clean_validation__'+blend,'rmsle']:.9f}（改善{a.loc['clean_validation__'+blend,'gain_pct_vs_own_original']:.4f}%）",
 f"再限定訓練時已出現電表：{a.loc['clean_seen_validation__'+blend,'rmsle']:.9f}（改善{a.loc['clean_seen_validation__'+blend,'gain_pct_vs_own_original']:.4f}%）",'',
 '判讀：效果很小，未能修復原組合的主要問題。不能將驗證資料組成單獨認定為六月失敗的主因。',
 '這也不是清理完全無效的證明：此實驗只檢驗兩種具體驗證政策，樣本數與族群同時改變，仍有外推限制。',
 'LightGBM255的清理加已見電表版本略有改善；XGBoost10對相同限制反而略差，應保留負面結果。',
 '原模型未通過的門檻維持原判定，不因這次小幅修正重新標為成功。',
 '研究優先方向仍為週期歷史與基礎模型的互補性，以及用歷史時間外誤差學習組合；不把驗證清理包裝為新模型。','',
 '所有結果均屬反覆使用的開發資料；未開啟封存測試，也沒有新架構或SOTA主張。']
(ROOT/'驗證資料控制結果_20261009.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
with (ROOT/'interpretation_v1.json').open('x',encoding='utf-8') as f:json.dump({'status':'COMPLETE_VALIDATION_POLICY_INTERPRETATION','new_fits':0,
  'completed_parent_fits':24,'changed_origin_systems':changed,'primary_failure_explained_by_these_controls':False,'final_test_read':False,
  'source_pins':{str(p):sha(p) for p in [path,ROOT/'scoring_v1/fit_cost.csv',Path(__file__)]}},f,indent=2)
print(df.to_string(index=False));print('ORIGINS_CHANGED',sorted({x['origin'] for x in changed}))
