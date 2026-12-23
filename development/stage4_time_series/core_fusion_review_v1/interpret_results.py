"""Descriptive failure analysis of completed core results, no fitting or labels."""
from pathlib import Path
from datetime import datetime
import json,hashlib
import pandas as pd
import numpy as np
H=Path(__file__).resolve().parent;S=H.parent/'learned_hybrid_v3/gate_scoring_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
v=json.loads((H/'verification.json').read_text(encoding='utf8'))
assert v['status'].startswith('PASS_CORE84_')
for p,digest in v['source_pins'].items():assert sha(Path(p))==digest
f=pd.read_csv(S/'per_origin.csv');s=pd.read_csv(S/'strata.csv')
changes=[];omissions=[]
for arm,ref in [('conditional4','equal4'),('conditional3','generic3')]:
    a=s[s.arm==arm].set_index(['origin','stratum']);b=s[s.arm==ref].set_index(['origin','stratum'])
    assert a.index.equals(b.index) and a.rows.equals(b.rows)
    q=pd.DataFrame({'candidate_mse':a.sse/a.rows,'reference_mse':b.sse/b.rows}).groupby('stratum').mean()
    q['mse_change_percent']=100*(q.candidate_mse/q.reference_mse-1)
    for stratum,row in q.iterrows():changes.append(dict(candidate=arm,reference=ref,dataset='main',stratum=stratum,**row.to_dict()))
    for ds in ['main','external']:
        z=f[(f.dataset==ds)&f.arm.isin([arm,ref])].pivot(index='origin',columns='arm',values='rmsle')
        for origin in z.index:
            t=z.drop(index=origin)
            omissions.append(dict(dataset=ds,candidate=arm,reference=ref,omitted_origin=origin,
                candidate_rmsle=float(t[arm].mean()),reference_rmsle=float(t[ref].mean()),
                improvement_percent=float(100*(1-t[arm].mean()/t[ref].mean()))))
pd.DataFrame(changes).to_csv(H/'stratum_mse_changes.csv',index=False)
pd.DataFrame(omissions).to_csv(H/'origin_omission_changes.csv',index=False)
text='''核心融合完成結果與收斂判斷

已完成63個融合器擬合、84份預測與84個起點分數；独立核對24個平均、36份ASHRAE群組誤差、50個配對比較點估計。所有63個模型的收斂旗標、歷史校準時間、特徵移除與參數維度通過核對。重抽樣區間未獨立重跑，仍是探索性開發證據。

主要發現
四專家条件式融合的ASHRAE RMSLE為1.003504，劣於相同專家簡單平均0.982876，惡化2.099%；CU-BEMS為0.342916，較四專家平均0.344183改善0.368%，但未勝過三專家平均0.341000。兩個資料集均劣於各自的四專家全域權重模型。
三專家池為LightGBM、週期歷史與Chronos2，與初稿表3的LightGBM、週期歷史、hurdle池不同，不得混淆。加入歷史可靠度特徵後，ASHRAE相對generic3改善0.268%，探索性95%區間為−0.172%至0.812%；CU-BEMS惡化0.266%，區間為−0.516%至−0.040%（正數代表改善）。
移除零需求比例特徵在CU-BEMS四個起點均改善，平均相對完整三專家條件式模型改善0.112%；這是保留的負面機制證據，不依此重新挑选模型或增加調參。

失效條件分析
四專家條件式融合在ASHRAE六月、七月均劣於簡單平均，八月改善。其零需求與正需求的等起點平均log-space MSE分別增加6.866%與2.693%；三個預測距離分層均增加。這些是描述性誤差分解，不是因果歸因，也不是RMSLE改善率。
另保存所有起點省略分析；省略是重算既有評分，不是交叉驗證或重訓，不能拿有利省略取代全起點結果。

目前決策
不將核心條件式融合提升為最終優勝方法，不宣稱可靠度描述子帶來跨資料集一致增益。保留已固定的四專家匹配控制、五專家hurdle、非線性路由與普通堆疊對照，完成後一併判斷。繼續COFACTOR融合規則轉移；保留年度最終測試仍未執行。
目前最強的已完成固定融合仍是ASHRAE的half-hurdle plus half-E4（0.961003）與CU-BEMS的E3（0.341000），這是資料集依賴的開發結果，不是通用最優結論。
'''.replace('独立','獨立').replace('条件','條件').replace('挑选','挑選')
(H/'核心融合結果與收斂判斷.txt').write_text(text,encoding='utf8')
report=dict(status='COMPLETE_DESCRIPTIVE_FAILURE_ANALYSIS',checked_at=datetime.now().astimezone().isoformat(),
    stratum_contrasts=len(changes),origin_omission_contrasts=len(omissions),new_model_fits=0,new_target_reads=False,
    scope='Main stratum equal-origin MSE changes and saved-score origin omissions; no new significance test.',
    pins={str(p):sha(p) for p in [H/'verification.json',S/'per_origin.csv',S/'strata.csv',Path(__file__),
          H/'stratum_mse_changes.csv',H/'origin_omission_changes.csv',H/'核心融合結果與收斂判斷.txt']})
with (H/'failure_analysis.json').open('x',encoding='utf8') as out:json.dump(report,out,ensure_ascii=False,indent=2)
print(json.dumps({k:x for k,x in report.items() if k!='pins'},ensure_ascii=False))
print(pd.DataFrame(omissions).to_string(index=False))
