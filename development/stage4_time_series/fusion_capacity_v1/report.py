"""Reconcile diagnostic aggregates before writing the research interpretation."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;O=H/'results'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
done=read(O/'completion.json');assert done['status']=='PASS_SEVEN_ORIGIN_FIVE_EXPERT_CAPACITY_DIAGNOSTICS'
for name,pin in done['artifact_pins'].items():assert sha(Path(name))==pin
assert len(done['control_replays'])==21
df=pd.read_csv(O/'per_origin_capacity.csv');w=pd.read_csv(O/'winner_credits.csv');pairs=pd.read_csv(O/'hurdle_error_pairs.csv')
assert df.groupby(['dataset','origin']).ngroups==7
errors=[c for c in df if c.endswith('_sse')]
for (dataset,origin),group in df.groupby(['dataset','origin']):
    g=group.set_index('stratum');total=g.loc['all'];parts=[['eligible','fallback'],['zero','positive'],['horizon1_7','horizon8_28','horizon29_62'],[x for x in g.index if x.startswith('meter')]]
    for names in parts:
        names=[x for x in names if x in g.index]
        assert int(g.loc[names,'n'].sum())==int(total.n)
        np.testing.assert_allclose(g.loc[names,errors].sum().to_numpy(dtype=float),total[errors].to_numpy(dtype=float),rtol=1e-11,atol=1e-9)
for low,high in [('oracle_convex5','oracle_convex4'),('oracle_convex5','oracle_select5'),('oracle_select5','oracle_select4'),('oracle_convex5','half_hurdle_equal4'),('oracle_convex4','equal4')]:
    assert (df[low+'_sse']<=df[high+'_sse']+1e-7).all()
np.testing.assert_allclose(df.outside5_fraction,df.all5_under_fraction+df.all5_over_fraction,atol=1e-12)
np.testing.assert_allclose(df.outside4_fraction-df.outside5_fraction,df.new_target_bracket_fraction,atol=1e-12)
np.testing.assert_allclose(w.groupby(['dataset','origin','stratum']).tie_shared_winner_fraction.sum(),1,atol=1e-12)
average=pd.read_csv(O/'equal_origin_capacity.csv');columns=[c for c in df if c.endswith(('_rmsle','_fraction'))]
expected=df.groupby(['dataset','stratum'])[columns].mean().sort_index();actual=average.set_index(['dataset','stratum']).sort_index()
np.testing.assert_allclose(actual[columns],expected,rtol=1e-12,atol=1e-12)
allrows=average[average.stratum=='all'];lines=['五專家融合的互補性與可修正誤差範圍','日期：2026-10-10','','本次新增hurdle與原四專家的比較，使用已評分的七個開發起點；没有新增訓練，也沒有調整既有融合權重。21個控制分數重現通過。','','如何閱讀','理想選擇器知道每一筆答案後，挑誤差最小的專家；理想凸組合則知道答案後，在專家預測的最小值至最大值之間任意選擇。兩者均不可部署，只是事後診斷下界，不能列為本方法的實測成績。','','整體結果（各起點RMSLE等權平均）']
for r in allrows.to_dict('records'):
    label='主資料集' if r['dataset']=='main' else 'CU-BEMS'
    lines += [f"{label}：既有各半hurdle融合 {r['half_hurdle_equal4_rmsle']:.6f}；四專家理想凸組合下界 {r['oracle_convex4_rmsle']:.6f}；五專家理想凸組合下界 {r['oracle_convex5_rmsle']:.6f}。",
     f"真值仍在五專家範圍外的比例 {100*r['outside5_fraction']:.2f}%；其中全部低估 {100*r['all5_under_fraction']:.2f}%、全部高估 {100*r['all5_over_fraction']:.2f}%。",
     f"hurdle比原四個專家中的最佳者還準的列比例 {100*r['hurdle_strictly_beats_best4_fraction']:.2f}%；加入hurdle後新納入預測範圍的真值比例 {100*r['new_target_bracket_fraction']:.2f}%。"]
lines+=['','可學習權重適用列與回退列']
for r in average[average.stratum.isin(['eligible','fallback'])].to_dict('records'):
    lines.append(f"{r['dataset']} / {r['stratum']}：各半融合 {r['half_hurdle_equal4_rmsle']:.6f}；五專家事後下界 {r['oracle_convex5_rmsle']:.6f}；全部同方向失誤比例 {100*r['outside5_fraction']:.2f}%。")
lines+=['','研究含義','真值位於全部專家範圍外時，非負且權重和為1的融合無法完全修正該筆誤差。這是模型族的限制，而不是最佳化演算法尚未收斂的證據。','真值位於範圍內只表示理想加權存在；不表示可由預測當時的資訊找出那些權重。是否可學習，仍須看已凍結的歷史校準與外部驗證結果。','回退列不參與條件權重學習；改善若主要來自回退規則，不能歸因於歷史可靠度特徵。','零負載與正負載結果分開留在CSV中。勝出比例採平手均分，避免多個相同回退預測被算成第一個模型的勝利。','現有融合配方與待跑權重實驗保持不變。本分析用于解釋結果，不能以這些事後下界替代真正測試表現。','','限制','重複使用的開發資料；主資料集起點重疊，不能視為獨立重複；CU-BEMS只有一棟建築。這些比例與相關性是描述性結果，不是因果機制證明或跨資料集成功的證據。']
(H/'五專家互補性與融合限制_20261010.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
result={'status':'PASS21_CONTROL_REPLAYS_AND_7_ORIGIN_AGGREGATE_IDENTITIES','new_target_reads':0,'new_fits':0,'oracle_values_are_achievable_claims':False,'partitions_reconciled':['eligibility','zero_positive','horizon','meter'],'source_pins':done['artifact_pins'],'report_sha256':sha(H/'五專家互補性與融合限制_20261010.txt'),'report_script_sha256':sha(Path(__file__))}
(H/'report_qa.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(result['status']);print(allrows.to_string(index=False))
