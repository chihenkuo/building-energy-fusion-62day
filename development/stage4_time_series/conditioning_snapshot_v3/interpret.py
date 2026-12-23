"""Check subgroup tradeoffs across both completed origins; no selection/refitting."""
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
H=Path(__file__).resolve().parent;D=H/'two_origin_results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=json.loads((D/'summary.json').read_text(encoding='utf8'))
assert s['status']=='COMPLETE48_JUNE_JULY_CONDITIONING_SCORE_REVIEW'
for path,digest in s['source_pins'].items():assert sha(Path(path))==digest
d=pd.read_csv(D/'overall.csv');st=pd.read_csv(D/'strata.csv');rows=[]
for family in sorted(d.family.unique()):
    for arm in ['mask_fill','target_floor','mask_fill_target_floor']:
        for origin in sorted(d.origin.unique()):
            part=st[st.family.eq(family)&st.origin.eq(origin)]
            ref=part[part.arm.eq('native')].set_index('stratum');new=part[part.arm.eq(arm)].set_index('stratum')
            vals={}
            for group in ['all','zero','positive']:
                a=ref.loc[group];b=new.loc[group];assert a.rows==b.rows
                np.testing.assert_allclose([a.rmsle,b.rmsle],np.sqrt([a.sse/a.rows,b.sse/b.rows]),rtol=1e-12)
                vals[group+'_gain_pct']=100*(1-b.rmsle/a.rmsle)
                vals[group+'_delta_sse']=b.sse-a.sse
            np.testing.assert_allclose(vals['all_delta_sse'],vals['zero_delta_sse']+vals['positive_delta_sse'],rtol=1e-10,atol=1e-7)
            rows.append({'origin':origin,'family':family,'arm':arm,**vals})
f=pd.DataFrame(rows);assert len(f)==36
f.to_csv(D/'zero_positive_tradeoffs.csv',index=False)
rule=[]
for (family,arm),g in f.groupby(['family','arm']):
    assert len(g)==2
    rule.append({'family':family,'arm':arm,'overall_better_both':bool(g.all_gain_pct.gt(0).all()),'zero_and_positive_better_both':bool(g[['zero_gain_pct','positive_gain_pct']].gt(0).all().all()),'overall_better_but_zero_worse_count':int((g.all_gain_pct.gt(0)&g.zero_gain_pct.lt(0)).sum())})
r=pd.DataFrame(rule);r.to_csv(D/'subgroup_direction_summary.csv',index=False)
lines=['兩起點零負載與非零負載消融解讀','','以下皆為既有開發結果的分層描述，不用來重新選權重、閾值或模型。','同時改善兩起點整體、零負載與非零負載的配方（方向篩選，不是顯著性判定）：']
for item in rule:
    if item['overall_better_both'] and item['zero_and_positive_better_both']:lines.append(f"{item['family']} / {item['arm']}")
lines+=['','PatchTST 與 NHITS 遮罩補值的兩起點分層改善百分比（正值表示改善）：',f[f.family.isin(['PatchTST','NHITS'])&f.arm.eq('mask_fill')][['origin','family','all_gain_pct','zero_gain_pct','positive_gain_pct']].to_string(index=False,float_format=lambda x:f'{x:.3f}'),'','這是歷史視窗缺值處理與目標尺度的數值調整；真實觀測零值與原可用遮罩保留。缺值不應任意當成停機，兩者須在方法段明確區分。','不能從分層方向一致直接推論統計顯著、因果机制或新架構貢獻。兩個起點評估窗重疊，且模型仍受單種子及有限訓練預算限制。','與LightGBM比較時也須交代未來天氣可用性差異；相同評分列不代表所有模型收到相同資訊。']
(D/'零負載分層解讀_20261010.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
qa={'status':'PASS36_PAIRED_ZERO_POSITIVE_SSE_DECOMPOSITIONS','source_summary_sha256':sha(D/'summary.json'),'new_fits':0,'new_target_reads':0,'script_sha256':sha(Path(__file__)),'artifact_pins':{p.name:sha(p) for p in D.iterdir() if p.is_file() and p.name!='final_qa.json'}}
(D/'final_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf8')
print(f[f.family.isin(['PatchTST','NHITS'])&f.arm.eq('mask_fill')].to_string(index=False));print(qa['status'])
