"""Combine authenticated June/July aggregate reviews without target access."""
from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
H=Path(__file__).resolve().parent;TS=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
pins={};frames=[];strata=[];contrasts=[]
for origin,folder,status in [('2016-06-01',H/'results','COMPLETE_JUNE_SIX_FAMILY_AGGREGATE_REPLAY'),('2016-07-01',TS/'conditioning_snapshot_v2/results','COMPLETE_JULY_SIX_FAMILY_AGGREGATE_REPLAY')]:
    p=folder/'summary.json';s=read(p);assert s['status']==status
    for name,digest in s['input_pins'].items():assert sha(Path(name))==digest,name
    pins[str(p)]=sha(p)
    for name,dest in [('overall',frames),('strata',strata),('paired_contrasts',contrasts)]:
        p=folder/f'{name}.csv';f=pd.read_csv(p);f['origin']=origin;dest.append(f);pins[str(p)]=sha(p)
df=pd.concat(frames,ignore_index=True);st=pd.concat(strata,ignore_index=True);ci=pd.concat(contrasts,ignore_index=True)
assert len(df)==48 and not df.duplicated(['origin','family','arm']).any()
matrix=df.pivot(index=['origin','family'],columns='arm',values='rmsle')
rows=[]
for family in sorted(df.family.unique()):
    for arm in ['mask_fill','target_floor','mask_fill_target_floor']:
        pairs=[]
        for origin in ['2016-06-01','2016-07-01']:
            d=matrix.loc[(origin,family)];pairs.append(100*(1-d[arm]/d['native']))
        rows.append({'family':family,'arm':arm,'june_gain_vs_native_pct':pairs[0],'july_gain_vs_native_pct':pairs[1],'improved_both_origins':bool(min(pairs)>0),'worse_both_origins':bool(max(pairs)<0),'opposite_directions':bool(pairs[0]*pairs[1]<0)})
consistency=pd.DataFrame(rows)
out=H/'two_origin_results';out.mkdir(exist_ok=False)
for name,f in [('overall',df),('strata',st),('paired_contrasts',ci),('direction_consistency',consistency)]:f.to_csv(out/f'{name}.csv',index=False)
matrix.to_csv(out/'rmsle_matrix.csv')
result={'status':'COMPLETE48_JUNE_JULY_CONDITIONING_SCORE_REVIEW','new_fits':0,'new_target_reads':0,'source_pins':pins,'script_sha256':sha(Path(__file__)),'conditioning_training_jobs_complete_for_two_origins':144,'arms_per_family_origin':4,'families':6,'origins':2,'against_LGB':{'better_cells':int(df.gain_vs_LGB_percent.gt(0).sum()),'total_cells':48},'consistency':consistency.to_dict('records'),'limitations':['Adaptive development, single seed and compact optimization budget.','June and July forecast windows overlap; directions are not independent replications.','Per-origin site bootstrap intervals are not multiplicity adjusted; no cross-origin CI is inferred.','All-row metrics include the same fixed LGB fallback within each origin.','August is not part of this snapshot; new learned gates remain pending.','Aggregate count/SSE replay is not an independent raw-prediction-to-target replay.']}
(out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
lines=['六月與七月：六類時序模型前處理消融','日期：2026-10-10','','已核對48組結果：6模型 × 4配方 × 2預測起點。前處理配方為原始、遮罩補值、目標尺度下限、兩者合併。','','各起點 RMSLE（越低越好）',matrix.to_string(float_format=lambda x:f'{x:.6f}'),'','相對原始配方改善百分比；正值表示改善',consistency.to_string(index=False,float_format=lambda x:f'{x:.3f}'),'']
lines += [f"相同起點與評分列的LightGBM對照：48格中{result['against_LGB']['better_cells']}格優於LightGBM。",'零負載、非零負載、各電表與預測距離的完整分層，以及逐起點探索性區間，保留於CSV；不得以整體平均掩蓋局部退步。','','解讀限制','兩個起點的預測區間有重疊，不能視為兩次獨立重現。這是單種子、有限訓練預算且已重複查看的開發實驗；不能得出模型架構普遍較差、最終測試勝出或前處理具演算法創新的結論。','本次從已完成評分的群組計數與SSE重算，沒有重讀原始標籤。八月尚未包含於本報告，條件融合亦未包含。']
(out/'六類模型兩起點消融結果_20261010.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(matrix.to_string());print(consistency.to_string(index=False));print(result['against_LGB'])
