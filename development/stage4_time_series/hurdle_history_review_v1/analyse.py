"""Independent aggregate replay of all completed history-component results."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;TS=HERE.parent;R=TS.parent;SOURCE=TS/'hurdle_history_v1/scoring_v1'
pins={}
def pin(p):pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def read(p):return json.loads(pin(p).read_text(encoding='utf8'))
def csv(p):return pd.read_csv(pin(p))
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-9)
done=read(SOURCE/'completion.json');assert done['status']=='COMPLETE_SIX_ARM_TWO_DATASET_HURDLE_HISTORY_ABLATION'
main=csv(SOURCE/'main/per_origin_metrics.csv');strata=csv(SOURCE/'main/strata.csv');ms=read(SOURCE/'main/summary.json');es=read(SOURCE/'external/summary.json');ext=read(SOURCE/'external/per_origin_metrics.json')
assert len(main)==27 and sum(len(x) for x in ext.values())==40
for row in main.itertuples():
    g=csv(SOURCE/'main'/f'{row.origin}_{row.method}_groups.csv')
    assert g.n.sum()==row.rows;close(g.sse.sum(),row.sse);close(np.sqrt(g.sse.sum()/g.n.sum()),row.rmsle);close(np.sqrt(g.sse/g.n).mean(),row.macro_stream_rmsle)
    s=strata[(strata.origin==row.origin)&(strata.method==row.method)].set_index('stratum')
    for partition in [['zero','positive'],['history_eligible','fallback'],['meter0','meter1','meter2','meter3'],['horizon_days1_7','horizon_days8_28','horizon_days29_62']]:
        assert s.loc[partition,'rows'].sum()==row.rows;close(s.loc[partition,'sse'].sum(),row.sse)
for method,reports in ext.items():
    assert len(reports)==4
    for report in reports:
        for partition in ['per_stream','per_load_type','per_floor']:
            g=pd.DataFrame(report[partition].values());assert g.n.sum()==report['n'];close(np.sqrt((g.n*g.rmsle_kw**2).sum()/g.n.sum()),report['rmsle_kw']);close((g.n*g.mae_kw).sum()/g.n.sum(),report['mae_kw']);close(np.sqrt((g.n*g.rmse_kw**2).sum()/g.n.sum()),report['rmse_kw'])
        close(np.mean([v['rmsle_kw'] for v in report['per_stream'].values()]),report['macro_stream_rmsle_kw'])
    close(np.mean([v['rmsle_kw'] for v in reports]),es['equal_origin_metrics'][method]['rmsle_kw'])
mm=main.groupby('method')[['rmsle','macro_stream_rmsle']].mean()
for row in ms['equal_origin_metrics']:close(mm.loc[row['method'],'rmsle'],row['rmsle'])
methods=['global_hurdle','point_half','occurrence_half','positive_half','both_half','both_support','both_support_horizon'];rows=[]
for method in methods:
    rows.append({'method':method,'main_rmsle':mm.loc[method,'rmsle'],'main_macro':mm.loc[method,'macro_stream_rmsle'],'external_rmsle':es['equal_origin_metrics'][method]['rmsle_kw'],'external_macro':es['equal_origin_metrics'][method]['macro_stream_rmsle_kw']})
pd.DataFrame(rows).to_csv(HERE/'comparison.csv',index=False)
diagnostics=[]
for ds in ['main','external']:
    p=csv(SOURCE/ds/'occurrence_metrics.csv')
    for method,g in p.groupby('method'):
        diagnostics.append({'dataset':ds,'method':method,**g[['brier','logloss','observed_positive_fraction','mean_predicted_positive_probability']].mean().to_dict()})
pd.DataFrame(diagnostics).to_csv(HERE/'occurrence_comparison.csv',index=False)
contrasts=[]
for ds in ['main','external']:
    for method in methods[1:]:
        if method=='point_half':gain,lo,hi=0.,0.,0.
        elif ds=='main':
            c=ms['paired_cluster_intervals'][method]['point_half'];gain=c['pooled_gain_pct'];lo,hi=c['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95']
        else:
            c=es['paired_weekly_intervals'][method]['point_half'];gain=c['relative_improvement_percent'];lo,hi=c['relative_improvement_percent_ci95_percentile']
        contrasts.append({'dataset':ds,'method':method,'gain_vs_point_half_pct':gain,'low95':lo,'high95':hi})
pd.DataFrame(contrasts).to_csv(HERE/'paired_contrasts.csv',index=False)
labels=['Point averaging','Occurrence only','Positive magnitude only','Both components','Support shrinkage','Support + horizon decay']
fig,axes=plt.subplots(1,2,figsize=(11.2,4.5),sharey=True)
for ax,ds,title in zip(axes,['main','external'],['ASHRAE: 3 development origins','CU-BEMS: 4 development origins']):
    data=pd.DataFrame(contrasts);data=data[data.dataset.eq(ds)].set_index('method').loc[methods[1:]]
    for i,row in enumerate(data.itertuples()):
        ax.plot([row.low95,row.high95],[i,i],color='#627383',lw=1.5)
        ax.scatter(row.gain_vs_point_half_pct,i,color='#21618c' if row.gain_vs_point_half_pct>=0 else '#b14c24',s=38,zorder=3)
    ax.axvline(0,color='#555555',ls='--',lw=.8);ax.set_title(title,fontsize=11);ax.set_xlabel('RMSLE improvement over point averaging (%)',fontsize=9);ax.grid(axis='x',alpha=.18);ax.margins(x=.15)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(range(6),labels,fontsize=9);axes[0].invert_yaxis()
fig.suptitle('History-based hurdle components do not transfer uniformly',fontsize=13)
fig.text(.5,.035,'Exploratory 95% intervals: site clusters (ASHRAE), 7-day blocks (CU-BEMS). No search/multiplicity correction.',ha='center',fontsize=8)
fig.tight_layout(rect=[0,.08,1,.94]);fig.savefig(HERE/'history_component_comparison.png',dpi=180);fig.savefig(HERE/'history_component_comparison.svg');plt.close(fig)
mh=read(R/'stage3/hurdle_ensemble_v1/scoring/summary.json');eh=read(R/'external_candidates/cu_bems/hurdle_ensemble_v1/scoring/summary.json')
best={'main':mh['equal_origin_rmsle']['half_hurdle_equal4'],'external':eh['equal_origin_metrics']['equal3_chronos']['rmsle_kw']}
lines=['歷史負載狀態修正的完整消融結果','日期：2026-10-10','','六個新版本 × 七個開發起點的 42 組預測與評分已完成；連同對照，共重算核對主資料 27 組、外部 40 組聚合結果。本次不新增訓練或逐筆目標解碼。','','方法                       ASHRAE RMSLE    CU-BEMS RMSLE']
for x in rows:lines.append(f"{x['method']:25s}  {x['main_rmsle']:.6f}       {x['external_rmsle']:.6f}")
lines += ['',f"目前較強的其他候選：ASHRAE 各半 hurdle＋四專家 {best['main']:.6f}；CU-BEMS 三專家 {best['external']:.6f}。六種歷史修正都尚未超過各自這個對照。兩資料集的原始負載單位不同，絕對 RMSLE 不互相比大小。",'',
'設計與消融：point_half 直接平均整體與四週同時段歷史的 log 預測；occurrence_half 只平均出現機率；positive_half 只平均正負載幅度；both_half 同時平均兩者。both_support 以該週時段的觀測數 n 與正值數 k，分別使用 n/(n+4)、k/(k+4) 做歷史權重；both_support_horizon 再乘 2^(-h/672)，讓歷史影響隨預測距離下降。常數先固定，沒有外層搜尋；不稱為校準後的貝氏後驗。',
'找不到正值時保留整體正負載幅度；缺少足夠歷史的列，六版本都回退到整體 hurdle。神經與其他固定融合的回退模型是原 LightGBM，因此跨方法比較包含此既有差異。','',
'關鍵發現：加入距離衰減後，ASHRAE 的 RMSLE 從 0.983388 改善至 0.972025，但 CU-BEMS 從 0.347022 退步至 0.355668。這不支持把同一個歷史衰減規則當作普遍有效的機制。',
'出現機率的 Brier 與 log loss 也已保留：相對不衰減的 support 版本，距離衰減在主資料改善這兩項指標，在外部卻都退步。這是機率預測品質的診斷，並不等於已證明校準良好。',
'解讀限制：主資料起點區間互相重疊；CU-BEMS 是一棟實體建築。圖中使用既有 site／週區塊成對區間，沒有校正反覆搜尋、多重比較或種子差異，也不能用作最終測試證據。','',
'研究決策：保留 support 與 horizon 作為可被否定的建築負載假設，接續由起點之前的時間外資料學習權重，並與一般 gate 比較。不能僅因主資料的距離衰減較好就把它寫成已成立的跨資料集貢獻。','',
'執行修復：歷史 LightGBM 排程遇到 pandas 3 唯讀布林陣列，三個工作在擬合前停止；新 learned_hybrid_v3 改為非原地交集，列選取、特徵、模型重載及三種子平均已核對，並已恢復實際擬合。融合及 COFACTOR 權重移轉的等待程序也已改接新版；所有舊檔與失敗證據保留。這是相容性修復，不是方法或樣本變更。','',
'產物：comparison.csv、paired_contrasts.csv、occurrence_comparison.csv、history_component_comparison.png/.svg。圖為開發結果的科學圖稿，尚非完整論文的最終圖。']
with (HERE/'歷史狀態消融與研究決策_20261010.txt').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
with (HERE/'summary.json').open('x',encoding='utf8') as f:json.dump({'status':'PASS_67_AGGREGATE_SCORE_REPLAYS_AND_42_CANDIDATE_REVIEW','main_scores':27,'external_scores':40,'new_candidate_sets_in_parent':42,'new_fits':0,'new_target_decodes':0,'input_pins':pins,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'comparison':rows,'stronger_comparators':best,'source_files_changed':False,'primary_promoted':False},f,ensure_ascii=False,indent=2)
print('PASS_67_AGGREGATE_SCORE_REPLAYS')
