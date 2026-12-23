"""Post-hoc decomposition of completed scores; no target decoding or refits."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
TS=Path(__file__).resolve().parent
SRC=TS/'timexl_native_review_v2/results';OUT=TS/'timexl_native_error_analysis_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
v=read(SRC/'validation.json')
assert v['status']=='PASS21_SCORE_CELLS_6_PAIRED_CONTRASTS_48_JOB_COSTS'
for field in ['source_pins','output_pins']:
    for p,h in v[field].items():assert sha(Path(p))==h,p
OUT.mkdir(exist_ok=False);pins={str(SRC/'validation.json'):sha(SRC/'validation.json')}
frames=[]
for origin in ['2016-06-01','2016-07-01','2016-08-01']:
    previous=None
    for family in ['TimeXLNumAdapt','MatchedConvReg']:
        p=TS/'timexl_numeric_v1/main_scoring_v1'/f'{origin}_{family}'/'strata.csv';pins[str(p)]=sha(p)
        f=pd.read_csv(p)
        base=f[f.system=='fixed_LGB127'].drop(columns='system').reset_index(drop=True)
        if previous is None:
            previous=base.copy();base['arm']='reference';base['origin']=origin;frames.append(base)
        else:pd.testing.assert_frame_equal(base,previous,check_exact=True)
        q=f[f.system=='sequence_plus_fixed_fallback'].drop(columns='system').copy()
        q['arm']=family+'_native';q['origin']=origin;frames.append(q)
f=pd.concat(frames,ignore_index=True)
assert len(f)==108 and not f.duplicated(['arm','origin','stratum']).any()
partitions={'demand':['zero','positive'],'eligibility':['sequence_eligible','fallback'],
    'meter':[f'meter{x}' for x in range(4)],'horizon':['horizon_days1_7','horizon_days8_28','horizon_days29_62']}
for (arm,origin),g in f.groupby(['arm','origin']):
    g=g.set_index('stratum');whole=g.loc['all']
    for names in partitions.values():
        assert g.loc[names,'rows'].sum()==whole.rows
        np.testing.assert_allclose(g.loc[names,'sse'].sum(),whole.sse,rtol=1e-12,atol=1e-9)
    np.testing.assert_allclose(g.rmsle,np.sqrt(g.sse/g.rows),rtol=1e-12,atol=1e-12)
pairs=[('TimeXLNumAdapt_native','MatchedConvReg_native'),('TimeXLNumAdapt_native','reference'),('MatchedConvReg_native','reference')]
components=[];checks=0
for cand,ref in pairs:
    for origin in f.origin.unique():
        a=f[(f.arm==cand)&(f.origin==origin)].set_index('stratum')
        b=f[(f.arm==ref)&(f.origin==origin)].set_index('stratum')
        pd.testing.assert_series_equal(a.rows,b.rows)
        total=a.loc['all','rows'];net=(a.loc['all','sse']-b.loc['all','sse'])/total
        for partition,names in partitions.items():
            values=[]
            for name in names:
                delta=(a.loc[name,'sse']-b.loc[name,'sse'])/total;values.append(delta)
                components.append(dict(candidate=cand,reference=ref,origin=origin,partition=partition,stratum=name,
                    rows=int(a.loc[name,'rows']),delta_sse=a.loc[name,'sse']-b.loc[name,'sse'],contribution_to_allrow_mse=delta,
                    candidate_rmsle=a.loc[name,'rmsle'],reference_rmsle=b.loc[name,'rmsle']))
            np.testing.assert_allclose(sum(values),net,rtol=1e-10,atol=1e-12);checks+=1
c=pd.DataFrame(components);assert len(c)==99 and checks==36
daily_path=SRC/'external_daily_metrics.csv';pins[str(daily_path)]=sha(daily_path);daily=pd.read_csv(daily_path)
for _,q in daily.groupby('origin'):
    assert len(q)==3
    for col in ['complete_stream_days','observed_stream_days','incomplete_observed_stream_days']:assert q[col].nunique()==1
    assert (q.complete_stream_days+q.incomplete_observed_stream_days==q.observed_stream_days).all()
means=daily.groupby('arm')[['daily_energy_mae_kwh','daily_peak_mae_kw','daily_energy_bias_pct','daily_peak_bias_pct']].mean()
parts=c.groupby(['candidate','reference','partition','stratum']).contribution_to_allrow_mse.mean()
f.to_csv(OUT/'main108_stratum_cells.csv',index=False);c.to_csv(OUT/'main99_mse_components.csv',index=False)
parts.to_csv(OUT/'equal_origin_mse_contributions.csv');means.to_csv(OUT/'external_equal_origin_daily_diagnostics.csv')
lines=['TimeXL 數值改編版：已完成結果的誤差診斷','',
    '範圍：原生標準化、200步上限、兩架構與固定LGB基線。只讀已完成評分表，不讀取目標陣列、不重訓。',
    '所有分析均為開發資料上的事後描述，不能用來宣稱因果、獨立驗證或新方法貢獻。','',
    '主資料：MSE差異按零／正需求、資格、電表及預測期分解。每一分組貢獻除以該起點全部資料列數，再對三起點等權平均。',
    '負貢獻代表候選誤差較低；這不是RMSLE改善百分比，不能把分組RMSLE直接相加。','']
for (cand,ref),q in c[c.partition=='demand'].groupby(['candidate','reference']):
    s=q.groupby('stratum').contribution_to_allrow_mse.mean()
    lines.append(f'{cand} vs {ref}：zero {s["zero"]:+.8f}；positive {s["positive"]:+.8f}；合計 {s.sum():+.8f}。')
lines+=['','CU-BEMS：完整24小時分電表日的指標，以下為四起點等權平均。偏差百分比先在各起點計算，再平均；不是全部樣本池化後的百分比。']
for arm,r in means.iterrows():
    lines.append(f'{arm}：每日能耗MAE {r.daily_energy_mae_kwh:.4f} kWh；每日尖峰MAE {r.daily_peak_mae_kw:.4f} kW；每日能耗偏差 {r.daily_energy_bias_pct:+.3f}%；尖峰偏差 {r.daily_peak_bias_pct:+.3f}%。')
lines+=['','判讀：這個數值改編版在外部建築的能耗與分電表尖峰均有明顯低估；不是只有RMSLE排序不佳。',
    '模型使用log1p尺度損失；反轉換、較弱的歷史訊號輸出、訓練步數與資訊條件差異都可能相關，但這些描述性結果不能分辨原因。',
    '不在外部評分標籤上擬合事後校正係數。先完成已排定的尺度下限及800步配對消融，再決定是否改輸出層。',
    '原型與CNN的比較具有相同資訊條件；LGB使用實際未來气象，數值模型只用歷史氣象。'.replace('气','氣'),
    'CU-BEMS是單一實體建築，尖峰是分電表每日尖峰，不是全建築同時尖峰；不能據此聲稱控制節能。',
    '不因主資料部分分組較好而更換既定主要指標或忽略外部失敗。完整TimeXL文字與LLM流程尚未重現。']
(OUT/'誤差來源與後續改進依據.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
report=dict(status='PASS108_STRATUM_CELLS_99_COMPONENTS_36_ADDITIVE_IDENTITIES_AND12_DAILY_COHORTS',source_pins=pins,
    script_sha256=sha(Path(__file__)),output_pins={str(p):sha(p) for p in OUT.iterdir() if p.is_file()},
    project_targets_read=False,new_fits=0,posthoc_descriptive=True,causal_attribution=False,primary_promoted=False,final_test_read=False)
(OUT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n'.join(lines))
