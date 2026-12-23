"""Combine completed evaluations only; no target decoding or model fitting."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,hashlib,datetime
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
families=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT','Chronos2','TimesFM3']
mainpath=ROOT/'three_origin_comparisons_v1/20261009_222634/summary.json'
extpath=ROOT/'external_v1/scoring_v1/summary.json'
blendpath=ROOT/'fixed_history_blends_v1/external_scoring_v1/summary.json'
completion=ROOT/'external_v1/summary_v1.json'
assert extpath.exists(),'External scoring not finished; do not infer terminal state from this guard.'
main,ext,blend,complete=map(read,[mainpath,extpath,blendpath,completion])
assert complete['completed_jobs']==complete['planned_jobs']==96
assert ext['status']=='COMPLETE_EXTERNAL_SEQUENCE_DEVELOPMENT_REPLICATION'
assert main['complete_neural_families']==families
assert ext['all96prediction_jobs_preceded_target_scoring'] and ext['existing_reference_scores_replayed']
assert not ext['final_test_read'] and not main['final_test_read']
for p,h in main['source_pins'].items():assert sha(Path(p))==h,p
for k1,k2 in [('equal_origin_rmsle_kw','rmsle_kw'),('equal_origin_macro_stream_rmsle_kw','macro_stream_rmsle_kw'),('equal_origin_mae_kw','mae_kw'),('equal_origin_rmse_kw','rmse_kw')]:
    np.testing.assert_allclose(ext['equal_origin_metrics']['reference'][k1],blend['equal_origin_metrics']['reference'][k2],rtol=1e-12,atol=1e-12)
mainrows={r['method']:r for r in main['equal_origin_metrics']}
extrows={}
for family in families:
    r=ext['equal_origin_metrics'][family]
    extrows[family]={'rmsle':r['equal_origin_rmsle_kw'],'macro_stream_rmsle':r['equal_origin_macro_stream_rmsle_kw'],
       'mae_kw':r['equal_origin_mae_kw'],'rmse_kw':r['equal_origin_rmse_kw']}
for method,arm in [('LGB127','reference'),('LGB127_weekly_half','half_weekly_mean28d'),('weekly_mean28d','weekly_mean28d')]:
    r=blend['equal_origin_metrics'][arm]
    extrows[method]={'rmsle':r['rmsle_kw'],'macro_stream_rmsle':r['macro_stream_rmsle_kw'],'mae_kw':r['mae_kw'],'rmse_kw':r['rmse_kw']}
assert set(mainrows)==set(extrows)
rows=[]
for method in mainrows:
    row={'method':method}
    for name,data in [('main',mainrows),('external',extrows)]:
        row[name+'_rmsle']=data[method]['rmsle'];row[name+'_macro_stream_rmsle']=data[method]['macro_stream_rmsle']
        row[name+'_gain_pct_vs_LGB127']=100*(1-data[method]['rmsle']/data['LGB127']['rmsle'])
        row[name+'_gain_pct_vs_fixed_blend']=100*(1-data[method]['rmsle']/data['LGB127_weekly_half']['rmsle'])
    row.update(external_mae_kw=extrows[method]['mae_kw'],external_rmse_kw=extrows[method]['rmse_kw'])
    if method in families:
        for name,ci in [('main',main['comparisons'][method]['LGB127']['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95']),
                        ('external',ext['comparisons'][method]['reference']['relative_improvement_percent_ci95_percentile'])]:
            row[name+'_gain_vs_LGB127_CI95_low'],row[name+'_gain_vs_LGB127_CI95_high']=ci
    rows.append(row)
df=pd.DataFrame(rows)
for name in ['main','external']:
    df[name+'_pooled_rank']=df[name+'_rmsle'].rank(method='min').astype(int)
    df[name+'_macro_rank']=df[name+'_macro_stream_rmsle'].rank(method='min').astype(int)
df['point_improves_vs_fixed_blend_both']=(df.main_gain_pct_vs_fixed_blend>0)&(df.external_gain_pct_vs_fixed_blend>0)
df=df.sort_values('main_rmsle').reset_index(drop=True)
paths=[mainpath,extpath,blendpath,completion,Path(__file__)]
pins={str(p.resolve()):sha(p) for p in paths}
compute=[]
for r in complete['results']:
    receipt=Path(r['path'])/'result.json';assert sha(receipt)==r['result_sha256']
    v=read(receipt);d=v['details'];pins[str(receipt.resolve())]=sha(receipt)
    compute.append({'origin':v['origin'],'family':v['family'],'meter':v['meter'],'job_seconds':v['wall_seconds'],
      'selected_steps':d.get('selected_steps'),'selector_seconds':d.get('selection_seconds'),
      'refit_seconds':d.get('refit_seconds'),'prediction_seconds':d.get('prediction_seconds'),
      'parameters':d.get('parameter_count'),'checkpoint_reload_verified':d.get('checkpoint_reload_prediction_verified',False)})
stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
dest=ROOT/'two_dataset_comparisons_v1'/stamp;dest.mkdir(parents=True,exist_ok=False)
df.to_csv(dest/'comparison.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(compute).to_csv(dest/'external_compute.csv',index=False)
decision={'status':'COMPLETE_TWO_DATASET_EIGHT_FAMILY_DEVELOPMENT_COMPARISON','created_at':datetime.datetime.now().astimezone().isoformat(),
 'families':families,'methods':df.method.tolist(),'main_origins':3,'external_origins':4,'external_physical_buildings':1,
 'pooled_best_main':df.loc[df.main_pooled_rank==1,'method'].tolist(),'pooled_best_external':df.loc[df.external_pooled_rank==1,'method'].tolist(),
 'macro_best_main':df.loc[df.main_macro_rank==1,'method'].tolist(),'macro_best_external':df.loc[df.external_macro_rank==1,'method'].tolist(),
 'point_improves_vs_fixed_blend_both':df.loc[df.point_improves_vs_fixed_blend_both,'method'].tolist(),
 'source_pins':pins,'no_new_target_reads':True,'no_new_model_fits':True,'final_test_read':False,'primary_promoted':False,'SOTA_proven':False,
 'limitations':['Development comparisons previously explored; no adaptive-search correction or final-test claim.',
 'Same-method external refit is distinct from unchanged-weight transfer; one external building limits generalization.',
 'RMSLE values use different underlying target units across datasets; compare gains within each dataset, never pool the absolute values.',
 'Reported CIs are existing paired site-cluster/main and weekly temporal/external intervals versus LGB127; no paired CI against the fixed blend is created here.',
 'Compact neural models use one configuration/seed and at most200selector updates; convergence extensions are queued.',
 'Some models condition on future observed weather. Conditioning controls are queued; accuracy rankings are not matched information-budget comparisons.',
 'Foundation pretraining-data independence is not guaranteed. No zero-shot-unseen-data claim.',
 'Checkpoint reload columns reflect project receipts, not synthetic backend checks; false means not verified at that scope.']}
(dest/'summary.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['跨資料集開發實驗比較（8模型家族＋3既有基線）',
 '主資料3起點、外部4起點；完整預測後評分。以下是各資料集等權起點平均RMSLE，數值不可跨資料集混合。','',
 '方法 | ASHRAE RMSLE | CU-BEMS RMSLE(kW) | 外部MAE(kW)']
for r in df.to_dict('records'):lines.append(f"{r['method']} | {r['main_rmsle']:.6f} | {r['external_rmsle']:.6f} | {r['external_mae_kw']:.6f}")
lines+=['',f"兩個資料集都優於固定週期混合的點估計方法：{decision['point_improves_vs_fixed_blend_both']}",
 '上述名次只涵蓋本表已完成的固定設定，不能推論任何模型家族普遍優劣。',
 '外部資料為单一建築重新訓練的開發驗證；未證明未見建築零樣本遷移。',
 '最終封存測試尚未使用，尚未證明優於所有文獻。']
(dest/'跨資料集比較.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
print(str(dest));print(df[['method','main_rmsle','external_rmsle','external_mae_kw']].to_string(index=False))
