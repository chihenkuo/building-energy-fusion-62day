"""Independent replay and paired interpretation of completed sampled TabM hurdle screen."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;NF=HERE.parent;SOURCE=NF/'tabm_hurdle_v1'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):(HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
summary=read(SOURCE/'scoring/summary.json');assert summary['status']=='COMPLETE_NEURAL_HURDLE_SAMPLED_DEVELOPMENT_COMPARISON'
done=read(SOURCE/'prediction_completion.json');assert done['release_sha256']==summary['release_sha256']==sha(SOURCE/'release.json')
for name,digest in read(SOURCE/'release.json')['pins'].items():assert sha(Path(name))==digest
old=pd.read_csv(SOURCE/'scoring/per_meter_strata.csv');oldcomparison=pd.read_csv(SOURCE/'scoring/comparison.csv');arms=summary['arms'];rows=[];frames=[];cost=[];pins={};formula_checks=[]
for item in done['results']:
    meter=item['meter'];root=Path(item['path']);receipt=read(root/'result.json');assert sha(root/'result.json')==item['result_sha256'];assert sha(root/'predictions.parquet')==receipt['predictions_sha256'];assert receipt['new_fits']==4
    base=NF/'scaling_v1/prepared_v1'/f'meter{meter}';meta=pd.read_parquet(base/'eval_metadata.parquet');target=base/'eval_target.npy';access=next(x for x in summary['target_access'] if x['path']==str(target));assert sha(target)==access['sha256'];y=np.load(target).astype('float64');f=pd.read_parquet(root/'predictions.parquet');pd.testing.assert_frame_equal(f[meta.columns],meta)
    for arm,path in [('lgb_all',NF/'cpu_recovery_v2/scaling'/f'lightgbm_n65536_meter{meter}'),('tabm_gpu_control',NF/'scaling_v1/runs/run_v1'/f'tabm_n65536_meter{meter}')]:
        src=pd.read_parquet(path/'predictions.parquet');pd.testing.assert_frame_equal(src[meta.columns],meta);assert sha(path/'predictions.parquet')==read(path/'result.json')['predictions_sha256'];f[arm]=np.maximum(src.prediction_log.to_numpy(),0);pins[str(path/'predictions.parquet')]=sha(path/'predictions.parquet')
    for arm,expected in [('half_lgb_tabm',.5*(f.lgb_all+f.tabm_cpu)),('hurdle_tabm',f.probability_positive*f.tabm_positive_ungated),('hurdle_lgb',f.probability_positive*f.lgb_positive_ungated)]:np.testing.assert_allclose(f[arm],expected,rtol=0,atol=1e-12)
    f['y']=y;frames.append(f);formula_checks.append({'meter':meter,'formulas_verified':3})
    for arm in arms:
        se=(f[arm].to_numpy()-y)**2
        for stratum,mask in [('all',np.ones(len(y),bool)),('zero',y==0),('positive',y>0)]:
            v=old[(old.meter==meter)&(old.arm==arm)&(old.stratum==stratum)].iloc[0];values={'meter':meter,'arm':arm,'stratum':stratum,'n':int(mask.sum()),'sse':float(se[mask].sum()),'rmsle':float(np.sqrt(se[mask].mean()))};assert values['n']==v.n;np.testing.assert_allclose([values['sse'],values['rmsle']],[v.sse,v.rmsle],rtol=1e-12,atol=1e-12);rows.append(values)
    for model in ['tabm_all','tabm_positive']:
        detail=receipt['details'][model];assert detail['checkpoint_roundtrip_exact'];cost.append({'meter':meter,'model':model,**detail})
    for p in [root/'result.json',root/'predictions.parquet',target]:pins[str(p)]=sha(p)
df=pd.concat(frames,ignore_index=True);replay=pd.DataFrame(rows);comparison=replay.groupby(['arm','stratum'])[['n','sse']].sum().reset_index();comparison['rmsle']=np.sqrt(comparison.sse/comparison.n)
merged=comparison.merge(oldcomparison,on=['arm','stratum'],suffixes=('_new','_old'),validate='one_to_one');assert len(merged)==24
for k in ['n','sse','rmsle']:np.testing.assert_allclose(merged[k+'_new'],merged[k+'_old'],rtol=1e-12,atol=1e-12)
comparison.to_csv(HERE/'comparison.csv',index=False);replay.to_csv(HERE/'per_meter_strata.csv',index=False);pd.DataFrame(cost).to_csv(HERE/'training_cost.csv',index=False)
site_ids=sorted(df.site_id.unique());rng=np.random.default_rng(20261009);weight=rng.multinomial(len(site_ids),np.ones(len(site_ids))/len(site_ids),size=2000);boot={}
for arm in arms:
    t=pd.DataFrame({'site':df.site_id,'se':(df[arm]-df.y)**2});g=t.groupby('site').se.agg(['count','sum']).reindex(site_ids,fill_value=0);boot[arm]=np.sqrt((weight@g['sum'].to_numpy())/(weight@g['count'].to_numpy()))
all_scores=comparison[comparison.stratum=='all'].set_index('arm').rmsle.to_dict();contrasts=[]
for candidate,ref in [('half_lgb_tabm','lgb_all'),('half_lgb_tabm','tabm_cpu'),('hurdle_tabm','tabm_cpu'),('hurdle_tabm','lgb_all'),('hurdle_tabm','hurdle_lgb')]:
    ci=np.quantile(100*(1-boot[candidate]/boot[ref]),[.025,.975]);contrasts.append({'candidate':candidate,'reference':ref,'gain_pct':100*(1-all_scores[candidate]/all_scores[ref]),'low95':float(ci[0]),'high95':float(ci[1])})
for prior in summary['paired_site_intervals']:
    row=next(x for x in contrasts if (x['candidate'],x['reference'])==(prior['candidate'],prior['reference']));np.testing.assert_allclose([row['low95'],row['high95']],prior['gain_pct_CI95'],rtol=1e-11,atol=1e-11)
pd.DataFrame(contrasts).to_csv(HERE/'paired_site_intervals.csv',index=False)
decomp=[]
for group,take in [('all',np.ones(len(df),bool)),('zero',df.y.eq(0).to_numpy()),('positive',df.y.gt(0).to_numpy())]+[(f'meter{m}',df.meter.eq(m).to_numpy()) for m in range(4)]:
    a=(df.lgb_all-df.y).to_numpy()[take];b=(df.tabm_cpu-df.y).to_numpy()[take];mix=((a+b)/2)**2;disagreement=(a-b)**2;identity=.5*(a*a+b*b)-.25*disagreement;np.testing.assert_allclose(mix,identity,rtol=1e-10,atol=1e-12)
    decomp.append({'group':group,'n':len(a),'lgb_mse':float(np.mean(a*a)),'tabm_mse':float(np.mean(b*b)),'half_mse':float(np.mean(mix)),'disagreement_credit_mse':float(np.mean(disagreement)/4),'residual_correlation':float(np.corrcoef(a,b)[0,1]),'half_minus_lgb_sse':float(np.sum(mix-a*a))})
pd.DataFrame(decomp).to_csv(HERE/'complementarity.csv',index=False)
# Descriptive probability reliability; never used to refit or select calibration.
reliability=[]
for meter,group in df.groupby('meter'):
    probability=group.probability_positive.to_numpy();truth=group.y.gt(0).to_numpy();bins=np.minimum((probability*10).astype(int),9)
    for index in range(10):
        take=bins==index
        if take.any():reliability.append({'meter':int(meter),'bin':index,'n':int(take.sum()),'mean_probability':float(probability[take].mean()),'observed_positive_fraction':float(truth[take].mean())})
pd.DataFrame(reliability).to_csv(HERE/'descriptive_reliability.csv',index=False)
for p in [SOURCE/'scoring/summary.json',SOURCE/'scoring/comparison.csv',SOURCE/'scoring/per_meter_strata.csv',SOURCE/'prediction_completion.json',Path(__file__)]:pins[str(p)]=sha(p)
report={'status':'PASS96_STRATUM_REPLAYS_24_POOLED_REPLAYS_12_FORMULAS_AND3_PRIOR_INTERVALS','new_fits':0,'completed_source_fits':16,'evaluation_rows':8192,'source_seeds':1,'development_only':True,'all_rmsle':all_scores,'contrasts':contrasts,'complementarity':decomp,'tabm_cap_binding_count':sum(bool(x['cap_binding']) for x in cost),'pins':pins,'limits':summary['limitations']+['Scattered sampled rows cannot support complete-day energy or peak analysis.','This sampled cohort is not comparable numerically to the full three-origin ASHRAE screen.','New half-mixture intervals are descriptive follow-up analysis; no multiplicity correction.']}
write('summary.json',report)
lines=['TabM 與 LightGBM 組合的完整開發結果','查核日期 2026-10-10','','一、結論','16 次新增擬合及四類電表均完成。固定各半組合優於本輪兩個單模型；零負載分離加上正值 TabM 沒有改善整體 RMSLE。這支持進一步檢驗互補性，但不支持把普通雙階段神經模型直接當成成功的新方法。','','二、相同 8192 筆開發樣本的結果']
for a in sorted(all_scores,key=all_scores.get):lines.append(f'{a}: RMSLE={all_scores[a]:.6f}')
lines+=['','三、成對站點重抽樣','以下為 16 站點、2000 次重抽樣；正值表示誤差降低。区間條件於已擬合模型與既定抽樣，沒有校正重複搜尋。']
for x in contrasts:lines.append(f"{x['candidate']} 相對 {x['reference']}: {x['gain_pct']:.3f}%，95% CI [{x['low95']:.3f}, {x['high95']:.3f}]。")
lines+=['','四、收益來源與代價']
for x in decomp:lines.append(f"{x['group']}: n={x['n']}，各半組合相對 LightGBM 的 SSE 變化 {x['half_minus_lgb_sse']:.3f}；殘差相關 {x['residual_correlation']:.4f}。SSE 增加表示變差。")
lines+=['組合誤差已逐筆驗證恆等式：MSE(各半) = 兩模型 MSE 平均 − 四分之一預測差異平方平均。這是誤差互補性的描述，不是新演算法或因果機制證明。','零負載與正值負載的收益需一併報告，不能只報整體下降。機率分箱僅用於事後診斷，沒有使用這批評估標籤重新校準或調權重。','','五、後續決策','保留 LightGBM–TabM 固定各半作為候選與強對照；若擴大至全資料及多個起點，須沿用預先固定的配方並補多種子。此處只是一個等量抽樣開發篩選，尚不能直接移植到完整 62 天結果表。','零負載正值 TabM 本輪不晉升為主要方法。其正值子集能力不足以證明完整 gate 有效；機率誤差、條件目標與電表型態仍需拆解。','既有完整樣本樹模型 hurdle 與本輪抽樣 TabM hurdle 的結果不可互相覆蓋：兩者訓練規模與資料分布不同。','歷史 hurdle 校準訓練已接續執行，尚待完成後才能把它加入可學習專家池。','','六、驗證範圍','96 個電表分層指標、24 個合併指標、12 個組合公式與3個既有配對區間重算通過。沒有新增擬合，沒有讀取保留測試標籤。','評估樣本為2016年6月已重複使用的開發資料，每類2048筆，共8192筆；不是獨立最終測試，也不能用零散時點計算完整日能耗。','TabM CPU 與既有 GPU 對照不完全相同的分數，不足以得出硬體優劣結論。']
(HERE/'TabM組合與零負載消融結果_20261010.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('PASS_TABM_HURDLE_REVIEW');print(pd.DataFrame(contrasts).to_string(index=False));print(pd.DataFrame(decomp).to_string(index=False))
