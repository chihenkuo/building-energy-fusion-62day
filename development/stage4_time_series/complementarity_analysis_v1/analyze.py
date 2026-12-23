"""Exact squared-error decomposition from saved scores and predictions only.

No target arrays are decoded; no new models, weights or forecasts are selected.
"""
import os,sys
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;sys.path.insert(0,str(TS))
from panel import *
L=TS/'lstm_fusion_v1';H=TS/'hurdle_three_expert_v1'
CONFIGS=[('hurdle_half','hurdle','half_hurdle_equal4',.5),('lstm_fifth','lstm_native','equal5_lstm',.2),('lstm_half','lstm_native','half_lstm_equal4',.5)]
pins={};frames={};strata={};manifests={}
for tag,path in [('L',L),('H',H)]:
    for p in [path/'prediction_completion.json',path/'release.json',path/'gate_scoring_v1/summary.json',path/'gate_scoring_v1/per_origin.csv',path/'gate_scoring_v1/strata.csv']:
        pins[str(p)]=sha(p)
    manifest=read(path/'prediction_completion.json');summary=read(path/'gate_scoring_v1/summary.json')
    need(manifest['release_sha256']==summary['release_sha256']==sha(path/'release.json'),'Mismatched release lineage')
    need(manifest['outer_targets_read'] is False and summary['final_test_read'] is False,'Wrong target scope')
    manifests[tag]=manifest;frames[tag]=pd.read_csv(path/'gate_scoring_v1/per_origin.csv');strata[tag]=pd.read_csv(path/'gate_scoring_v1/strata.csv')

def select(tables,ds,origin,arm,stratum=None):
    source='H' if arm=='hurdle' else 'L';f=tables[source]
    take=(f.dataset==ds)&(f.origin==origin)&(f.arm==arm)
    if stratum is not None:take&=f.stratum.eq(stratum)
    row=f.loc[take];need(len(row)==1,'Nonunique source score');return row.iloc[0]

def prediction(ds,origin,arm):
    source='H' if arm=='hurdle' else 'L';m=manifests[source]
    item=next(x for x in m['predictions'] if (x['dataset'],x['origin'],x['arm'])==(ds,origin,arm))
    path=item['path'];need(sha(path)==m['pins'][path],'Changed forecast');pins[path]=m['pins'][path]
    return pd.read_parquet(path)

def decompose(a,b,m,w):
    need(a['rows']==b['rows']==m['rows'],'Different populations')
    A=float(a.rmsle**2);B=float(b.rmsle**2);M=float(m.rmsle**2)
    D=((1-w)*A+w*B-M)/(w*(1-w))
    need(D>=-1e-12,'Negative prediction disagreement')
    cross=(A+B-D)/2;cosine=cross/np.sqrt(A*B)
    need(-1-1e-10<=cosine<=1+1e-10,'Invalid error cosine')
    cost=w*(B-A);credit=w*(1-w)*D;net=M-A
    np.testing.assert_allclose(cost-credit,net,rtol=1e-10,atol=1e-12)
    return dict(rows=int(a['rows']),base_mse=A,expert_mse=B,mixture_mse=M,disagreement_mse=D,
        error_cross_moment=cross,uncentered_error_cosine=cosine,expert_error_change=cost,
        disagreement_reduction=credit,net_mse_change=net,base_rmsle=float(a.rmsle),
        expert_rmsle=float(b.rmsle),mixture_rmsle=float(m.rmsle))

records=[];stratified=[];direct_checks=[]
for (ds,origin),_ in frames['L'].groupby(['dataset','origin']):
    if ds=='main':
        p={arm:prediction(ds,origin,arm) for arm in ['equal4','hurdle','half_hurdle_equal4','lstm_native','equal5_lstm','half_lstm_equal4']}
        for f in p.values():np.testing.assert_array_equal(f.original_row_id,p['equal4'].original_row_id)
    for name,expert,mix,w in CONFIGS:
        v=decompose(*(select(frames,ds,origin,arm) for arm in ['equal4',expert,mix]),w)
        records.append(dict(dataset=ds,origin=origin,comparison=name,expert=expert,mixture=mix,weight=w,**v))
        if ds=='main':
            a=p['equal4'].prediction_log.to_numpy();b=p[expert].prediction_log.to_numpy();m=p[mix].prediction_log.to_numpy()
            np.testing.assert_allclose((1-w)*a+w*b,m,rtol=1e-12,atol=1e-12)
            D=float(np.mean((a-b)**2));np.testing.assert_allclose(D,v['disagreement_mse'],rtol=1e-10,atol=1e-12)
            direct_checks.append(dict(origin=origin,comparison=name,rows=len(a),direct_disagreement=D,derived_disagreement=v['disagreement_mse']))
            for s in strata['L'].stratum.unique():
                z=decompose(*(select(strata,ds,origin,arm,s) for arm in ['equal4',expert,mix]),w)
                stratified.append(dict(dataset=ds,origin=origin,stratum=s,comparison=name,weight=w,**z))
f=pd.DataFrame(records);s=pd.DataFrame(stratified)
need(len(f)==21 and len(s)==81 and len(direct_checks)==9,'Incomplete comparison set')
f.to_csv(ROOT/'per_origin_decomposition.csv',index=False);s.to_csv(ROOT/'main_stratum_decomposition.csv',index=False)
pd.DataFrame(direct_checks).to_csv(ROOT/'prediction_identity_checks.csv',index=False)

cols=['base_mse','expert_mse','mixture_mse','expert_error_change','disagreement_reduction','net_mse_change','uncentered_error_cosine','base_rmsle','expert_rmsle','mixture_rmsle']
means=f.groupby(['dataset','comparison'])[cols].mean().reset_index()
for k in ['expert_error_change','disagreement_reduction','net_mse_change']:means[k+'_pct_base_mse']=100*means[k]/means.base_mse
means['rmsle_gain_pct']=100*(1-means.mixture_rmsle/means.base_rmsle)
means.to_csv(ROOT/'equal_origin_summary.csv',index=False)
sm=s.groupby(['stratum','comparison'])[cols].mean().reset_index()
sm['net_mse_change_pct_base_mse']=100*sm.net_mse_change/sm.base_mse
sm.to_csv(ROOT/'main_stratum_summary.csv',index=False)
np.testing.assert_allclose(means.expert_error_change_pct_base_mse-means.disagreement_reduction_pct_base_mse,means.net_mse_change_pct_base_mse,atol=1e-10)
lines=['融合互補性：平方誤差的精確分解','',
 '本分析只讀既有評分及預測檔，沒有重新讀取真實耗能目標，也沒有搜尋融合權重。',
 'A = 四模型平均；B = hurdle 或原生 LSTM；融合 M = (1-w)A + wB。所有值均在 log1p 耗能空間。',
 'MSE(M)-MSE(A) = w[MSE(B)-MSE(A)] - w(1-w)E[(A-B)^2]。',
 '第一項是加入另一專家帶來的加權誤差變化，第二項是預測分歧的扣減項。這是精確代數恆等式，不是因果分解。',
 '誤差 cosine = E[e_A e_B]/sqrt(E[e_A^2]E[e_B^2])；未扣除平均誤差，不能稱為 Pearson 相關係數。','',
 '各起點等權平均 MSE 的分解，以四模型基準平均 MSE 為百分比單位；淨變化負值較好：']
for r in means.to_dict('records'):
    lines.append(f'{r["dataset"]} {r["comparison"]}: 單專家項 {r["expert_error_change_pct_base_mse"]:+.3f}% − 分歧扣減項 {r["disagreement_reduction_pct_base_mse"]:.3f}% = 淨變化 {r["net_mse_change_pct_base_mse"]:+.3f}%；各起點誤差 cosine 平均 {r["uncentered_error_cosine"]:.4f}；RMSLE 等權平均改善 {r["rmsle_gain_pct"]:+.3f}%。')
lines+=['',
 '統計口徑：圖中 MSE 分解先在每個起點計算，再等權平均；RMSLE 比較另以每個起點 RMSLE 等權平均。平均 MSE 的平方根不等於平均 RMSLE，兩者沒有混用。',
 '驗證：21 個起點／組合的分解均吻合，主資料9組另直接用逐列預測確認混合公式與分歧平方差；81個主資料分層分解也吻合。',
 'CU-BEMS 使用既有評分所涵蓋的觀測列；分歧項由三組已評分 MSE 推導，沒有直接使用完整預測格子的平均分歧，避免把缺少目標的時點算入。',
 '限制：這些是開發資料上的描述性結果，並非獨立確認或新的融合演算法；未估計此分解的信賴區間。不同起點可能重疊，CU-BEMS僅一棟實體建築。',
 '固定融合的 fallback 與專家輸入範圍沿用原實驗；hurdle 融合會改變歷史不足序列的回退組合。兩個模型預測不同不代表該差異必然有用，必須同時考慮各自誤差。']
(ROOT/'融合互補性分析_20261010.txt').write_text('\n'.join(lines),encoding='utf8')
pins[str(Path(__file__))]=sha(__file__)
write(ROOT/'validation.json',dict(status='PASS21_AGGREGATE_81_STRATIFIED_IDENTITIES_AND9_DIRECT_PREDICTION_REPLAYS',
    source_pins=pins,new_target_values_decoded=False,new_fits=0,weights_searched=False,descriptive_not_causal=True,
    main_direct_prediction_checks=len(direct_checks),external_disagreement_inferred_from_scored_mse=True,
    final_test_read=False,novelty_proven=False))
print(means.to_string(index=False),flush=True)
