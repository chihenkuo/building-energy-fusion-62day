"""Three-origin factorial summaries and paired site bootstrap, aggregates only."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;sys.path.insert(0,str(TS))
from panel import *
ORIGINS=['2016-06-01','2016-07-01','2016-08-01']
FAMILIES=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']
ARMS=['native','mask_fill','target_floor','mask_fill_target_floor']


def main():
    controller=read(TS/'conditioning_v1/summary.json')
    need(controller['status']=='COMPLETE_CONDITIONING_ABLATION' and controller['completed_jobs']==controller['planned_jobs']==216,'Incomplete experiment')
    pins={str(TS/'conditioning_v1/summary.json'):sha(TS/'conditioning_v1/summary.json')};frames=[];strata=[];steps=[];factorial=[]
    for origin in ORIGINS:
        directory=ROOT/origin;s=read(directory/'summary.json');need(s['status']=='COMPLETE_ONE_ORIGIN_SIX_FAMILY_AGGREGATE_REPLAY' and s['origin']==origin,'Incomplete origin review')
        verify(s['input_pins']);pins.update(s['input_pins'])
        for filename,container in [('overall',frames),('strata',strata),('selected_steps',steps),('factorial_mse',factorial)]:
            p=directory/(filename+'.csv');q=pd.read_csv(p);q['origin']=origin;container.append(q);pins[str(p)]=sha(p)
        pins[str(directory/'summary.json')]=sha(directory/'summary.json')
    frame=pd.concat(frames,ignore_index=True);strata=pd.concat(strata,ignore_index=True);steps=pd.concat(steps,ignore_index=True);factorial=pd.concat(factorial,ignore_index=True)
    need(len(frame)==72 and not frame.duplicated(['origin','family','arm']).any(),'Wrong score roster')
    need(set(frame[['origin','family','arm']].itertuples(index=False,name=None))=={(o,f,a) for o in ORIGINS for f in FAMILIES for a in ARMS},'Missing study cell')
    comparisons=[]
    for family in FAMILIES:
        groups={}
        for origin in ORIGINS:
            for arm in ARMS:
                p=(TS/'scoring_v2'/f'{origin}_{family}' if arm=='native' else TS/'conditioning_v1/scoring_v1'/arm/f'{origin}_{family}')/'sequence_plus_fixed_fallback_groups.csv'
                g=pd.read_csv(p).groupby('site_id')[['n','sse']].sum();need(str(p) in pins and sha(p)==pins[str(p)],'Unpinned group file');groups[origin,arm]=g
        sites=sorted(set().union(*(set(g.index) for g in groups.values())))
        counts=np.stack([groups[o,'native'].reindex(sites,fill_value=0).n.to_numpy() for o in ORIGINS])
        errors={a:np.stack([groups[o,a].reindex(sites,fill_value=0).sse.to_numpy() for o in ORIGINS]) for a in ARMS}
        for o in ORIGINS:
            for a in ARMS:np.testing.assert_array_equal(groups[o,a].reindex(sites,fill_value=0).n,groups[o,'native'].reindex(sites,fill_value=0).n)
        sampled=np.random.default_rng(20261010).integers(0,len(sites),(2000,len(sites)))
        denominator=counts[:,sampled].sum(2);native_boot=np.sqrt(errors['native'][:,sampled].sum(2)/denominator).mean(0)
        ref=np.sqrt(errors['native'].sum(1)/counts.sum(1)).mean()
        for a in ARMS[1:]:
            candidate=np.sqrt(errors[a].sum(1)/counts.sum(1)).mean();boot=np.sqrt(errors[a][:,sampled].sum(2)/denominator).mean(0)
            gain=100*(1-boot/native_boot);lo,hi=np.quantile(gain,[.025,.975])
            q=frame[(frame.family==family)&(frame.arm==a)].sort_values('origin');b=frame[(frame.family==family)&(frame.arm=='native')].sort_values('origin')
            np.testing.assert_allclose([candidate,ref],[q.rmsle.mean(),b.rmsle.mean()],rtol=1e-12)
            comparisons.append(dict(family=family,arm=a,native_equal_origin_rmsle=ref,candidate_equal_origin_rmsle=candidate,gain_pct=100*(1-candidate/ref),lower95=lo,upper95=hi,improved_origins=int((q.rmsle.to_numpy()<b.rmsle.to_numpy()).sum()),site_clusters=len(sites),replicates=2000,same_site_weights_across_origins=True))
    out=ROOT/'results';out.mkdir(exist_ok=False)
    for name,q in [('per_origin',frame),('strata',strata),('selected_steps',steps),('factorial_mse',factorial),('paired_three_origin_contrasts',pd.DataFrame(comparisons))]:q.to_csv(out/(name+'.csv'),index=False)
    average=frame.groupby(['family','arm'])[['rmsle','macro_stream_rmsle']].mean().reset_index();average.to_csv(out/'equal_origin_comparison.csv',index=False)
    contrasts=pd.DataFrame(comparisons)
    lines=['六類深度模型的完整三起點前處理消融','',
        '216項新條件設定訓練工作完成；加上既有native對照，共72組「模型族×設定×預測起點」分數。每項訓練工作包含歷史驗證選步數與重訓，不能把216直接稱為全部模型擬合次數。',
        'main資料集：2016-06-01、2016-07-01、2016-08-01；每次直接預測62天，採相同觀測列與固定fallback。',
        'mask_fill僅調整缺失輸入在標準化後的填補值，保留真實零值與可用性遮罩；target_floor對目標標準差設定0.1下限；both同時啟用。','',
        '以下RMSLE是三個起點的等權平均（越低越好）：']
    table=average.pivot(index='family',columns='arm',values='rmsle')
    for family in FAMILIES:lines.append(family+'；'+'；'.join(f'{a}={table.loc[family,a]:.6f}' for a in ARMS))
    lines+=['','相對同模型native設定的變化：']
    for r in contrasts.itertuples():lines.append(f'{r.family}/{r.arm}：改善{r.gain_pct:.3f}%，site配對95%區間[{r.lower95:.3f}, {r.upper95:.3f}]%；{r.improved_origins}/3個起點改善。')
    lines+=['','重現與限制：',
        '已逐格核對群組筆數、SSE、RMSLE、macro-stream RMSLE、固定LightGBM基線、fallback一致性，以及零／非零、meter與預測區間的分層加總。此處重算既有誤差彙總，沒有重新讀取逐筆標籤。',
        '三起點bootstrap對相同site同步重抽樣，保留起點間的site關聯；不把重疊預測期間當獨立樣本。18個比較未做多重比較校正。',
        '單一seed與緊湊訓練預算；包含內層選定步數與最佳化路徑的差異，不能據此宣稱某架構普遍較差。',
        '目前僅主資料集的數值前處理消融，不是外部驗證、最終測試或新模型的創新性證據；所有結果仍屬反覆使用的開發資料。']
    report=out/'三起點前處理消融總結_20261010.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(out/'completion.json',dict(status='PASS72_COMPLETE_THREE_ORIGIN_AGGREGATE_REPLAYS_AND18_JOINT_SITE_CONTRASTS',conditioning_jobs=216,arm_family_origin_cells=72,comparisons=18,
        input_pins=pins,script_sha256=sha(Path(__file__)),output_pins={str(p):sha(p) for p in out.iterdir() if p.is_file()},new_target_reads=False,new_fits=0,
        limitations=['Adaptive development','One seed and compact fit budget','Aggregate audit, not a new prediction-to-target replay','No final-test or novelty claim']))
    print(table.to_string(),flush=True)


if __name__=='__main__':main()
