"""All-arm result checks plus the capacity-matched direct/residual contrast."""
import sys, json, datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;EXP=TS/'residual_stacking_v1'
sys.path.insert(0,str(EXP));sys.path.insert(0,str(TS))
from experiment import ARMS, CONTROLS
from panel import *
from fixed_history_blends_v1 import packet,reference,metadata_grid,load_score_targets,score_observations,paired_block_bootstrap
from analyse_fixed_history_blends_v1 import contrast

PLAN=ROOT/'report_plan.json'

def freeze():
    checks=read(ROOT/'report_format_check.json')
    need(checks['status']=='PASS12_EXISTING_PAIRED_POINT_FORMAT_REPLAYS_AND_IMPORT','Report format unchecked')
    # The check includes this script's digest; rerun it after edits before freezing.
    verify(checks['pins'])
    paths=[Path(__file__),ROOT/'wait_report.py',EXP/'release.json',EXP/'experiment.py',EXP/'models.py',EXP/'score.py',
           TS/'fixed_history_blends_v1.py',TS/'analyse_fixed_history_blends_v1.py',ROOT/'report_format_check.json']
    for name in ['external_metrics.py','monthly_target_store.py','paired_block_bootstrap.py']:
        paths.append(RESEARCH/'external_candidates/cu_bems'/name)
    need(not PLAN.exists(),'Plan already exists')
    write(PLAN,dict(status='FROZEN_ALL49_SCORE_CHECKS_AND_DIRECT_RESIDUAL_PAIR',pins={str(p):sha(p) for p in paths},
        extra_pair=['gbdt_direct4','gbdt_residual4'],datasets=['main','external'],
        rationale='Same historical rows, features, target variance scale and LightGBM settings. Contrast the equal4 residual shortcut against direct prediction. Different function parameterizations; no claim of identical effective function class.',
        analysis='Replay all21 controls, all49 score cells,21 main group/stratum partitions,24 planned point contrasts; add main site and external seven-day block paired contrast of residual versus direct, giving26 contrasts. Report all arms regardless of sign.',
        limits='Adaptive development, no multiplicity correction or final-test claim. Extra external pair re-reads the same four2019 outcome windows only after all49 forecasts and original scores complete.',
        created_at=datetime.datetime.now().astimezone().isoformat()))
    print('FROZEN',sha(PLAN),flush=True)

def unpack(ds,v):
    if ds=='main':return v['reference_equal_origin_rmsle'],v['candidate_equal_origin_rmsle'],v['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95']
    return v['reference_primary'],v['candidate_primary'],v['relative_improvement_percent_ci95_percentile']

def run(digest):
    need(sha(PLAN)==digest,'Changed report plan');plan=read(PLAN);verify(plan['pins'])
    release=read(EXP/'release.json');verify(release['pins']);d=EXP/'gate_scoring_v1'
    s=read(d/'summary.json');done=read(EXP/'prediction_completion.json')
    need(s['status']=='COMPLETE49_NESTED_STACKING_COMPARISONS' and s['release_sha256']==sha(EXP/'release.json'),'Incomplete scored study')
    need(done['status']=='COMPLETE49_STACKING_FORECASTS_28_FITS' and len(done['predictions'])==49,'Incomplete predictions')
    verify(done['pins']);verify(done['historical_expert_pins'])
    out=ROOT/'results';out.mkdir(exist_ok=False)
    f=pd.read_csv(d/'per_origin.csv');old=pd.read_csv(EXP/'control_replay.csv')
    expected={(ds,o,a) for ds,origins in release['origins'].items() for o in origins for a in ARMS}
    need(len(f)==49 and not f.duplicated(['dataset','origin','arm']).any(),'Duplicate/missing scores')
    need(set(f[['dataset','origin','arm']].itertuples(index=False,name=None))==expected,'Wrong score roster')
    controls=f[f.arm.isin(CONTROLS)].merge(old,on=['dataset','origin','arm'],suffixes=('_new','_old'),validate='one_to_one')
    need(len(controls)==21,'Incomplete control roster')
    for k in ['rows','rmsle','macro_stream_rmsle']:np.testing.assert_allclose(controls[k+'_new'],controls[k+'_old'],rtol=1e-12,atol=1e-12)
    means=f.groupby(['dataset','arm'])[['rmsle','macro_stream_rmsle']].mean().sort_index()
    reported=pd.read_csv(d/'comparison.csv').set_index(['dataset','arm'])
    np.testing.assert_allclose(means,reported.loc[means.index,means.columns],rtol=1e-12,atol=1e-12)
    strata=pd.read_csv(d/'strata.csv');source_pins={str(p):sha(p) for p in [PLAN,d/'summary.json',d/'per_origin.csv',d/'comparison.csv',d/'strata.csv',d/'daily_metrics.csv',EXP/'prediction_completion.json']}
    for r in f[f.dataset=='main'].itertuples():
        gp=d/'main'/f'{r.origin}_{r.arm}_groups.csv';g=pd.read_csv(gp);source_pins[str(gp)]=sha(gp)
        need(int(g.n.sum())==r.rows,'Group counts disagree')
        np.testing.assert_allclose([g.sse.sum(),np.sqrt(g.sse/g.n).mean(),np.sqrt(g.sse.sum()/g.n.sum())],[r.sse,r.macro_stream_rmsle,r.rmsle],rtol=1e-12,atol=1e-12)
        q=strata[(strata.origin==r.origin)&(strata.arm==r.arm)].set_index('stratum')
        for labels in [['zero','positive'],['meter0','meter1','meter2','meter3'],['days1_7','days8_28','days29_62']]:
            need(int(q.loc[labels,'rows'].sum())==r.rows,'Stratum counts disagree')
            np.testing.assert_allclose(q.loc[labels,'sse'].sum(),r.sse,rtol=1e-12,atol=1e-12)
    contrasts=[]
    def add(ds,arm,ref,v):
        b,p,ci=unpack(ds,v);np.testing.assert_allclose([b,p],[means.loc[(ds,ref),'rmsle'],means.loc[(ds,arm),'rmsle']],rtol=1e-12,atol=1e-12)
        contrasts.append(dict(dataset=ds,candidate=arm,reference=ref,gain_pct=100*(1-p/b),lower95=ci[0],upper95=ci[1]))
    for arm,refs in s['comparisons'].items():
        for ref,results in refs.items():
            for ds,v in results.items():add(ds,arm,ref,v)
    need(len(contrasts)==24,'Wrong original paired comparison count')
    ref,arm=plan['extra_pair'];v,_=contrast(d/'main',ref,arm);add('main',arm,ref,v)
    extras={'main':v};errors={a:{} for a in [ref,arm]};access={}
    _,_,binding,_=packet('external');contract=read(binding['contract'])
    need(release['origins']['external']==['2019-01-01','2019-04-01','2019-07-01','2019-10-01'],'Unexpected external windows')
    for origin in release['origins']['external']:
        base=reference(binding,origin,'external');meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=1488))
        np.testing.assert_array_equal(meta.row_id,base.row_id)
        target,access[origin]=load_score_targets(binding['stores'],contract,origin=origin)
        for a in [ref,arm]:
            item=next(i for i in done['predictions'] if (i['dataset'],i['origin'],i['arm'])==('external',origin,a))
            pred=pd.read_parquet(item['path']);np.testing.assert_array_equal(pred.row_id,base.row_id)
            metrics,scored=score_observations(meta,target,pred);errors[a][origin]=scored
            oldrow=f[(f.dataset=='external')&(f.origin==origin)&(f.arm==a)].iloc[0]
            need(metrics['n']==oldrow.rows,'Extra pair cohort mismatch')
            np.testing.assert_allclose([metrics['rmsle_kw'],metrics['macro_stream_rmsle_kw']],[oldrow.rmsle,oldrow.macro_stream_rmsle],rtol=1e-12,atol=1e-12)
    v=paired_block_bootstrap(errors[ref],errors[arm]);extras['external']=v;add('external',arm,ref,v)
    c=pd.DataFrame(contrasts);need(len(c)==26 and not c.duplicated(['dataset','candidate','reference']).any(),'Wrong final paired roster')
    c.to_csv(out/'checked26_contrasts.csv',index=False);write(out/'direct_residual_contrast.json',extras);write(out/'target_access_receipts.json',access)
    daily=pd.read_csv(d/'daily_metrics.csv');need(len(daily)==28,'Wrong daily roster')
    for o,g in daily.groupby('origin'):need(len(g)==7 and g.arm.nunique()==7 and g.complete_stream_days.nunique()==1,'Daily cohorts differ')
    dm=daily.groupby('arm')[['daily_energy_mae_kwh','daily_peak_mae_kw']].mean()
    lines=['殘差修正與直接堆疊：完整比較','',
        '四個基礎專家為LightGBM、週期歷史平均、Chronos2、TimesFM3；模型僅由預測起點前兩段校準資料訓練。',
        '28個新模型、28組新預測、21組控制預測。49組預測全部完成後才評分。',
        'gbdt_direct4與gbdt_residual4使用相同校準樣本、特徵、目標標準差及LightGBM設定；差別為直接預測或修正四專家平均的殘差。這是輸出參數化的消融，並不保證有效函數空間完全相同。','']
    for ds,label in [('main','主資料集三個起點'),('external','CU-BEMS四個起點、同一實體建築')]:
        lines.append(label+'；等權起點平均RMSLE，越低越好：')
        for a in ARMS:lines.append(f'{a}: {means.loc[(ds,a),"rmsle"]:.6f}')
        for r in c[c.dataset==ds].itertuples():lines.append(f'{r.candidate} 相對 {r.reference}：改善 {r.gain_pct:.3f}%；探索性95%區間 [{r.lower95:.3f}, {r.upper95:.3f}]%。')
        lines.append('')
    lines+=['主資料集分層RMSLE相對equal4的改善：']
    for label in ['zero','positive','days1_7','days8_28','days29_62','meter0','meter1','meter2','meter3']:
        q=strata[strata.stratum==label].groupby('arm').rmsle.mean()
        lines.append(label+'；'+'；'.join(f'{a}={100*(1-q[a]/q["equal4"]):.3f}%' for a in ARMS[3:]))
    lines+=['','CU-BEMS次要能源指標：']
    for a in ARMS:lines.append(f'{a}: 每分表每日能源MAE={dm.loc[a,"daily_energy_mae_kwh"]:.6f} kWh；每日最大小時平均功率MAE={dm.loc[a,"daily_peak_mae_kw"]:.6f} kW。')
    lines+=['','判讀限制：',
        '這些是標準堆疊與殘差修正對照；改善本身不構成演算法創新，也不能在不同資料切分下宣稱超越文獻。',
        '主資料集按site重抽樣，CU-BEMS按七日時間區塊重抽樣；區間沒有校正反覆選模或多重比較，不代表新建築泛化或重訓seed變異。',
        '兩段內層校準期間重疊；外層起點也非獨立試驗。所有結果均屬適應式開發，保留的最終測試尚未評估。',
        '各新模型、equal4及equal3_chronos使用相同不足歷史fallback；既有half_hurdle_equal4的fallback不同，差異不能完全歸因於融合器。',
        '基礎LightGBM使用觀測未來天氣；此實驗不等同於完全未知未來天氣的即時預報。',
        '每日指標限完整24小時的分表日，不能當成全棟同時尖峰或實際節能收益。']
    report=out/'殘差修正完整結果_20261010.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(out/'validation.json',dict(status='PASS49_SCORES_21_CONTROLS_21_PARTITIONS_26_PAIRED_POINTS',plan_sha256=digest,source_pins=source_pins,
        output_pins={str(p):sha(p) for p in out.iterdir() if p.is_file()},new_model_fits=0,
        outer_development_targets_reread_for_extra_external_pair=True,final_test_read=False))
    print(report,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[2])
