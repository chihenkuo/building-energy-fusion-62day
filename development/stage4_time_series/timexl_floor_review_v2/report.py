"""Matched architecture x target-scale conditioning comparison; all completed arms required."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys, shutil
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent
sys.path.insert(0,str(TS))
from panel import *
from fixed_history_blends_v1 import packet,reference,metadata_grid,load_score_targets,score_observations,paired_block_bootstrap,daily_rows,summarize_daily
from analyse_fixed_history_blends_v1 import contrast
EXPS={'native':TS/'timexl_numeric_v1','floor01':TS/'timexl_numeric_floor_v1'}
FAMILIES=['TimeXLNumAdapt','MatchedConvReg']
ARMS={f'{family}_{condition}':(family,condition) for condition in EXPS for family in FAMILIES}
PAIRS=[('TimeXLNumAdapt_native','MatchedConvReg_native'),('TimeXLNumAdapt_floor01','MatchedConvReg_floor01'),
       ('TimeXLNumAdapt_floor01','TimeXLNumAdapt_native'),('MatchedConvReg_floor01','MatchedConvReg_native')]+[(a,'reference') for a in ARMS]
ORIGINS={'main':['2016-06-01','2016-07-01','2016-08-01'],'external':['2019-01-01','2019-04-01','2019-07-01','2019-10-01']}

def merge_daily(coverage, summary):
    for key in coverage.keys() & summary.keys():
        need(coverage[key] == summary[key], 'Inconsistent daily coverage: '+key)
    return {**coverage, **summary}


def preflight():
    # No output or label access before this barrier passes for BOTH budgets.
    for condition,exp in EXPS.items():
        path=exp/'summary_v1.json';need(path.exists(),f'INCOMPLETE_CONDITION_{condition}')
        s=read(path);need(s['status']=='COMPLETE_TWO_TIMEXL_NUMERIC_COMPONENTS_TWO_DATASET_COMPARISON',f'INCOMPLETE_CONDITION_{condition}')
        need(s['completed_jobs']==48 and s['real_model_fits']==96,'Wrong completed roster')
        need(s['release_sha256']==sha(exp/'release_v1.json'),'Release mismatch')
        verify(s['score_pins']);verify(read(exp/'release_v1.json')['pins'])
        done=read(exp/'predictions_summary_v1.json');need(done['completed_jobs']==48,'Missing prediction jobs')
        expected={(ds,o,f,m) for ds,origins in ORIGINS.items() for o in origins for f in FAMILIES for m in range(4 if ds=='main' else 3)}
        observed={(r['dataset'],r['origin'],r['family'],r['meter']) for r in done['results'] if r['status']=='COMPLETE'}
        need(len(done['results'])==48 and observed==expected,'Incomplete or duplicate roster')
        for r in done['results']:
            p=Path(r['path'])/'result.json';need(sha(p)==r['result_sha256'],'Receipt changed')

def unpack(ds,v):
    if ds=='main':return v['reference_equal_origin_rmsle'],v['candidate_equal_origin_rmsle'],v['paired_cluster_intervals']['site_id']['pooled_gain_pct_CI95']
    return v['reference_primary'],v['candidate_primary'],v['relative_improvement_percent_ci95_percentile']

def run(digest):
    plan=ROOT/'plan.json';need(sha(plan)==digest,'Changed report plan');verify(read(plan)['pins']);preflight()
    out=ROOT/'results';out.mkdir(exist_ok=False);groups=out/'main_groups';groups.mkdir()
    records=[];strata=[];cost=[];source_pins={str(plan):sha(plan)}
    def pin(p):source_pins[str(p)]=sha(p)
    for condition,exp in EXPS.items():
        pin(exp/'summary_v1.json');pin(exp/'predictions_summary_v1.json')
        for r in read(exp/'predictions_summary_v1.json')['results']:
            p=Path(r['path'])/'result.json';receipt=read(p);pin(p);d=receipt['details']
            selected=read(p.parent/'selected_steps.json');pin(p.parent/'selected_steps.json')
            need(selected['steps']==d['selected_steps']<=200,'Invalid selected steps')
            if condition=='floor01':need(d['target_scale_floor']==.1 and d['target_floor_applied_on_reload'],'Missing floor recipe')
            else:need('target_scale_floor' not in d,'Unexpected baseline floor')
            cost.append(dict(dataset=r['dataset'],origin=r['origin'],arm=f"{r['family']}_{condition}",meter=r['meter'],
                selected_steps=d['selected_steps'],budget_cap_binding=selected['budget_cap_binding'],
                selection_seconds=d['selection_seconds'],refit_seconds=d['refit_seconds'],prediction_seconds=d['prediction_seconds'],
                parameter_count=d['parameter_count'],reload_max_abs=d['checkpoint_reload_max_abs_difference']))
    # Main uncertainty uses already saved group sufficient statistics; no target decoding.
    for origin in ORIGINS['main']:
        baseline=None;coverage=None;keys=['building_id','meter','site_id']
        for arm,(family,condition) in ARMS.items():
            folder=EXPS[condition]/'main_scoring_v1'/f'{origin}_{family}';s=read(folder/'summary.json');pin(folder/'summary.json')
            gp=folder/'sequence_plus_fixed_fallback_groups.csv';bp=folder/'fixed_LGB127_groups.csv';pin(gp);pin(bp)
            g=pd.read_csv(gp);b=pd.read_csv(bp)
            need(not g.duplicated(keys).any() and not b.duplicated(keys).any(),'Duplicate groups')
            pd.testing.assert_frame_equal(g[keys+['n']],b[keys+['n']])
            if baseline is None:
                baseline=b
                shutil.copyfile(bp,groups/f'{origin}_reference_groups.csv')
                records.append(dict(dataset='main',origin=origin,arm='reference',**s['metrics']['fixed_LGB127']))
            else:pd.testing.assert_frame_equal(b,baseline,check_exact=True)
            current_coverage=(s['eligible_rows'],s['fallback_rows'])
            if coverage is None:coverage=current_coverage
            else:need(coverage==current_coverage,'Main eligibility coverage differs')
            metric=s['metrics']['sequence_plus_fixed_fallback']
            np.testing.assert_allclose([g.n.sum(),g.sse.sum(),np.sqrt(g.sse.sum()/g.n.sum()),np.sqrt(g.sse/g.n).mean()],
                [metric['rows'],metric['sse'],metric['rmsle'],metric['macro_stream_rmsle']],rtol=1e-12,atol=1e-12)
            shutil.copyfile(gp,groups/f'{origin}_{arm}_groups.csv');records.append(dict(dataset='main',origin=origin,arm=arm,**metric))
            sp=folder/'strata.csv';pin(sp);q=pd.read_csv(sp);q=q[q.system=='sequence_plus_fixed_fallback'].copy();q['arm']=arm;q['origin']=origin;strata.append(q)
    # External paired comparisons need observed-row errors; reread the same four2019 windows only.
    _,_,binding,_=packet('external');contract=read(binding['contract']);access={};errors={a:{} for a in ['reference',*ARMS]};daily=[]
    old={b:read(e/'external_scoring_v1/per_origin_metrics.json') for b,e in EXPS.items()}
    for exp in EXPS.values():pin(exp/'external_scoring_v1/per_origin_metrics.json')
    for origin in ORIGINS['external']:
        base=reference(binding,origin,'external');meta=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=1488))
        np.testing.assert_array_equal(meta.row_id,base.row_id);predictions={'reference':base[['row_id','prediction_log']].copy()};common_mask=None
        for arm,(family,condition) in ARMS.items():
            frames=[]
            for meter in range(3):
                job=EXPS[condition]/'runs/run_v1/external'/f'{origin}_{family}_meter{meter}';receipt=read(job/'result.json');verify(receipt['artifact_pins'])
                need(receipt['details']['checkpoint_reload_prediction_verified'] and not receipt['outer_target_values_read'],'Invalid receipt')
                frames.append(pd.read_parquet(job/'predictions_with_fallback_required.parquet'))
            f=pd.concat(frames,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
            np.testing.assert_array_equal(f.original_row_id,meta.row_id);mask=f.sequence_eligible.to_numpy()
            if common_mask is None:common_mask=mask
            else:np.testing.assert_array_equal(common_mask,mask)
            need(f.loc[mask,'prediction_log'].notna().all() and f.loc[~mask,'prediction_log'].isna().all(),'Invalid fallback mask')
            values=np.where(mask,f.prediction_log,base.prediction_log);need(np.isfinite(values).all(),'Invalid predictions')
            predictions[arm]=pd.DataFrame({'row_id':base.row_id,'prediction_log':values})
        target,access[origin]=load_score_targets(binding['stores'],contract,origin=origin)
        for arm,pred in predictions.items():
            metric,scored=score_observations(meta,target,pred);errors[arm][origin]=scored
            budgets=EXPS if arm=='reference' else [ARMS[arm][1]]
            family='reference' if arm=='reference' else ARMS[arm][0]
            for condition in budgets:
                previous=next(x for x in old[condition][family] if x['origin']==origin)
                for k in ['n','rmsle_kw','macro_stream_rmsle_kw','mae_kw','rmse_kw','missing_target_rows']:
                    np.testing.assert_allclose(metric[k],previous[k],rtol=1e-12,atol=1e-12)
            records.append(dict(dataset='external',origin=origin,arm=arm,rows=metric['n'],rmsle=metric['rmsle_kw'],macro_stream_rmsle=metric['macro_stream_rmsle_kw'],mae_kw=metric['mae_kw'],rmse_kw=metric['rmse_kw']))
            dr,coverage=daily_rows(scored);daily.append(dict(origin=origin,arm=arm,**merge_daily(coverage,summarize_daily(dr))))
        print('REPLAYED_EXTERNAL',origin,flush=True)
    need(len(cost)==96,'Wrong cost roster')
    dframe=pd.DataFrame(daily)
    for origin,q in dframe.groupby('origin'):
        need(len(q)==5 and q.complete_stream_days.nunique()==1,'Daily comparison cohort differs')
    f=pd.DataFrame(records);need(len(f)==35 and not f.duplicated(['dataset','origin','arm']).any(),'Wrong score roster')
    means=f.groupby(['dataset','arm'])[['rmsle','macro_stream_rmsle']].mean();comparisons={};checked=[]
    for arm,ref in PAIRS:
        main,pins=contrast(groups,ref,arm);source_pins.update(pins)
        values={'main':main,'external':paired_block_bootstrap(errors[ref],errors[arm])};comparisons[arm+'__vs__'+ref]=values
        for ds,v in values.items():
            b,p,ci=unpack(ds,v);np.testing.assert_allclose([b,p],[means.loc[(ds,ref),'rmsle'],means.loc[(ds,arm),'rmsle']],rtol=1e-12,atol=1e-12)
            checked.append(dict(dataset=ds,candidate=arm,reference=ref,gain_pct=100*(1-p/b),lower95=ci[0],upper95=ci[1]))
    need(len(checked)==16,'Wrong contrast roster')
    f.to_csv(out/'per_origin.csv',index=False);means.to_csv(out/'comparison.csv');pd.concat(strata).to_csv(out/'main_strata.csv',index=False)
    pd.DataFrame(cost).to_csv(out/'training_costs.csv',index=False);pd.DataFrame(daily).to_csv(out/'external_daily_metrics.csv',index=False)
    pd.DataFrame(checked).to_csv(out/'checked16_contrasts.csv',index=False);write(out/'paired_comparisons.json',comparisons);write(out/'target_access_receipts.json',access)
    lines=['TimeXL 數值原型模組與目標尺度下限配對比較','',
        '四組：原型模組／配對 CNN × 原生標準化／目標尺度下限0.1。各組200步上限、相同種子、學習率及固定fallback；實際步數依歷史驗證選定。',
        '兩批共 96 個預測工作、192 次 selector/refit 訓練；這不是 192 個獨立隨機種子。',
        '以下為各起點 RMSLE 等權平均，越低越好：']
    for (ds,arm),row in means.iterrows():lines.append(f'{ds} / {arm}: {row.rmsle:.6f}')
    lines+=['','改善百分比（正值較好）；探索性 95% 成對區間：']
    for r in checked:lines.append(f"{r['dataset']} {r['candidate']} vs {r['reference']}: {r['gain_pct']:+.3f}% [{r['lower95']:+.3f}, {r['upper95']:+.3f}]")
    lines+=['','訓練預算：']
    for arm in ARMS:
        q=[r for r in cost if r['arm']==arm];lines.append(f"{arm}: {len(q)} 工作；選到上限 {sum(r['budget_cap_binding'] for r in q)}；選模＋重訓合計 {sum(r['selection_seconds']+r['refit_seconds'] for r in q):.1f} 秒。")
    lines+=['','判讀界線：不依結果省略負面組別；不自動提升為主要模型。原型相對CNN的效果須在相同前處理比較；各組仍受200步上限限制。',
        '主資料按場址、CU-BEMS 按七天區塊重抽樣。區間未校正這 16 個比較、既有反覆選模或單一訓練種子的變異。CU-BEMS 為單一實體建築。',
        '這是 TimeXL 的有限數值改作，沒有文字或 LLM 模組；不能當完整原作者方法的重現或推翻。',
        '數值模型僅使用歷史氣象，LGB127 使用實際未來氣象。不同資訊條件需保留，不能把相對 LGB 的差異純粹歸因於模型結構。',
        '所有結果屬適應式開發；未使用封存最終測試資料。尺度下限由歷史訓練窗診斷提出，0.1沿用既有conditioning對照；未依本次外部評分搜尋。此改動同時影響輸入縮放及不同視窗的訓練損失加權。',
        '時間為共用主機上的實際工作紀錄，包含其他程序競爭；不視為隔離硬體的速度基準。']
    (out/'數值原型與尺度下限配對結果.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'validation.json',dict(status='PASS35_SCORE_CELLS_16_PAIRED_CONTRASTS_96_JOB_COSTS',plan_sha256=digest,source_pins=source_pins,
        output_pins={str(p):sha(p) for p in out.iterdir() if p.is_file()},new_fits=0,main_targets_reread=False,external_windows_reread=ORIGINS['external'],final_test_read=False,primary_promoted=False))
    print('COMPLETE_PAIRED_ARCHITECTURE_FLOOR_REVIEW',flush=True)

if __name__=='__main__':run(sys.argv[1])
