"""Descriptive effect heterogeneity using pre-origin history and saved group SSE."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent
sys.path.insert(0,str(TS))
from panel import *
FAMILIES=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']
ARMS=['native','mask_fill','target_floor','mask_fill_target_floor']
ORIGINS=['2016-06-01','2016-07-01','2016-08-01']
KEYS=['building_id','meter','site_id']

def group_path(family,origin,arm):
    return (TS/'scoring_v2'/f'{origin}_{family}' if arm=='native' else TS/'conditioning_v1/scoring_v1'/arm/f'{origin}_{family}')/'sequence_plus_fixed_fallback_groups.csv'

def freeze():
    paths=[Path(__file__),TS/'conditioning_complete_v1/results/per_origin.csv',TS/'conditioning_complete_v1/results/completion.json']
    for origin in ORIGINS:
        panel=TS/'prepared_main'/origin
        paths += [panel/n for n in ['manifest.json','catalog.parquet','past_log.npy','past_mask.npy']]
        for f in FAMILIES:
            paths += [group_path(f,origin,a) for a in ARMS]
    write(ROOT/'plan.json',dict(status='FROZEN_DESCRIPTIVE_HISTORY_STRATA',pins={str(p):sha(p) for p in paths},
        origins=ORIGINS,families=FAMILIES,arms=ARMS,
        history='Last672 hours strictly before each origin; observed log1p values only; missing placeholders excluded.',
        partitions=dict(coverage=['below0.5','0.5_to_below0.9','0.9_to_below1','complete1','fallback'],
            observed_log_std=['below0.1','at_least0.1','fallback']),
        comparisons='Every3conditioning arms versus native,all6families,all3origins; report every available stratum without selecting thresholds from new outputs.',
        interpretation='Adaptive descriptive subgroup analysis; no new inferential tests. Features are stream-level history summaries, not exact model-window training normalizers. Models share training across streams; no causal attribution from stratum associations.',
        new_fits=0,forecast_period_target_reads=False,created_at=datetime.datetime.now().astimezone().isoformat()))
    print('FROZEN',sha(ROOT/'plan.json'),flush=True)

def run(digest):
    need(sha(ROOT/'plan.json')==digest,'Changed plan');plan=read(ROOT/'plan.json');verify(plan['pins'])
    out=ROOT/'results';out.mkdir(exist_ok=False);features_by_origin={};feature_rows=[]
    for origin in ORIGINS:
        panel=TS/'prepared_main'/origin;m=read(panel/'manifest.json')
        need(pd.Timestamp(m['history_start'])+pd.Timedelta(hours=m['history_hours'])==pd.Timestamp(origin),'Invalid history boundary')
        cat=pd.read_parquet(panel/'catalog.parquet');need(not cat.duplicated(KEYS).any(),'Duplicate catalog keys')
        y=np.load(panel/'past_log.npy',mmap_mode='r')[:,-672:].astype('float64');mask=np.load(panel/'past_mask.npy',mmap_mode='r')[:,-672:]
        need(mask.dtype==bool and len(y)==len(cat),'Bad history dimensions')
        count=mask.sum(1);safe=np.maximum(count,1);mean=np.where(mask,y,0).sum(1)/safe
        variance=np.where(mask,(y-mean[:,None])**2,0).sum(1)/safe;std=np.sqrt(variance);coverage=count/672
        f=cat[KEYS+['series_index','sequence_eligible']].copy();ix=f.series_index.to_numpy()
        f['coverage']=coverage[ix];f['observed_log_mean']=mean[ix];f['observed_log_std']=std[ix];f['observed_history_count']=count[ix]
        need((f.loc[f.sequence_eligible,'observed_history_count']>=168).all(),'Unexpected eligible history')
        f['coverage_bin']=np.select([f.coverage<.5,f.coverage<.9,f.coverage<1],['below0.5','0.5_to_below0.9','0.9_to_below1'],default='complete1')
        f['std_bin']=np.where(f.observed_log_std<.1,'below0.1','at_least0.1')
        for col in ['coverage_bin','std_bin']:f.loc[~f.sequence_eligible,col]='fallback'
        f['origin']=origin;features_by_origin[origin]=f;feature_rows.append(f)
    pd.concat(feature_rows).to_csv(out/'preorigin_history_features.csv',index=False)
    old=pd.read_csv(TS/'conditioning_complete_v1/results/per_origin.csv');cells=[];joined=[];replays=0
    for family in FAMILIES:
        for origin in ORIGINS:
            native=None
            for arm in ARMS:
                g=pd.read_csv(group_path(family,origin,arm));need(not g.duplicated(KEYS).any(),'Duplicate score group')
                g=g.merge(features_by_origin[origin],on=KEYS,validate='one_to_one',how='left',indicator=True)
                need(g._merge.eq('both').all(),'Unmatched historical feature');g=g.drop(columns='_merge').sort_values(KEYS).reset_index(drop=True)
                score=old[(old.family==family)&(old.origin==origin)&(old.arm==arm)].iloc[0]
                need(int(g.n.sum())==score.rows,'Count mismatch')
                np.testing.assert_allclose([g.sse.sum(),np.sqrt(g.sse.sum()/g.n.sum())],[score.sse,score.rmsle],rtol=1e-10,atol=1e-8);replays+=1
                if arm=='native':native=g.copy()
                else:
                    pd.testing.assert_frame_equal(g[KEYS+['n']],native[KEYS+['n']]);g['native_sse']=native.sse
                    np.testing.assert_allclose(g.loc[~g.sequence_eligible,'sse'],g.loc[~g.sequence_eligible,'native_sse'],rtol=1e-12,atol=1e-12)
                    g['family']=family;g['arm']=arm;joined.append(g)
                for dim in ['coverage_bin','std_bin']:
                    groups=g.groupby(dim,observed=True)
                    need(sum(len(q) for _,q in groups)==len(g),'Stratum partition mismatch')
                    for label,q in groups:
                        cells.append(dict(family=family,origin=origin,arm=arm,dimension=dim,stratum=label,streams=len(q),sites=q.site_id.nunique(),
                            rows=int(q.n.sum()),sse=float(q.sse.sum()),rmsle=float(np.sqrt(q.sse.sum()/q.n.sum())),macro_stream_rmsle=float(np.sqrt(q.sse/q.n).mean())))
            print('CHECKED',family,origin,flush=True)
    need(replays==72,'Incomplete original replay')
    cells=pd.DataFrame(cells);cells.to_csv(out/'all_strata_per_origin.csv',index=False)
    changes=[];parts=[]
    for (family,arm,dim,label),q in cells[cells.arm!='native'].groupby(['family','arm','dimension','stratum']):
        ref=cells[(cells.family==family)&(cells.arm=='native')&(cells.dimension==dim)&(cells.stratum==label)].set_index('origin')
        q=q.set_index('origin');need(set(q.index)==set(ref.index),'Origin cohort mismatch');ref=ref.loc[q.index]
        np.testing.assert_array_equal(q.rows,ref.rows)
        changes.append(dict(family=family,arm=arm,dimension=dim,stratum=label,origins=len(q),rows_across_origins=int(q.rows.sum()),
            stream_origin_count=int(q.streams.sum()),native_equal_origin_rmsle=float(ref.rmsle.mean()),candidate_equal_origin_rmsle=float(q.rmsle.mean()),
            gain_pct=float(100*(1-q.rmsle.mean()/ref.rmsle.mean())),summed_sse_reduction=float(ref.sse.sum()-q.sse.sum()),
            improved_origins=int((q.rmsle<ref.rmsle).sum())))
    c=pd.DataFrame(changes);c.to_csv(out/'all_stratum_contrasts.csv',index=False)
    for (family,arm,dim),q in c.groupby(['family','arm','dimension']):
        expected=sum(float(old[(old.family==family)&(old.origin==o)&(old.arm=='native')].sse.iloc[0]-old[(old.family==family)&(old.origin==o)&(old.arm==arm)].sse.iloc[0]) for o in ORIGINS)
        np.testing.assert_allclose(q.summed_sse_reduction.sum(),expected,rtol=1e-10,atol=1e-8)
    # Preserve site-level matched reductions for inspecting heterogeneity, not new significance tests.
    for g in joined:
        for dim in ['coverage_bin','std_bin']:
            for (label,site),q in g.groupby([dim,'site_id'],observed=True):
                parts.append(dict(family=g.family.iloc[0],arm=g.arm.iloc[0],origin=g.origin.iloc[0],dimension=dim,stratum=label,site_id=int(site),
                    rows=int(q.n.sum()),native_sse=float(q.native_sse.sum()),candidate_sse=float(q.sse.sum())))
    pd.DataFrame(parts).to_csv(out/'paired_site_strata.csv',index=False)
    lines=['前處理改善與預測起點前歷史特徵','',
        '使用既有72組評分的電表群組筆數及SSE，加上各起點前672小時的觀測率與log目標標準差。未讀取新的預測區間逐筆標籤，也未新增模型。',
        '全部6模型、3種前處理相對native的分層结果均保存在CSV。以下列出mask_fill與target_floor；正值表示RMSLE降低。',
        '各層的三起點RMSLE等權平均後比較；資料筆數與電表組成因分層而異。fallback單列，避免把共用回退模型當成深度模型改善。','']
    for family in FAMILIES:
        lines.append(family)
        for arm,dim in [('mask_fill','coverage_bin'),('target_floor','std_bin')]:
            for r in c[(c.family==family)&(c.arm==arm)&(c.dimension==dim)].itertuples():
                lines.append(f'{arm}/{r.stratum}: 改善{r.gain_pct:.3f}%；native={r.native_equal_origin_rmsle:.6f}，候選={r.candidate_equal_origin_rmsle:.6f}；{r.improved_origins}/{r.origins}起點改善；電表×起點數={r.stream_origin_count}。')
        lines.append('')
    lines+=['解讀限制：',
        '這是看過整體結果後的描述性分層，不是預先註冊的確認實驗；沒有做新的顯著性檢定，也不以挑選子群取代整體主指標。',
        '歷史缺測與低變異可能同時關聯site、電表類型、負載大小與營運狀態；分層關聯不能當成因果機制。',
        '各模型共用訓練資料。缺值處理會改變整體訓練與選步數路徑，因此即使完整歷史電表也可能改變；不能把分層差異直接視為只在推論時填值的效果。',
        '歷史標準差只描述推論前28日；不等同每個訓練視窗的實際標準化因子。單一seed、有限訓練預算和外部資料驗證仍是限制。',
        '三起點有重疊觀測，rows_across_origins及stream_origin_count不是獨立樣本數。不同層的SSE減少量可加總，但三起點RMSLE改善百分比不可直接加總。',
        '前一輪18個整體比較的多重比較校正不涵蓋這次新增的分層；此結果不證明創新性或SOTA。']
    p=out/'前處理歷史缺測與變異分層_20261010.txt';p.write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(out/'completion.json',dict(status='PASS72_AGGREGATE_REPLAYS_HISTORY_JOINS_FALLBACK_AND_PARTITION_SSE',plan_sha256=digest,
        group_score_replays=replays,stratum_comparisons=len(c),new_model_fits=0,preorigin_history_values_read=True,forecast_period_target_values_read=False,
        output_pins={str(p):sha(p) for p in out.iterdir() if p.is_file()}))
    print(c[c.family.isin(['NHITS','PatchTST'])&(c.arm=='mask_fill')&(c.dimension=='coverage_bin')].to_string(index=False),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[2])
