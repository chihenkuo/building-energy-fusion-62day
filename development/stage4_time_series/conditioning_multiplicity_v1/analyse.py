"""Bonferroni-type paired site-bootstrap sensitivity for all18 contrasts."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent;SOURCE=TS/'conditioning_complete_v1/results';sys.path.insert(0,str(TS))
from panel import *
FAMILIES=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT'];ARMS=['native','mask_fill','target_floor','mask_fill_target_floor'];ORIGINS=['2016-06-01','2016-07-01','2016-08-01']


def freeze():
    s=read(SOURCE/'completion.json');need(s['status']=='PASS72_COMPLETE_THREE_ORIGIN_AGGREGATE_REPLAYS_AND18_JOINT_SITE_CONTRASTS','Incomplete source')
    verify(s['input_pins']);verify(s['output_pins'])
    write(ROOT/'plan.json',dict(status='FROZEN_ALL18_CONDITIONING_MULTIPLICITY_SENSITIVITY',alpha=.05,comparisons=18,replicates=100000,seeds=[20261010,20261011],
        primary_seed=20261010,tail_probability=.05/(2*18),
        method='Paired site percentile bootstrap; same site weights across all arms and all three origins. Per-contrast tails alpha/(2*18). Primary seed reproduces the earlier first2000 unadjusted intervals. Independent second seed diagnoses Monte Carlo stability; do not pick a seed based on the result.',
        scope='Only the18 numerical-conditioning comparisons versus their native model. This does not correct the entire project model search, post-hoc hypothesis selection, secondary metrics or all other experiments.',
        pins={str(Path(__file__)):sha(Path(__file__)),str(SOURCE/'completion.json'):sha(SOURCE/'completion.json'),**s['input_pins'],**s['output_pins']},
        new_fits=0,new_target_reads=False))
    print('FROZEN',sha(ROOT/'plan.json'),flush=True)


def classify(lo,hi):
    return 'positive' if lo>0 else 'negative' if hi<0 else 'crosses_zero'


def run(digest):
    need(sha(ROOT/'plan.json')==digest,'Changed analysis plan');r=read(ROOT/'plan.json');verify(r['pins']);prior=pd.read_csv(SOURCE/'paired_three_origin_contrasts.csv')
    allgroups={}
    for family in FAMILIES:
        for origin in ORIGINS:
            for arm in ARMS:
                path=(TS/'scoring_v2'/f'{origin}_{family}' if arm=='native' else TS/'conditioning_v1/scoring_v1'/arm/f'{origin}_{family}')/'sequence_plus_fixed_fallback_groups.csv'
                need(str(path) in r['pins'],'Unpinned group input');allgroups[family,origin,arm]=pd.read_csv(path).groupby('site_id')[['n','sse']].sum()
    sites=sorted(set().union(*(set(g.index) for g in allgroups.values())));need(len(sites)==16,'Changed site cohort')
    indices={seed:np.random.default_rng(seed).integers(0,len(sites),(r['replicates'],len(sites))) for seed in r['seeds']}
    rows=[];draws=[];keys=[];replays=0
    for family in FAMILIES:
        counts=np.stack([allgroups[family,o,'native'].reindex(sites,fill_value=0).n.to_numpy() for o in ORIGINS])
        errors={arm:np.stack([allgroups[family,o,arm].reindex(sites,fill_value=0).sse.to_numpy() for o in ORIGINS]) for arm in ARMS}
        for o in ORIGINS:
            for arm in ARMS:np.testing.assert_array_equal(allgroups[family,o,arm].reindex(sites,fill_value=0).n,allgroups[family,o,'native'].reindex(sites,fill_value=0).n)
        reference=np.sqrt(errors['native'].sum(1)/counts.sum(1)).mean();boot={}
        for seed,sampled in indices.items():
            denominator=counts[:,sampled].sum(2);need((denominator>0).all(),'Empty resample')
            native=np.sqrt(errors['native'][:,sampled].sum(2)/denominator).mean(0);need((native>0).all(),'Zero-error reference')
            boot[seed]={a:100*(1-np.sqrt(errors[a][:,sampled].sum(2)/denominator).mean(0)/native) for a in ARMS[1:]}
        for arm in ARMS[1:]:
            point=100*(1-np.sqrt(errors[arm].sum(1)/counts.sum(1)).mean()/reference)
            original=prior[(prior.family==family)&(prior.arm==arm)].iloc[0];values=boot[r['primary_seed']][arm]
            np.testing.assert_allclose(point,original.gain_pct,rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(np.quantile(values[:2000],[.025,.975]),[original.lower95,original.upper95],rtol=1e-10,atol=1e-10);replays+=1
            unlo,unhi=np.quantile(values,[.025,.975]);lo,hi=np.quantile(values,[r['tail_probability'],1-r['tail_probability']])
            secondary=boot[r['seeds'][1]][arm];lo2,hi2=np.quantile(secondary,[r['tail_probability'],1-r['tail_probability']])
            halflo,halfhi=np.quantile(values[:50000],[r['tail_probability'],1-r['tail_probability']])
            need(np.isfinite(values).all() and np.isfinite(secondary).all(),'Nonfinite bootstrap draws')
            rows.append(dict(family=family,arm=arm,gain_pct=point,unadjusted_lower95=unlo,unadjusted_upper95=unhi,bonferroni_lower=lo,bonferroni_upper=hi,
                secondary_seed_lower=lo2,secondary_seed_upper=hi2,first50000_lower=halflo,first50000_upper=halfhi,
                unadjusted_class=classify(unlo,unhi),adjusted_class=classify(lo,hi),secondary_seed_class=classify(lo2,hi2),
                sign_stable_both_seeds=classify(lo,hi)==classify(lo2,hi2),improved_origins=int(original.improved_origins)))
            draws.append(np.stack([values,secondary]));keys.append(family+'__'+arm)
        print('BOOTSTRAP_COMPLETE',family,flush=True)
    need(replays==18 and len(rows)==18,'Incomplete family')
    out=ROOT/'results';out.mkdir(exist_ok=False);frame=pd.DataFrame(rows);frame.to_csv(out/'all18_corrected_intervals.csv',index=False)
    np.savez_compressed(out/'bootstrap_draws.npz',gain_pct=np.stack(draws,axis=1),keys=np.array(keys),seeds=np.array(r['seeds']),site_ids=np.array(sites))
    lines=['前處理消融：18項比較的多重比較敏感度分析','',
        '對全部6模型×3種前處理改動一起分析，沒有依結果挑出要校正的項目。每個seed重抽樣100,000次；同一site在三個起點與各模型使用相同重抽權重。',
        '採Bonferroni型bootstrap百分位區間：每端分位點為0.05/(2×18)=0.00138889，每個區間的名目涵蓋率為99.7222%。在邊際區間有效的前提下，這對應18項比較整體約95%的涵蓋目標；bootstrap與僅16個site下並無精確涵蓋率保證。',
        '主要seed20261010；另以20261011檢查Monte Carlo穩定度，不因結果選seed。原先18個點估計與2,000次未校正區間全部重現。','',
        '改善百分比為正代表誤差降低；下列為主要seed的多重比較區間：']
    for q in frame.itertuples():
        label={'positive':'區間全正','negative':'區間全負','crosses_zero':'區間跨零'}[q.adjusted_class]
        lines.append(f'{q.family}/{q.arm}：{q.gain_pct:.3f}%，區間[{q.bonferroni_lower:.3f}, {q.bonferroni_upper:.3f}]%；{label}；兩seed判讀'+('一致。' if q.sign_stable_both_seeds else '不一致，須保留Monte Carlo不確定性。'))
    lines+=['','論文解讀：',
        '校正後區間跨零的項目，只能陳述觀察到的效果大小；不宜寫成已確認、可穩定重現的改善。',
        '即使區間全正，仍是條件於既有模型與這16個site的開發結果，不包含重訓seed變異或全新資料集外推。',
        '本校正只涵蓋18個前處理主指標比較，不涵蓋整個專案反覆模型搜尋與事後新增假設；不能把它當作最終確認試驗、創新性證明或SOTA證据。',
        '沒有新增訓練，也沒有重新讀取逐筆標籤；全部計算使用已驗證的群組n與SSE。']
    report=out/'前處理多重比較敏感度_20261010.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(out/'completion.json',dict(status='PASS18_ORIGINAL_REPLAYS_AND_TWO100000_DRAW_MULTIPLICITY_ANALYSES',plan_sha256=digest,
        replayed_contrasts=18,bootstrap_seeds=r['seeds'],replicates_per_seed=r['replicates'],comparisons=18,
        classes=frame.adjusted_class.value_counts().to_dict(),seed_class_disagreements=int((~frame.sign_stable_both_seeds).sum()),
        output_pins={str(p):sha(p) for p in out.iterdir() if p.is_file()},new_fits=0,new_target_reads=False))
    print(frame[['family','arm','gain_pct','bonferroni_lower','bonferroni_upper','adjusted_class','sign_stable_both_seeds']].to_string(index=False),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[2])
