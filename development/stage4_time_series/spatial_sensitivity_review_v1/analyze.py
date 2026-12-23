"""Spatial sensitivity from completed group-error summaries; no target/prediction payloads or refits."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
ORIGINS=['2016-06-01','2016-07-01','2016-08-01']
CONTRASTS=[('hurdle_half','lstm_fusion_v1','equal4','half_hurdle_equal4'),
 ('lstm_fifth','lstm_fusion_v1','equal4','equal5_lstm'),
 ('lstm_half','lstm_fusion_v1','equal4','half_lstm_equal4'),
 ('history_conditioning','hurdle_three_expert_v1','generic3','conditional3')]
pins={};cache={};replays=[]
def frame(p):
    pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return pd.read_csv(p)
def load(source,origin,arm):
    key=source,origin,arm
    if key in cache:return cache[key]
    base=R/source/'gate_scoring_v1';f=frame(base/'main'/f'{origin}_{arm}_groups.csv')
    assert not f.duplicated(['building_id','meter','site_id']).any()
    assert (f.n>0).all() and (f.sse>=0).all() and np.isfinite(f.sse).all()
    ref=frame(base/'per_origin.csv');ref=ref[(ref.dataset=='main')&(ref.origin==origin)&(ref.arm==arm)]
    assert len(ref)==1;ref=ref.iloc[0]
    score=np.sqrt(f.sse.sum()/f.n.sum());macro=np.sqrt(f.sse/f.n).mean()
    assert f.n.sum()==ref.rows
    np.testing.assert_allclose([score,macro,f.sse.sum()],[ref.rmsle,ref.macro_stream_rmsle,ref.sse],rtol=1e-11,atol=1e-10)
    replays.append(dict(source=source,origin=origin,arm=arm,rows=int(f.n.sum()),rmsle=score,macro_stream_rmsle=macro))
    cache[key]=f.sort_values(['building_id','meter','site_id']).reset_index(drop=True);return cache[key]
site_rows=[];omissions=[];summaries=[]
for name,source,base,candidate in CONTRASTS:
    all_base=[];all_candidate=[];macro_base=[];macro_candidate=[];total_mse_gain=[]
    for origin in ORIGINS:
        a=load(source,origin,base);b=load(source,origin,candidate)
        pd.testing.assert_frame_equal(a[['building_id','meter','site_id','n']],b[['building_id','meter','site_id','n']])
        assert a.site_id.nunique()==16
        n=a.n.sum();sa=a.sse.sum();sb=b.sse.sum()
        all_base.append(np.sqrt(sa/n));all_candidate.append(np.sqrt(sb/n))
        macro_base.append(np.sqrt(a.sse/a.n).mean());macro_candidate.append(np.sqrt(b.sse/b.n).mean())
        total_mse_gain.append((sa-sb)/n)
        for site in sorted(a.site_id.unique()):
            aa=a[a.site_id==site];bb=b[b.site_id==site];ns=aa.n.sum();asq=aa.sse.sum();bsq=bb.sse.sum()
            site_rows.append(dict(contrast=name,origin=origin,site_id=int(site),rows=int(ns),
              streams=len(aa),baseline_rmsle=np.sqrt(asq/ns),candidate_rmsle=np.sqrt(bsq/ns),
              gain_pct=100*(1-np.sqrt(bsq/asq)),mse_gain_contribution=(asq-bsq)/n))
            omissions.append(dict(contrast=name,origin=origin,removed_site=int(site),remaining_rows=int(n-ns),
              baseline_rmsle=np.sqrt((sa-asq)/(n-ns)),candidate_rmsle=np.sqrt((sb-bsq)/(n-ns))))
    summary=dict(contrast=name,source=source,baseline=base,candidate=candidate,
      mean_origin_baseline_rmsle=np.mean(all_base),mean_origin_candidate_rmsle=np.mean(all_candidate),
      primary_gain_pct=100*(1-np.mean(all_candidate)/np.mean(all_base)),
      macro_stream_gain_pct=100*(1-np.mean(macro_candidate)/np.mean(macro_base)),
      mean_origin_mse_gain=np.mean(total_mse_gain))
    summaries.append(summary)
s=pd.DataFrame(site_rows);o=pd.DataFrame(omissions)
site=s.groupby(['contrast','site_id'],as_index=False).agg(baseline_rmsle=('baseline_rmsle','mean'),candidate_rmsle=('candidate_rmsle','mean'),mse_gain_contribution=('mse_gain_contribution','mean'),origins_improved=('gain_pct',lambda x:int((x>0).sum())))
site['gain_pct']=100*(1-site.candidate_rmsle/site.baseline_rmsle)
omit=o.groupby(['contrast','removed_site'],as_index=False)[['baseline_rmsle','candidate_rmsle']].mean()
omit['gain_pct']=100*(1-omit.candidate_rmsle/omit.baseline_rmsle)
for summary in summaries:
    t=site[site.contrast==summary['contrast']];z=omit[omit.contrast==summary['contrast']]
    np.testing.assert_allclose(t.mse_gain_contribution.sum(),summary['mean_origin_mse_gain'],rtol=1e-10,atol=1e-12)
    summary.update(sites_improved=int((t.gain_pct>0).sum()),sites_total=len(t),site_origin_cells_improved=int((s[s.contrast==summary['contrast']].gain_pct>0).sum()),
      omission_gain_min_pct=float(z.gain_pct.min()),omission_gain_max_pct=float(z.gain_pct.max()),
      worst_removed_site=int(z.loc[z.gain_pct.idxmin(),'removed_site']),
      equal_site_rmsle_gain_pct=float(100*(1-t.candidate_rmsle.mean()/t.baseline_rmsle.mean())))
assert len(replays)==18 and len(s)==192 and len(o)==192 and len(site)==64 and len(omit)==64
outputs={'aggregate_replay.csv':pd.DataFrame(replays),'site_origin_scores.csv':s,'site_mean_scores.csv':site,
 'site_omission_by_origin.csv':o,'site_omission_summary.csv':omit,'contrast_summary.csv':pd.DataFrame(summaries)}
for name,f in outputs.items():f.to_csv(H/name,index=False,encoding='utf-8-sig')
v=dict(status='PASS18_AGGREGATE_REPLAYS_192_SITE_CELLS_64_OMISSION_CONTRASTS',source_pins=pins,
 output_pins={str(H/name):hashlib.sha256((H/name).read_bytes()).hexdigest() for name in outputs},
 summaries=summaries,new_model_fits=0,new_target_reads=False,new_prediction_payload_reads=False,
 primary_metric_unchanged=True,independent_test=False,
 limitations=['Removing a site from saved scores is influence analysis, not held-out-site cross-validation; models were not refitted.',
 'Equal-site and equal-stream diagnostics are secondary and do not replace mean-origin pooled RMSLE.',
 'No new confidence interval, multiplicity correction or causal mechanism is inferred.',
 'MSE contribution sums obey a loss identity and are not additive RMSLE improvements.',
 'Only the three ASHRAE development origins are included; CU-BEMS has one physical building.'])
(H/'validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
lines=['ASHRAE 場址敏感度分析','', '僅重算既有群組誤差，不重新讀取標籤、不重新訓練，也不變更主指標。']
for x in summaries:
    lines.append(f"{x['contrast']}：主指標改善 {x['primary_gain_pct']:+.4f}%；16場址中{x['sites_improved']}個改善；48個場址×起點中{x['site_origin_cells_improved']}個改善。移除單一場址後改善範圍 {x['omission_gain_min_pct']:+.4f}% 至 {x['omission_gain_max_pct']:+.4f}%；最弱結果出現在移除場址{x['worst_removed_site']}。等權場址診斷 {x['equal_site_rmsle_gain_pct']:+.4f}%；等權序列診斷 {x['macro_stream_gain_pct']:+.4f}%。")
lines+=['','此處是已訓練模型的場址影響分析，不能稱為留一場址交叉驗證或未見場址泛化。次要指標不替代主指標；沒有新信賴區間。']
(H/'場址穩定性分析.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
print(json.dumps(summaries,ensure_ascii=False,indent=2))
