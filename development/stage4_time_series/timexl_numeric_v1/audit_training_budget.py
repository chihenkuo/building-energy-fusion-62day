"""Read completed receipts and training curves only; never access target arrays."""
from pathlib import Path
import csv, json, hashlib, math, statistics
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out=ROOT/'training_budget_audits'/stamp
out.mkdir(parents=True,exist_ok=False)
records=[]; pins={}
for path in sorted((ROOT/'runs/run_v1').glob('*/*/result.json')):
    r=read(path)
    if r['status']!='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING': continue
    job=path.parent
    curves={name:lines(job/name) for name in ['selection_curve.jsonl','refit_curve.jsonl']}
    selected=read(job/'selected_steps.json')
    for name in ['selection_curve.jsonl','refit_curve.jsonl','selected_steps.json']:
        p=job/name; digest=sha(p)
        assert r['artifact_pins'][str(p)]==digest, str(p)
        pins[str(p)]=digest
    pins[str(path)]=sha(path)
    valid=[x for x in curves['selection_curve.jsonl'] if x['phase']=='validation' and 'ptl/val_loss' in x]
    assert valid and all(valid[i]['step']<=valid[i+1]['step'] for i in range(len(valid)-1))
    all_values=[v for curve in curves.values() for x in curve for k,v in x.items() if k not in ['step','phase']]
    assert all(math.isfinite(v) for v in all_values)
    best=min(valid,key=lambda x:x['ptl/val_loss'])
    assert selected['steps']==best['step']==r['details']['selected_steps']
    assert selected['best_validation_loss']==best['ptl/val_loss']
    assert max(x['step'] for x in curves['refit_curve.jsonl'])==selected['steps']
    assert not r['outer_target_values_read'] and not r['final_test_read']
    last=valid[-1]; previous=valid[-2] if len(valid)>1 else last
    delta=100*(previous['ptl/val_loss']-last['ptl/val_loss'])/max(abs(previous['ptl/val_loss']),1e-12)
    step_losses=[x['train_loss_step'] for x in curves['selection_curve.jsonl'] if x['phase']=='train' and 'train_loss_step' in x]
    epoch_losses=[x['train_loss_epoch'] for x in curves['selection_curve.jsonl'] if 'train_loss_epoch' in x]
    ratio=max(epoch_losses)/max(statistics.median(step_losses),1e-12) if epoch_losses and step_losses else None
    records.append(dict(dataset=job.parent.name,origin=r['origin'][:10],family=r['family'],meter=r['meter'],
        selected_steps=selected['steps'],selection_final_step=selected['selection_final_step'],
        cap_binding=selected['budget_cap_binding'],validation_checkpoints=len(valid),
        first_validation_loss=valid[0]['ptl/val_loss'],best_validation_loss=best['ptl/val_loss'],
        final_interval_gain_pct=delta,final_interval_improving=delta>0,
        epoch_to_logged_step_median_ratio=ratio,selection_seconds=r['details']['selection_seconds'],
        refit_seconds=r['details']['refit_seconds'],reload_max_abs=r['details']['checkpoint_reload_max_abs_difference']))
assert records
with (out/'completed_jobs.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
families={}
for family in sorted({r['family'] for r in records}):
    group=[r for r in records if r['family']==family]
    families[family]=dict(completed_jobs=len(group),cap_binding=sum(r['cap_binding'] for r in group),
        cap_and_still_improving=sum(r['cap_binding'] and r['final_interval_improving'] for r in group),
        median_selected_steps=statistics.median(r['selected_steps'] for r in group),
        maximum_epoch_to_logged_step_ratio=max((r['epoch_to_logged_step_median_ratio'] or 0) for r in group))
report=dict(status='PASS_COMPLETED_RECEIPTS_AND_CURVES_MATCH_WITH_CONVERGENCE_LIMITATIONS',snapshot_utc=stamp,
    completed_jobs=len(records),planned_jobs=48,real_fits=2*len(records),families=families,
    diagnostic_only=True,outer_target_arrays_read=False,new_fits=0,predictions_modified=False,
    source_pins=pins,script_sha256=sha(Path(__file__)),
    interpretation=['Best step at the budget cap with a falling final interval does not establish convergence.',
        'Epoch versus periodically logged step losses aggregate different batches; a large ratio is a diagnostic flag, not proof of a numerical bug.',
        'Incomplete sequential jobs are not representative of all datasets, origins or meters.',
        'A future convergence sensitivity study must extend both matched architectures using preceding-horizon validation, not select budgets from outer accuracy.',
        'This audit changes neither the frozen 200-step comparison nor its release.'])
(out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
text=['TimeXL 數值改作：訓練預算檢查',f'快照 UTC：{stamp}',f'僅檢查已完成 {len(records)}/48 工作；共 {2*len(records)} 次 selector/refit 訓練。','']
for family,s in families.items():
    text.append(f"{family}：完成 {s['completed_jobs']}；最佳步數到達 200 步上限 {s['cap_binding']}；其中最後區間仍改善 {s['cap_and_still_improving']}。")
text += ['', '曲線與選定步數均與已保存的結果相符；所有記錄的損失為有限值。',
    '這只能證明目前預算下的訓練與保存一致，不能證明模型已收斂。',
    '部分 epoch 損失遠大於每 25 步抽樣記錄的 batch 損失，需要另行定位；不同聚合範圍不能直接當成程式錯誤。',
    '後續若做收斂敏感度實驗，必須同時延長原型模型與配對 CNN，仍以預測起點之前的驗證區段選步數。',
    '目前不修改既定實驗，不讀取外部評分標籤或封存測試資料，也不據此聲稱哪個模型預測較佳。']
(out/'訓練預算檢查.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
print(json.dumps({'output':str(out), 'completed_jobs':len(records), 'families':families},ensure_ascii=False))
