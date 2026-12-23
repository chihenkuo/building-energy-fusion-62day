"""Compare completed paired training records, never predictions or evaluation targets."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,csv,statistics,math
TS=Path(__file__).resolve().parent
NATIVE=TS/'timexl_numeric_v1';FLOOR=TS/'timexl_numeric_floor_v1'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
OUT=TS/'timexl_paired_training_audits'/stamp
OUT.mkdir(parents=True,exist_ok=False)
pins={};rows=[]
for fp in sorted((FLOOR/'runs/run_v1').glob('*/*/result.json')):
    rel=fp.relative_to(FLOOR/'runs/run_v1');np=NATIVE/'runs/run_v1'/rel
    if not np.exists():continue
    pair={}
    for condition,p in [('native',np),('floor01',fp)]:
        receipt=read(p);pins[str(p)]=sha(p)
        assert receipt['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING'
        assert not receipt['outer_target_values_read'] and not receipt['final_test_read']
        d=receipt['details']
        assert d['checkpoint_reload_prediction_verified']
        if condition=='floor01':assert d['target_scale_floor']==.1 and d['target_floor_applied_on_reload']
        else:assert 'target_scale_floor' not in d
        sp=p.parent/'selected_steps.json';cp=p.parent/'selection_curve.jsonl'
        for q in [sp,cp]:
            pins[str(q)]=sha(q);assert receipt['artifact_pins'][str(q)]==pins[str(q)]
        selected=read(sp);curve=[json.loads(x) for x in cp.read_text(encoding='utf-8').splitlines() if x.strip()]
        vals=[x for x in curve if x['phase']=='validation' and 'ptl/val_loss' in x]
        assert vals and all(math.isfinite(x['ptl/val_loss']) for x in vals)
        best=min(vals,key=lambda x:x['ptl/val_loss'])
        assert best['step']==selected['steps']==d['selected_steps']
        assert best['ptl/val_loss']==selected['best_validation_loss']
        epochs=[x['train_loss_epoch'] for x in curve if 'train_loss_epoch' in x]
        assert epochs and all(math.isfinite(x) for x in epochs)
        pair[condition]=dict(receipt=receipt,best=best['ptl/val_loss'],selected=selected['steps'],cap=selected['budget_cap_binding'],maximum_epoch_loss=max(epochs))
    a,b=pair['native'],pair['floor01']
    for key in ['family','origin','meter']:assert a['receipt'][key]==b['receipt'][key]
    assert a['receipt']['details']['parameter_count']==b['receipt']['details']['parameter_count']
    rows.append(dict(dataset=rel.parts[0],origin=a['receipt']['origin'][:10],family=a['receipt']['family'],meter=a['receipt']['meter'],
        native_selected_steps=a['selected'],floor_selected_steps=b['selected'],native_cap=a['cap'],floor_cap=b['cap'],
        native_prior_validation_loss=a['best'],floor_prior_validation_loss=b['best'],
        prior_validation_relative_gain_pct=100*(1-b['best']/a['best']),
        native_maximum_logged_epoch_loss=a['maximum_epoch_loss'],floor_maximum_logged_epoch_loss=b['maximum_epoch_loss']))
assert rows
with (OUT/'paired_training_records.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
families={}
for family in sorted({x['family'] for x in rows}):
    q=[x for x in rows if x['family']==family]
    families[family]=dict(paired_jobs=len(q),floor_lower_prior_validation=sum(x['prior_validation_relative_gain_pct']>0 for x in q),
        median_prior_validation_relative_gain_pct=statistics.median(x['prior_validation_relative_gain_pct'] for x in q),
        native_maximum_logged_epoch_loss=max(x['native_maximum_logged_epoch_loss'] for x in q),
        floor_maximum_logged_epoch_loss=max(x['floor_maximum_logged_epoch_loss'] for x in q),
        native_at_cap=sum(x['native_cap'] for x in q),floor_at_cap=sum(x['floor_cap'] for x in q))
report=dict(status='PASS_PAIRED_COMPLETED_TRAINING_RECEIPTS_AND_CURVES',snapshot_utc=stamp,paired_jobs=len(rows),planned_pairs=48,
    families=families,source_pins=pins,script_sha256=sha(Path(__file__)),project_target_arrays_read=False,predictions_read=False,new_fits=0,
    limitations=['Sequential partial sample; not representative of all study cells.',
        'Prior validation is used for step selection, not an independent outer evaluation.',
        'Normalized training losses change units and relative window weighting with scale conditioning; reductions do not imply forecast gains.',
        'No final test, model promotion, convergence or novelty claim.'])
(OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
text=['原生標準化與尺度下限：已完成工作的訓練紀錄配對檢查',f'UTC快照：{stamp}',f'已完成配對：{len(rows)}/48；未讀取預測檔或目標陣列。','']
for family,v in families.items():
    text += [f'{family}：{v["paired_jobs"]}組；尺度下限的歷史選模損失較低 {v["floor_lower_prior_validation"]}組。',
        f'歷史選模損失相對改善中位數：{v["median_prior_validation_relative_gain_pct"]:+.4f}%。',
        f'達到200步上限：原生 {v["native_at_cap"]}；尺度下限 {v["floor_at_cap"]}。',
        f'紀錄中最大的 epoch 訓練損失：原生 {v["native_maximum_logged_epoch_loss"]:.6g}；尺度下限 {v["floor_maximum_logged_epoch_loss"]:.6g}。','']
text+=['這是依序完成的局部樣本，不能代表全部資料與起點。',
    '歷史驗證區段參與選步數，不是獨立外部評分；不能據此宣稱泛化改善。',
    '尺度下限改變正規化單位及視窗損失權重，訓練損失下降不等同預測誤差下降。',
    '保留原先完整48工作評分及800步配對消融，尚未升格主要模型或認定收斂。']
(OUT/'訓練紀錄配對診斷.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
print(json.dumps(dict(output=str(OUT),paired_jobs=len(rows),families=families),ensure_ascii=False))
