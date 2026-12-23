from pathlib import Path
import json,csv,hashlib,math,datetime
from collections import defaultdict
H=Path(__file__).resolve().parent;TS=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
release=TS/'lstm_fusion_v1/release.json';r=read(release)
pins={str(release):sha(release),str(Path(__file__)):sha(Path(__file__))}
paths=[Path(p) for p in r['pins'] if p.endswith('result.json') and any(f in p for f in ['Chronos2','TimesFM3'])]
assert len(paths)==48
jobs=[]
for p in paths:
 assert sha(p)==r['pins'][str(p)],p
 pins[str(p)]=sha(p);a=read(p);v=a['details']
 assert a['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING'
 assert a['final_test_read'] is False and a['outer_target_values_read'] is False
 assert v['context_hours']==672 and v['horizon_hours']==1488 and v['fine_tuning'] is False
 assert a['all_rows']==a['eligible_rows']+a['fallback_required_rows']
 values=[float(a['wall_seconds']),float(v['load_seconds']),float(v['prediction_seconds'])]
 assert all(math.isfinite(x) and x>=0 for x in values)
 assert values[0]>=values[1]+values[2]
 jobs.append(dict(dataset='external' if 'external_v1' in p.parts else 'main',origin=a['origin'][:10],family=a['family'],meter=a['meter'],
  worker_wall_seconds=values[0],model_load_seconds=values[1],prediction_loop_seconds=values[2],other_worker_seconds=values[0]-values[1]-values[2],
  mapped_rows=a['all_rows'],mapped_eligible_rows=a['eligible_rows'],fallback_rows=a['fallback_required_rows'],gpu=a['gpu'],receipt=str(p)))
assert len({(a['dataset'],a['origin'],a['family'],a['meter']) for a in jobs})==48
groups=defaultdict(list)
for j in jobs:groups[j['dataset'],j['origin'],j['family']].append(j)
assert len(groups)==14
totals=[]
fields=['worker_wall_seconds','model_load_seconds','prediction_loop_seconds','other_worker_seconds','mapped_rows','mapped_eligible_rows','fallback_rows']
for (dataset,origin,family),js in sorted(groups.items()):
 assert len(js)==(4 if dataset=='main' else 3)
 totals.append(dict(dataset=dataset,origin=origin,family=family,jobs=len(js),**{k:sum(j[k] for j in js) for k in fields}))
for dataset in ['main','external']:
 for origin in sorted({j['origin'] for j in jobs if j['dataset']==dataset}):
  a=next(x for x in totals if (x['dataset'],x['origin'],x['family'])==(dataset,origin,'Chronos2'))
  b=next(x for x in totals if (x['dataset'],x['origin'],x['family'])==(dataset,origin,'TimesFM3'))
  assert all(a[k]==b[k] for k in ['mapped_rows','mapped_eligible_rows','fallback_rows'])
summary=[]
for dataset in ['main','external']:
 for family in ['Chronos2','TimesFM3']:
  a=[x for x in totals if x['dataset']==dataset and x['family']==family]
  summary.append(dict(dataset=dataset,family=family,origins=len(a),jobs=sum(x['jobs'] for x in a),
    total_worker_wall_minutes=sum(x['worker_wall_seconds'] for x in a)/60,
    mean_origin_worker_wall_minutes=sum(x['worker_wall_seconds'] for x in a)/len(a)/60,
    min_origin_worker_wall_minutes=min(x['worker_wall_seconds'] for x in a)/60,
    max_origin_worker_wall_minutes=max(x['worker_wall_seconds'] for x in a)/60,
    total_load_minutes=sum(x['model_load_seconds'] for x in a)/60,
    total_prediction_loop_minutes=sum(x['prediction_loop_seconds'] for x in a)/60))
scores={}
for p in [TS/'lstm_fusion_v1/gate_scoring_v1/comparison.csv',TS/'hurdle_three_expert_v1/gate_scoring_v1/comparison.csv']:
 pins[str(p)]=sha(p)
 with p.open(encoding='utf-8-sig',newline='') as f:
  for row in csv.DictReader(f):scores[row['dataset'],row['arm']]=float(row['rmsle'])
tradeoffs=[]
for dataset in ['main','external']:
 base=scores[dataset,'equal3_chronos'];candidate=scores[dataset,'equal4']
 cost=next(x for x in summary if x['dataset']==dataset and x['family']=='TimesFM3')
 tradeoffs.append(dict(dataset=dataset,reference='equal3_chronos',candidate='equal4',reference_rmsle=base,candidate_rmsle=candidate,
   relative_improvement_pct=100*(base-candidate)/base,additional_model_mean_origin_recorded_worker_minutes=cost['mean_origin_worker_wall_minutes'],
   interpretation='Descriptive addition of TimesFM3 to a fixed mean; no controlled timing benchmark or causal attribution.'))
limitations=[
 'Times are recorded completed worker runs on a shared RTX 3090 host, not repeated measurements under isolated conditions.',
 'Worker wall includes panel verification, model loading, inference, mapping and prediction-file writes up to receipt construction. Interpreter startup, controller polling, final receipt hashing, panel preparation, base-tree fitting, weekly prediction, scoring and fusion overhead are not fully included.',
 'prediction_loop_seconds includes context and covariate extraction, GPU calls, host transfer and construction of prediction frames; it is not pure GPU kernel time.',
 'Each meter job reloads its model. A persistent production service could have different load costs; no such service was benchmarked.',
 'Mapped rows are prediction mapping coverage, not a count of scored observed labels. Missing-label grids and fallback remain distinct.',
 'These are frozen pretrained-model inference costs with no fine-tuning; no training-energy, carbon-emission or total-system cost claim is supported.',
 'Accuracy values are adaptive development results. Adding TimesFM3 also changes fixed mixture weights; same-model-pool routing tests are separate.',
 'Historical calibration forecasts currently running are excluded. The cost of learning and deploying the final fusion is not yet established.'
]
out=dict(status='COMPLETE48_RECEIPT_COMPONENT_COST_REVIEW',created=datetime.datetime.now().astimezone().isoformat(),summary=summary,origin_totals=totals,jobs=jobs,tradeoffs=tradeoffs,limitations=limitations)
destination=H/'results.json';assert not destination.exists();destination.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['基礎模型推論成本與固定融合取捨','', '範圍：48份既有完成紀錄，主資料3個起點、CU-BEMS4個起點；沒有新增訓練或目標解碼。數字為共用RTX3090主機上的實測工作時間，不能當隔離硬體速度排名。','']
for x in summary:
 lines.append(f"{x['dataset']} / {x['family']}：每起點工作時間平均 {x['mean_origin_worker_wall_minutes']:.2f} 分鐘，範圍 {x['min_origin_worker_wall_minutes']:.2f}–{x['max_origin_worker_wall_minutes']:.2f}；{x['origins']} 起點合計 {x['total_worker_wall_minutes']:.2f} 分鐘。")
lines+=['','加入TimesFM3的固定融合比較：']
for x in tradeoffs:lines.append(f"{x['dataset']}：三專家 RMSLE {x['reference_rmsle']:.6f} → 四專家 {x['candidate_rmsle']:.6f}，相對改善 {x['relative_improvement_pct']:+.3f}%；TimesFM3 額外紀錄的模型工作時間每起點平均 {x['additional_model_mean_origin_recorded_worker_minutes']:.2f} 分鐘。")
lines+=['','判讀：額外模型的效益具有資料集差異；加入專家不能僅以模型名稱或多樣性辯護。這裡只量化該基礎模型工作，不是整套融合成本或最終方法的成本效益證明。','推論迴圈時間包含CPU資料處理、GPU預測、回傳及建立表格；模型每個meter工作重新載入。面板準備、樹模型、週期模型、融合權重訓練及完整部署開銷尚未納入。','未實測耗電量或碳排，不能從工作時間換算節能。仍在執行的歷史校準預測也未納入本表。']
txt=H/'基礎模型成本與融合取捨.txt';txt.write_text('\n'.join(lines),encoding='utf-8')
validation=dict(status='PASS48_PINNED_RECEIPTS_14_ORIGIN_TOTALS_7_MATCHED_COVERAGE_PAIRS',source_pins=pins,output_pins={str(x):sha(x) for x in [destination,txt]},new_fits=0,target_values_decoded=False,controlled_speed_benchmark=False,total_system_cost_established=False)
(H/'validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'summary':summary,'tradeoffs':tradeoffs},ensure_ascii=False))
