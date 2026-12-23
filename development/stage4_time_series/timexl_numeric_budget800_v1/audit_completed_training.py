"""Read completed training receipts and learning curves, never forecast targets."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import json,hashlib,math
import pyarrow.parquet as pq
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
curve=lambda p:[json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
events=curve(H/'events.jsonl')
closed=[e for e in events if e['state']=='JOB_TERMINAL' and e['status']=='COMPLETE']
keys=[(e['dataset'],e['origin'],e['family'],e['meter']) for e in closed]
assert len(keys)==len(set(keys))
records=[];pins={str(Path(__file__)):sha(Path(__file__)),str(H/'release_v1.json'):sha(H/'release_v1.json')}
for e in closed:
    relative=Path('runs/run_v1')/e['dataset']/f"{e['origin']}_{e['family']}_meter{e['meter']}"
    new=H/relative;old=H.parent/'timexl_numeric_v1'/relative
    receipt=read(new/'result.json');prior=read(old/'result.json')
    selected=read(new/'selected_steps.json');old_selected=read(old/'selected_steps.json')
    assert receipt['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING'
    assert receipt['family']==e['family'] and receipt['meter']==e['meter'] and receipt['origin'][:10]==e['origin']
    assert receipt['outer_target_values_read'] is False and receipt['final_test_read'] is False
    details=receipt['details'];assert details['selector_budget_steps']==800
    assert details['checkpoint_reload_prediction_verified'] and details['checkpoint_reload_max_abs_difference']==0
    assert details['future_covariates']==[] and details['observed_future_target_feedback'] is False
    assert 'target_scale_floor' not in details
    for k in ['all_rows','eligible_rows','fallback_required_rows']:assert receipt[k]==prior[k]
    for name,expected in receipt['artifact_pins'].items():
        p=Path(name)
        if p.suffix=='.parquet':continue
        assert sha(p)==expected,p
        pins[str(p)]=expected
    counts={name:pq.ParquetFile(new/name).metadata.num_rows for name in ['predictions_with_fallback_required.parquet','full_eligible_horizons.parquet']}
    assert counts['predictions_with_fallback_required.parquet']==receipt['all_rows']
    assert counts['full_eligible_horizons.parquet']==details['forecast_series']*1488
    train=curve(new/'selection_curve.jsonl');previous=curve(old/'selection_curve.jsonl');refit=curve(new/'refit_curve.jsonl')
    val=[x for x in train if x['phase']=='validation' and 'ptl/val_loss' in x]
    assert val and all(math.isfinite(x['ptl/val_loss']) for x in val)
    best=min(val,key=lambda x:x['ptl/val_loss'])
    assert selected['steps']==best['step']==details['selected_steps']
    assert selected['best_validation_loss']==best['ptl/val_loss']
    assert max(x['step'] for x in refit)==selected['steps']
    assert max(x['step'] for x in train)==selected['selection_final_step']<=800
    assert bool(selected['budget_cap_binding'])==(selected['steps']==800)
    assert old_selected['steps']==200
    exact=previous==train[:len(previous)]
    records.append(dict(dataset=e['dataset'],origin=e['origin'],family=e['family'],meter=e['meter'],selected_steps=selected['steps'],selection_final_step=selected['selection_final_step'],budget_cap_binding=selected['budget_cap_binding'],original200_logged_prefix_exact=exact,historical_validation_loss200=old_selected['best_validation_loss'],historical_validation_loss800=selected['best_validation_loss'],checkpoint_reload_receipt_pass=True,parquet_footer_row_counts=counts))
    for p in [new/'result.json',old/'result.json',old/'selection_curve.jsonl',old/'selected_steps.json']:
        pins[str(p)]=sha(p)
summary=dict(status='PASS_COMPLETED_TRAINING_SUBSET_NO_OUTER_SCORING',created_at=datetime.now().astimezone().isoformat(),completed_jobs_checked=len(records),planned_jobs=48,selected_steps_counts=dict(sorted(Counter(r['selected_steps'] for r in records).items())),original200_logged_prefix_exact_jobs=sum(r['original200_logged_prefix_exact'] for r in records),selected_beyond200_jobs=sum(r['selected_steps']>200 for r in records),historical_validation_improved_jobs=sum(r['historical_validation_loss800']<r['historical_validation_loss200'] for r in records),new_checkpoint_reloads_performed=0,prediction_payloads_decoded=False,targets_decoded=False,convergence_proven=False,outer_accuracy_evaluated=False,primary_promoted=False,records=records,source_pins=pins,limitations=['Completed subset only; does not release aggregate scoring.','Checkpoint reload consistency is verified from hash-pinned receipts, not re-executed here.','Forecast Parquet footers only; forecast value hashes and row alignment are not revalidated in this audit.','Lower historical selection loss is not evidence of improved outer forecasting accuracy.'])
dest=H/f"completed_training_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
with dest.open('x',encoding='utf8') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in summary.items() if k not in ['records','source_pins']},ensure_ascii=False));print(dest)
