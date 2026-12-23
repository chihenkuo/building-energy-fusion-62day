"""Read-only snapshot audit of terminal foundation jobs; no target or prediction payload decode."""
from pathlib import Path
from datetime import datetime,timedelta
import json,hashlib
import pyarrow.parquet as pq
H=Path(__file__).resolve().parent;F=H.parent/'learned_hybrid_v1'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def key(j):return j['dataset'],j['outer_origin'],j['offset_days'],j['family'],j['meter']
release=read(F/'foundation_release_v1.json')
jobs={key(j):j for j in release['jobs']};assert len(jobs)==96
events=[json.loads(s) for s in (H/'events.jsonl').read_text(encoding='utf8').splitlines()]
terminal=[e for e in events if e['state']=='INNER_FORECAST_TERMINAL']
assert len({key(e) for e in terminal})==len(terminal)
records=[];source_pins={str(F/'foundation_release_v1.json'):sha(F/'foundation_release_v1.json')}
for e in terminal:
    j=jobs[key(e)];out=F/'foundation_runs'/f"{j['dataset']}_{j['outer_origin']}_prior{j['offset_days']}d_{j['family']}_meter{j['meter']}"
    rp=out/'result.json';op=out/'result_worker_original.json';r=read(rp);original=read(op)
    assert r['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING'
    assert r['outer_target_values_read'] is False and r['outer_targets_read'] is False and r['final_test_read'] is False
    assert r['original_worker_receipt_sha256']==sha(op)
    assert all(r[k]==v for k,v in original.items())
    assert r['family']==j['family'] and r['meter']==j['meter'] and r['origin'][:10]==j['inner_origin']
    assert Path(r['panel_root']).resolve()==Path(j['panel']).resolve()
    manifest=read(Path(j['panel'])/'manifest.json')
    start=datetime.fromisoformat(r['origin']);end=start+timedelta(hours=1488);outer=datetime.fromisoformat(j['outer_origin'])
    assert end<=outer and manifest['horizon_hours']==1488 and manifest['context_hours']==672
    assert datetime.fromisoformat(manifest['calibration_end_exclusive'])==end
    assert manifest['outer_target_values_stored'] is False
    assert manifest['enclosing_outer_origin']==j['outer_origin']
    assert r['all_rows']==r['eligible_rows']+r['fallback_required_rows']
    assert r['details']['horizon_hours']==1488 and r['details']['fine_tuning'] is False
    footer_counts={}
    for file,expected in r['artifact_pins'].items():
        p=Path(file);assert p.resolve().parent==out.resolve()
        assert sha(p)==expected,p
        parquet=pq.ParquetFile(p);footer_counts[p.name]=parquet.metadata.num_rows
    assert footer_counts['predictions_with_fallback_required.parquet']==r['all_rows']
    assert footer_counts['full_eligible_horizons.parquet']==r['eligible_rows']
    assert r['prediction_sha256']==r['artifact_pins'][str(out.resolve()/'predictions_with_fallback_required.parquet')]
    source_pins[str(rp)]=sha(rp)
    records.append(dict(**{k:j[k] for k in ['dataset','outer_origin','offset_days','inner_origin','family','meter']},
      all_rows=r['all_rows'],eligible_rows=r['eligible_rows'],fallback_required_rows=r['fallback_required_rows'],
      historical_forecast_end_exclusive=end.isoformat(),outer_gap_hours=(outer-end).total_seconds()/3600,
      original_receipt_preserved=True,prediction_hashes_verified=True,parquet_footer_counts_verified=True))
# Both families must use identical row counts within every complete meter/panel pair.
paired=0
for row in records:
    if row['family']!='Chronos2':continue
    matches=[x for x in records if x['family']=='TimesFM3' and all(x[k]==row[k] for k in ['dataset','outer_origin','offset_days','meter'])]
    if matches:
        assert len(matches)==1
        for k in ['all_rows','eligible_rows','fallback_required_rows']:assert row[k]==matches[0][k]
        paired+=1
stamp=datetime.now().strftime('%Y%m%d_%H%M%S');dest=H/f'receipt_audit_{stamp}.json'
result=dict(status='PASS_COMPLETED_SUBSET_ONLY',created_at=datetime.now().astimezone().isoformat(),
  completed_jobs_checked=len(records),planned_jobs=96,matched_family_pairs=paired,source_pins=source_pins,records=records,
  prediction_payload_decoded=False,target_payload_decoded=False,new_model_fits=0,
  all96_complete=len(records)==96,gate_readiness_certified=False,accuracy_evaluated=False,
  limitations=['Checks receipt consistency, raw artifact hashes and Parquet footer counts only.',
  'No prediction-value, target-value or accuracy replay; completion of a subset does not release downstream gates.'])
dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k not in ['source_pins','records']},ensure_ascii=False));print(dest)
