"""Audit saved development summaries only; never open prediction or target arrays."""
from pathlib import Path
import csv, json, hashlib, statistics, math
H=Path(__file__).resolve().parent; R=H.parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins={}
def source(rel,kind='json'):
    p=R/rel; pins[str(p)]=sha(p)
    if kind=='csv':
        with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    return read(p)
snapshot='two_dataset_comparisons_v1/20261009_225342/'
summary=source(snapshot+'summary.json')
for p,h in summary['source_pins'].items():assert sha(Path(p))==h,p
native=source(snapshot+'comparison.csv','csv')
main=source('three_origin_comparisons_v1/20261009_222634/per_origin_metrics.csv','csv')
ext=source('external_v1/scoring_v1/per_origin_metrics.json')
blend=source('fixed_history_blends_v1/external_scoring_v1/per_origin_metrics.json')
mapped={'LGB127':'reference','weekly_mean28d':'weekly_mean28d','LGB127_weekly_half':'half_weekly_mean28d'}
originrows=[]
for row in native:
    method=row['method']; mr=[v for v in main if v['method']==method]
    er=blend[mapped[method]] if method in mapped else ext[method]
    assert len(mr)==3 and len(er)==4
    assert math.isclose(statistics.mean(float(v['rmsle']) for v in mr),float(row['main_rmsle']),abs_tol=1e-12)
    assert math.isclose(statistics.mean(v['rmsle_kw'] for v in er),float(row['external_rmsle']),abs_tol=1e-12)
    for ds,rr,key,nkey in [('ASHRAE',mr,'rmsle','rows'),('CU-BEMS',er,'rmsle_kw','n')]:
        for v in rr:originrows.append(dict(dataset=ds,origin=v['origin'],method=method,rows=int(v[nkey]),rmsle=float(v[key])))
for ds in ['ASHRAE','CU-BEMS']:
    for origin in {r['origin'] for r in originrows if r['dataset']==ds}:
        rr=[r for r in originrows if r['dataset']==ds and r['origin']==origin]
        assert len(rr)==11 and len({r['rows'] for r in rr})==1
conditioning=source('conditioning_complete_v1/results/equal_origin_comparison.csv','csv')
co=source('conditioning_complete_v1/results/per_origin.csv','csv')
complete=source('conditioning_complete_v1/results/completion.json')
assert complete['status'].startswith('PASS72')
for r in conditioning:
    rr=[x for x in co if x['family']==r['family'] and x['arm']==r['arm']]
    assert len(rr)==3
    assert math.isclose(statistics.mean(float(x['rmsle']) for x in rr),float(r['rmsle']),abs_tol=1e-12)
    if r['arm']=='native':
        assert math.isclose(float(r['rmsle']),float(next(x for x in native if x['method']==r['family'])['main_rmsle']),abs_tol=1e-12)
costrows=[]
for ds,rel in [('ASHRAE','three_origin_comparisons_v1/20261009_222634/compute_and_selection.csv'),('CU-BEMS',snapshot+'external_compute.csv')]:
    rows=source(rel,'csv')
    for family in ['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']:
        rr=[r for r in rows if r['family']==family]; steps=[int(float(r['selected_steps'])) for r in rr]
        assert len(rr)==12 and all(0<s<=200 for s in steps)
        costrows.append(dict(dataset=ds,family=family,jobs=len(rr),selected_200=sum(s==200 for s in steps),min_selected_steps=min(steps),max_selected_steps=max(steps)))
def writecsv(name,rows):
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
bench=[dict(method=r['method'],ASHRAE_RMSLE=float(r['main_rmsle']),CU_BEMS_RMSLE=float(r['external_rmsle'])) for r in native]
writecsv('native_benchmarks.csv',bench);writecsv('per_origin_replay.csv',originrows)
writecsv('conditioning_controls.csv',conditioning);writecsv('training_budget_counts.csv',costrows)
report={'status':'PASS77_NATIVE_ORIGIN_SCORES_72_CONDITIONING_SCORES_144_NEURAL_SELECTION_RECEIPTS',
 'native_benchmarks':bench,'conditioning_controls':conditioning,'training_budget_counts':costrows,
 'source_pins':pins,'inherited_summary_pins_verified':len(summary['source_pins']),
 'native_origins':77,'conditioning_origins':72,'new_model_fits':0,'new_target_reads':False,
 'final_test_read':False,'primary_promoted':False,'SOTA_proven':False,
 'limitations':summary['limitations']+[
 'Conditioning variants are ASHRAE-only; native CU-BEMS values cannot be attributed to these modified models.',
 'A selected step of 200 is a budget-bound selection, not proof of convergence or nonconvergence.',
 'Source hashes and saved scores were verified; raw predictions and targets were not replayed.',
 'Earlier single-origin capacity searches used different early-stopping exposure and are not pooled with three-origin means.']}
report['output_pins']={str(H/n):sha(H/n) for n in ['native_benchmarks.csv','per_origin_replay.csv','conditioning_controls.csv','training_budget_counts.csv']}
(H/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:report[k] for k in ['status','inherited_summary_pins_verified','training_budget_counts']},indent=2))
