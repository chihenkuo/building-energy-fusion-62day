"""Reconcile reported cost against raw repetitions and original fit receipts."""
from pathlib import Path
import csv,hashlib,json,statistics,math
H=Path(__file__).resolve().parent;NF=H.parent
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def csvrows(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def same(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12),(a,b)
s=read(H/'summary.json')
assert s['status']=='PASS12_CHECKPOINT_PREDICTION_REPLAYS_108_TIMED_BATCHES'
for name,digest in s['pins'].items():assert sha(Path(name))==digest,name
raw=csvrows(H/'timing_repetitions.csv');cost=csvrows(H/'component_cost.csv');total=csvrows(H/'cost_accuracy.csv')
assert len(raw)==108 and len(cost)==12 and len(total)==3
assert len({(r['meter'],r['arm'],r['repeat']) for r in raw})==108
arms=['lgb_all','tabm_cpu','half_lgb_tabm']
for arm in arms:
    median_sum=0;fits=0;size=0;pre_size=0
    for meter in range(4):
        vals=[float(r['seconds']) for r in raw if r['arm']==arm and int(r['meter'])==meter]
        assert len(vals)==9 and all(math.isfinite(v) and v>0 for v in vals)
        median_sum+=statistics.median(vals)
        tree=NF/'cpu_recovery_v2/scaling'/f'lightgbm_n65536_meter{meter}'
        neural=NF/'tabm_hurdle_v1/runs'/f'meter{meter}'
        t=read(tree/'result.json');n=read(neural/'result.json')
        components=[]
        if arm!='tabm_cpu':components.append((t['details']['fit_and_validation_seconds'],(tree/'model.txt').stat().st_size))
        if arm!='lgb_all':components.append((n['details']['tabm_all']['fit_and_validation_seconds'],(neural/'tabm_all/model.pt').stat().st_size))
        cf=next(r for r in cost if r['arm']==arm and int(r['meter'])==meter)
        same(cf['component_fit_validation_seconds'],sum(x[0] for x in components))
        same(cf['model_artifact_bytes'],sum(x[1] for x in components))
        fits+=sum(x[0] for x in components);size+=sum(x[1] for x in components)
        pre_size+=(neural/'preprocessing.json').stat().st_size
    r=next(r for r in total if r['arm']==arm)
    same(r['sum_four_meter_median_seconds'],median_sum);same(r['component_fit_validation_seconds'],fits)
    same(r['model_artifact_bytes'],size);same(r['shared_preprocessor_bytes'],pre_size)
    old=next(x for x in csvrows(NF/'tabm_hurdle_review_v1/comparison.csv') if x['arm']==arm and x['stratum']=='all')
    same(r['rmsle'],old['rmsle'])
assert len(s['parity'])==12 and sum(p['rows'] for p in s['parity'])==24576
assert max(p['max_absolute_error'] for p in s['parity'])<1e-7
assert s['new_fits']==0 and not s['target_files_read']
result={'status':'PASS_INDEPENDENT_COST_RECONCILIATION','raw_timed_batches':108,'replayed_prediction_values':24576,
        'max_prediction_absolute_error':max(p['max_absolute_error'] for p in s['parity']),
        'cost_rows_reconciled_against_original_receipts':12,'accuracy_rows_reconciled':3,
        'scope':'Numerical/report QA; no new fits, targets, power measurement or dedicated-host timing.',
        'artifacts':{p.name:sha(p) for p in H.iterdir() if p.is_file() and p.name!='final_qa.json'}}
(H/'final_qa.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(result['status']);print('MAX_PREDICTION_ERROR',result['max_prediction_absolute_error'])
