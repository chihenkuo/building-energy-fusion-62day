"""Independent arithmetic/roster review of completed reports; no labels or fits."""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import csv
import json
import hashlib
import math
from datetime import datetime

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def csv_rows(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(a,b)

def main():
    validation=OUT/'validation.json'
    v=json.loads(validation.read_text(encoding='utf-8'))
    assert v['status']=='PASS35_SCORE_CELLS_16_PAIRED_CONTRASTS_96_JOB_COSTS'
    pins={**v['source_pins'],**v['output_pins']}
    for name,digest in pins.items():
        assert sha(Path(name))==digest,name
    rows=csv_rows('per_origin.csv')
    aggregates=csv_rows('comparison.csv')
    contrasts=csv_rows('checked16_contrasts.csv')
    costs=csv_rows('training_costs.csv')
    expected_origins={'main':{'2016-06-01','2016-07-01','2016-08-01'},
                      'external':{'2019-01-01','2019-04-01','2019-07-01','2019-10-01'}}
    arms={'reference','TimeXLNumAdapt_200','MatchedConvReg_200','TimeXLNumAdapt_800','MatchedConvReg_800'}
    expected={(d,o,a) for d,origins in expected_origins.items() for o in origins for a in arms}
    assert len(rows)==35 and {(r['dataset'],r['origin'],r['arm']) for r in rows}==expected
    groups=defaultdict(list)
    origin_groups=defaultdict(list)
    for r in rows:
        groups[r['dataset'],r['arm']].append(r)
        origin_groups[r['dataset'],r['origin']].append(r)
    for values in origin_groups.values():
        assert len({r['rows'] for r in values})==1
    lookup={}
    for r in aggregates:
        key=r['dataset'],r['arm']
        lookup[key]=float(r['rmsle'])
        for field in ('rmsle','macro_stream_rmsle'):
            close(float(r[field]),mean(float(x[field]) for x in groups[key]))
    assert len(lookup)==10
    assert len(contrasts)==16 and len({(r['dataset'],r['candidate'],r['reference']) for r in contrasts})==16
    for r in contrasts:
        ds=r['dataset'];a=r['candidate'];b=r['reference']
        close(float(r['gain_pct']),100*(1-lookup[ds,a]/lookup[ds,b]))
        assert math.isfinite(float(r['lower95'])) and math.isfinite(float(r['upper95']))
        assert float(r['lower95'])<=float(r['upper95'])
    expected_cost={(d,o,a,str(m)) for d,origins in expected_origins.items() for o in origins
                   for a in arms-{'reference'} for m in range(4 if d=='main' else 3)}
    assert len(costs)==96 and {(r['dataset'],r['origin'],r['arm'],r['meter']) for r in costs}==expected_cost
    cap_counts=Counter()
    for r in costs:
        budget=int(r['arm'].rsplit('_',1)[1]);selected=int(r['selected_steps'])
        assert 0<selected<=budget
        assert (r['budget_cap_binding']=='True')==(selected==budget)
        assert float(r['reload_max_abs'])==0
        for field in ('selection_seconds','refit_seconds','prediction_seconds'):
            assert float(r[field])>=0
        if selected==budget:cap_counts[r['arm']]+=1
    origin_effects=[]
    for (ds,origin),values in origin_groups.items():
        p={r['arm']:float(r['rmsle']) for r in values}
        origin_effects.append(dict(dataset=ds,origin=origin,
            prototype800_vs_cnn800_gain_pct=100*(1-p['TimeXLNumAdapt_800']/p['MatchedConvReg_800'])))
    result=dict(status='PASS_COMPLETED_REPORT_PINS_ROSTERS_AND_INDEPENDENT_ARITHMETIC',
        checked_at=datetime.now().astimezone().isoformat(), verified_source_and_output_pins=len(pins),
        per_origin_scores=35,aggregate_scores=10,paired_contrasts=16,training_jobs=96,
        training_fits_in_both_budgets=192,cap_binding_by_arm=dict(cap_counts),
        prototype800_vs_cnn800_by_origin=origin_effects,
        decision='Do not promote this numerical prototype module or expand its budget search for the current paper.',
        rationale='At matched800 budgets the prototype has higher equal-origin RMSLE than the paired CNN in both datasets. Longer training benefits CU-BEMS in both architectures, so that gain does not establish a prototype contribution.',
        inputs={str(p):sha(p) for p in [validation,Path(__file__)]},
        final_test_read=False,new_fits=0,bootstrap_intervals_recomputed=False,
        limitations=['Exploratory development comparisons and one training seed; no full TimeXL reproduction.',
                     'Report bootstrap intervals were checked for identity/arithmetic linkage, not independently rerun here.',
                     'No claim of architecture-wide superiority, convergence, or fair weather-matched comparison to LGB.'])
    with (ROOT/'completed_report_verification.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
