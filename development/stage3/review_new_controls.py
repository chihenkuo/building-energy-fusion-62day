"""Record completed weather control interpretation and a bounded history probe.

No real fitting, prediction generation, outer target reads or frozen edits.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k] = '1'
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,obj):
    with path.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)


def main():
    root = HERE/'aligned_current_weather_ablation/audit_v1'
    files = [root/n for n in ('audit.json','metrics.json','paired_comparisons.json','signed_sse_path.json')]
    before = {str(p):sha(p) for p in files}
    audit,metrics,paired,paths = map(read,files)
    assert audit['status'] == 'PASS_COMPLETED_FIXED_ALIGNED37_OUTPUT_AUDIT' and audit['rows'] == 3460272
    assert len(audit['model_checks']) == 4 and all(x['save_best_no_patience_tail'] for x in audit['model_checks'])
    for c in paired:
        a,b = metrics[c['candidate']]['full'],metrics[c['reference']]['full']
        np.testing.assert_allclose(c['relative_rmsle_improvement_pct'],100*(1-a['rmsle']/b['rmsle']),atol=1e-12)
        np.testing.assert_allclose(c['macro_relative_improvement_pct'],100*(1-a['macro_building_meter_rmsle']/b['macro_building_meter_rmsle']),atol=1e-12)
        assert all(c[t]['relative_improvement_pct_95_interval'][0] < 0 < c[t]['relative_improvement_pct_95_interval'][1]
                   for t in ('building_bootstrap','site_bootstrap'))
    for row in paths.values():
        np.testing.assert_allclose(row['alignment_path_sse_reduction']+row['context_path_sse_reduction'],row['combined_sse_reduction'],atol=1e-8)
    assert paths['august']['alignment_path_sse_reduction'] < 0
    assert paths['meter_1']['context_path_sse_reduction'] < 0
    assert {str(p):sha(p) for p in files} == before
    dest = HERE/'completed_weather_control_review_v1'; dest.mkdir(exist_ok=False)
    dump(dest/'decision.json',{'status':'COMPLETED_WEATHER_CONTROL_REVIEWED_NOT_A_STANDALONE_CONTRIBUTION',
        'reviewed_at_utc':datetime.now(timezone.utc).isoformat(),'input_sha256':before,
        'review_script_sha256':sha(Path(__file__)),'comparisons':paired,
        'conclusions':[
            'Timestamp alignment alone improved pooled RMSLE by 0.0951%, but worsened macro building-meter RMSLE by 0.1344%.',
            'Adding trailing-weather context after alignment improved pooled RMSLE by 0.4305% and macro by 2.5175%.',
            'All three descriptive building/site bootstrap intervals include zero; repeatedly exposed development and reused early stopping limit interpretation.',
            'August worsened with alignment alone; meter 1 worsened along both path steps. No uniform across-season or across-meter claim.',
            'The 81.86% context share is only the signed SSE difference along this three-arm path. It is not causal attribution, and there is no native-context67 arm for factorial interaction.',
            'Retain the existing 67-feature comparator for comparability; do not present weather preprocessing alone as the proposed novel primary method.'],
        'final_test_accessed':False,'model_fits_in_review':0})

    source = HERE.parent/'experiments/run_screen.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    nodes = [x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in ('keys','Profile')]
    assert len(nodes) == 2
    namespace = {'np':np,'pd':pd}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
    data = pd.DataFrame({'building_id':[0,0,0],'meter':[0,0,0],
                         'timestamp':pd.to_datetime(['2016-01-04','2016-02-01','2016-03-07'])})
    base = np.array([1.,2.,3.]); altered = np.array([1.,2.,30.])
    before_profile = namespace['Profile'](data,base).training()
    after_profile = namespace['Profile'](data,altered).training()
    np.testing.assert_allclose(before_profile[0,1],2.5)
    np.testing.assert_allclose(after_profile[0,1],16.)
    np.testing.assert_array_equal(before_profile[2],after_profile[2])
    p = HERE/'history_representation_review_v1'; p.mkdir(exist_ok=False)
    dump(p/'bounded_probe.json',{'status':'CONFIRMED_LEAVE_MONTH_OUT_ENCODING_USES_LATER_TRAINING_MONTHS',
        'source':str(source),'source_sha256':sha(source),
        'extracted_definitions':{x.name:{'start_line':x.lineno,'end_line':x.end_lineno} for x in nodes},
        'probe':{'January_weekly_encoding_before':float(before_profile[0,1]),
                 'January_weekly_encoding_after_changing_March_training_target':float(after_profile[0,1]),
                 'March_own_month_encoding_unchanged':True},
        'interpretation':[
            'Leave-month-out encodings omit the entire row month but use other training months, including later ones.',
            'Those months are still earlier than the actual July forecast origin. This probe does NOT establish validation/test leakage.',
            'This differs from per-row forward-only encoding and from monthly pseudo-origin summaries. Neither failure automatically falsifies all cutoff-local seasonal models.',
            'This synthetic dependency probe does not establish the cause of the old performance degradation.',
            'The new separately frozen local ridge baseline estimates joint coefficients only from the 90 days before each forecast origin; no retrospective score repair is performed.'],
        'project_target_rows_read':0,'real_model_fits':0})
    print('PASS_COMPLETED_WEATHER_REVIEW_AND_BOUNDED_HISTORY_PROBE')


if __name__ == '__main__': main()
