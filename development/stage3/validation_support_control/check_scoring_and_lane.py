"""Hand-calculated population, scoring, complete-roster and lane checks."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import score_control as score
import run_control as runner


def run(output):
    checks = {}
    m = score.metric
    meta = pd.DataFrame({'original_row_id':range(6),'building_id':[0,0,1099,105,105,105],
        'meter':[0,0,0,1,2,3],'site_id':[0,0,13,1,1,1],
        'timestamp':pd.to_datetime(['2016-06-01','2016-06-01 01:00','2016-06-01',
                                     '2016-06-01','2016-06-01','2016-06-01'],format='mixed')})[m.META]
    original = np.arange(1,7,dtype='float64')
    new = meta.iloc[[2,0,1]].copy(); new['prediction_log'] = np.zeros(3,dtype='float32')
    replaced = score.replace_electricity(meta,original,new)
    np.testing.assert_array_equal(replaced,[0,0,0,4,5,6])
    np.testing.assert_array_equal(original,np.arange(1,7))
    checks['shuffled_ID_alignment_electricity_only_and_input_unchanged'] = True
    raw = np.zeros(6,dtype='float32'); y,y64 = m.log_targets(raw)
    result,groups = m.error_metrics(meta,y,replaced,y64)
    assert result['rows'] == 6 and result['squared_log_error_sum'] == 77
    assert np.isclose(result['rmsle'],np.sqrt(77/6))
    assert result['macro_building_meter_rmsle'] == 3
    assert result['per_meter_rmsle'] == {'0':0.,'1':4.,'2':5.,'3':6.}
    checks['hand_calculated_pooled_macro_and_meter_errors'] = True
    inner = meta.iloc[[3,4,5]].copy(); inner['timestamp'] = pd.Timestamp('2016-04-01')
    full = pd.concat([inner,meta.iloc[[0]]],ignore_index=True); full['timestamp'] = pd.Timestamp('2016-05-25')
    rows = score.strata(meta,raw,y,{'new':replaced},inner,full,'2016-06-01')
    indexed = {x['stratum']:x for x in rows}
    assert indexed['all']['rows'] == indexed['zero']['rows'] == 6
    assert indexed['positive']['rows'] == 0 and indexed['positive']['rmsle'] is None
    assert indexed['electricity_site0']['rows'] == 2
    assert indexed['electricity_unseen_inner']['rows'] == 3
    assert indexed['electricity_unseen_full_refit']['rows'] == 1
    assert sum(indexed[f'meter_{i}']['sse'] for i in range(4)) == indexed['all']['sse']
    checks['cold_pairs_site0_zeros_retained_and_meter_SSE_conserved'] = True
    def reject(name,fn):
        try: fn()
        except (ValueError,KeyError): checks[name] = True
        else: raise AssertionError('Expected rejection: '+name)
    reject('dropped_cold_electricity_row_rejected',lambda:score.replace_electricity(meta,original,new.iloc[1:]))
    duplicate = new.copy(); duplicate.loc[duplicate.index[0],'original_row_id'] = 0
    reject('duplicate_prediction_ID_rejected',lambda:score.replace_electricity(meta,original,duplicate))
    wrong = new.copy(); wrong.loc[wrong.index[0],'site_id'] = 0
    reject('mismatched_prediction_metadata_rejected',lambda:score.replace_electricity(meta,original,wrong))
    c = {'status':'COMPLETE_VALIDATION_SUPPORT_PREDICTIONS_PENDING_INDEPENDENT_SCORING','real_model_fits':24,
         'source_unchanged':True,'outer_targets_read':False,'final_test_accessed':False,
         'origins':list(m.ORIGINS),'arms':list(score.ARMS),'families':list(score.FAMILIES),
         'fits':[dict(zip(('origin','arm','family','phase'),x)) for x in itertools.product(m.ORIGINS,score.ARMS,score.FAMILIES,('round_selector','full_refit'))],
         'predictions':[dict(zip(('origin','arm','family'),x)) for x in itertools.product(m.ORIGINS,score.ARMS,score.FAMILIES)],
         'selections':[dict(zip(('origin','arm','family'),x)) for x in itertools.product(m.ORIGINS,score.ARMS,score.FAMILIES)],
         'prepared':[{'origin':o} for o in m.ORIGINS]}
    score.verify_completion(c); checks['complete_24_fit_12_prediction_roster_accepted'] = True
    broken = copy.deepcopy(c); broken['fits'].pop()
    reject('incomplete_fit_roster_rejected',lambda:score.verify_completion(broken))
    broken = copy.deepcopy(c); broken['predictions'][-1] = broken['predictions'][0]
    reject('duplicate_origin_prediction_roster_rejected',lambda:score.verify_completion(broken))
    broken = copy.deepcopy(c); broken['outer_targets_read'] = True
    reject('target_exposed_generation_receipt_rejected',lambda:score.verify_completion(broken))
    entries = [{'ProcessId':1,'ParentProcessId':0,'CommandLine':'pwsh run_control.py'},
               {'ProcessId':2,'ParentProcessId':1,'CommandLine':'python run_control.py'},
               {'ProcessId':3,'ParentProcessId':2,'CommandLine':'python run_control.py'},
               {'ProcessId':4,'ParentProcessId':0,'CommandLine':'python run_external.py'},
               {'ProcessId':5,'ParentProcessId':0,'CommandLine':'pwsh continue_controls.ps1'},
               {'ProcessId':6,'ParentProcessId':0,'CommandLine':'python unrelated_readonly.py'}]
    assert runner.busy_process_ids(entries,3) == [4,5]
    assert runner.busy_process_ids(entries[:3],3) == []
    checks['lane_excludes_only_self_ancestors_and_detects_reserved_workers'] = True
    reject('active_external_predecessor_refuses_actual_lane',runner.check_lane)
    # Equal-origin aggregation gives each origin one vote, irrespective of row count.
    origin_results = {}
    names = [*score.FAMILIES,m.ANCHOR,m.BLEND]
    names += [a+'__'+n for a in score.ARMS for n in (*score.FAMILIES,m.BLEND)]
    for i,o in enumerate(m.ORIGINS,1):
        origin_results[o] = {}
        for name in names:
            v = copy.deepcopy(result)
            factor = i*(.9 if '__' in name else 1)
            v.update(rows=i*100,rmsle=i*(.9 if '__' in name else 1),macro_building_meter_rmsle=factor,
                     per_meter_rmsle={str(j):factor for j in range(4)},rmsle_float64_log_target_sensitivity=factor)
            origin_results[o][name] = v
    summaries = {n:m.equal_origin_summary(origin_results,m.ORIGINS,n) for n in names}
    comp = score.comparisons(summaries,origin_results)
    assert len(comp) == 15 and np.isclose(summaries[m.BLEND]['equal_origin_rmsle'],2.)
    assert all(np.isclose(x['relative_equal_origin_rmsle_gain_pct'],0 if x['comparison'] == 'additional_seen_pair_policy' else 10) for x in comp)
    checks['three_origin_equal_weight_and_all_15_declared_comparisons'] = True
    report = {'status':'PASS_VALIDATION_SUPPORT_SCORING_AND_LANE_CHECKS','checks':checks,
              'real_model_fits':0,'project_target_values_decoded':0,
              'source_sha256':{str(p.resolve()):m.file_sha(p) for p in (Path(__file__),Path(score.__file__),Path(runner.__file__),Path(m.__file__))},
              'limits':['Synthetic arithmetic and guard checks; a real 24-fit output has not yet been produced or scored.']}
    with output.open('x',encoding='utf8') as f: json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    return {k:report[k] for k in ('status','checks','real_model_fits')}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output',required=True)
    print(json.dumps(run(Path(p.parse_args().output))))
