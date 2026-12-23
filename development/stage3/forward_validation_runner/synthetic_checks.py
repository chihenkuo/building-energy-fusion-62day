"""Synthetic contracts only; never call the real-data adapters or model libraries."""
from pathlib import Path
import os
import sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
import copy
import datetime
import importlib.util
import json
import numpy as np
import pandas as pd
import forward_core as c

HERE = Path(__file__).resolve().parent
STAGE3 = HERE.parent

def blob(obj): return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()
def rejects(fn, error=(c.ContractError, PermissionError)):
    try: fn()
    except error: return
    raise AssertionError('Invalid contract was accepted')

def fixture(capacity_blob, *, selected_lgb='full_clock_lgb63', primary='full_clock_xgb6'):
    cfg=json.loads(capacity_blob)
    checks={k:True for k in ['raw_targets_and_metadata_allrows_exact','common_clean_IDs_and_meter_partition',
        'all20_models_curve_best_rounds_save_best_checked','all_part_predictions_clipped_and_pooled_exact',
        'independent_metrics_rankings_and_only_fixed_blend','all_bound_references_and_promotion_guards_recomputed',
        'all_input_hashes_rechecked_before_output']}
    audit={'status':'PASS_COMPLETED_CAPACITY_OUTPUT_AUDIT','rows':3460272,'early_rows':300000,'non_ES_rows':3160272,
           'checks':checks,'family_winners':{'lgb':selected_lgb,'xgb':'full_clock_xgb6'},
           'prospective_primary_recommendation':{'model':primary,'admitted':False},'fixture_only':True}
    audit_blob=blob(audit)
    recipes={}
    for name in dict.fromkeys((selected_lgb,'full_clock_xgb6',c.ANCHOR)):
        backend,p=c.fixed_parameters(name,cfg)
        recipes[name]={'backend':backend,'parameters':p,'feature_count':67,'feature_recipe_sha256':c.digest(b'SYNTHETIC_COMMON_RECIPE_ONLY')}
    release={'status':'admitted_for_forward_development_binding','capacity_output_audit_sha256':c.digest(audit_blob),
        'forward_protocol_sha256':c.FORWARD_SHA,'capacity_protocol_sha256':c.CAPACITY_SHA,'weather_context_sha256':c.WEATHER_SHA,
        'frozen_before_any_rolling_scores':True,'family_winners':audit['family_winners'],'primary_model':primary,
        'recipes':recipes,'fixture_only':True}
    return release,audit_blob

def bind(release,audit,capacity):
    b=blob(release)
    return c.bind_candidates(b,c.digest(b),audit,capacity)

def run():
    # Only these fixed, small source/contract files are opened by the test suite.
    capacity_path=STAGE3/'capacity_search/protocol.json'; capacity=capacity_path.read_bytes()
    forward_path=STAGE3/'forward_validation_plan/protocol_draft_v2.json'; forward=forward_path.read_bytes()
    weather_path=STAGE3/'forward_validation_plan/weather_context_v2.py'; weather=weather_path.read_bytes()
    assert c.digest(capacity)==c.CAPACITY_SHA and c.digest(forward)==c.FORWARD_SHA and c.digest(weather)==c.WEATHER_SHA
    protocol=json.loads(forward); assert tuple(x['origin'] for x in protocol['rolling_origins'])==c.ORIGINS
    checks={}
    release,audit=fixture(capacity); binding=bind(release,audit,capacity)
    assert len(binding.unique_families)==3 and not c.reference_identity(binding)
    rejects(lambda:c.bind_candidates(None,None,audit,capacity))
    rejects(lambda:c.bind_candidates(blob(release),'0'*64,audit,capacity))
    for mutate in [lambda x:x.update(primary_model='unplanned'),
                   lambda x:x.update(frozen_before_any_rolling_scores=False),
                   lambda x:x.update(capacity_output_audit_sha256='0'*64),
                   lambda x:x['recipes']['full_clock_lgb63']['parameters'].update(num_leaves=64),
                   lambda x:x['recipes'].update(unplanned=copy.deepcopy(x['recipes'][c.ANCHOR])),
                   lambda x:x['recipes']['full_clock_xgb6'].update(feature_recipe_sha256='0'*64)]:
        bad=copy.deepcopy(release);mutate(bad);rejects(lambda:bind(bad,audit,capacity))
    bad_a=json.loads(audit);bad_a['status']='running';bad_ab=blob(bad_a);bad_r=copy.deepcopy(release);bad_r['capacity_output_audit_sha256']=c.digest(bad_ab)
    rejects(lambda:bind(bad_r,bad_ab,capacity))
    checks['missing_release_incomplete_audit_or_changed_identity_fail_closed']=True
    rr,aa=fixture(capacity,selected_lgb=c.ANCHOR,primary=c.ANCHOR);identical=bind(rr,aa,capacity)
    assert len(identical.unique_families)==2 and c.reference_identity(identical)
    checks['fixed_reference_retained_and_only_exact_identity_deduplicated']=True
    dates=['2016-01-01','2016-05-03 23:00','2016-05-04','2016-05-19 23:00','2016-05-20',
           '2016-06-01','2016-06-02 23:00','2016-06-03','2016-06-30 23:00','2016-07-01',
           '2016-07-03 23:00','2016-07-04','2016-07-31 23:00','2016-08-01','2016-08-02',
           '2016-08-31 23:00','2016-09-01','2016-10-01 23:00','2016-10-02','2016-11-01']
    rows=[]
    for meter in range(4):
        for ts in dates:rows.append({'original_row_id':len(rows),'building_id':200+meter,'meter':meter,'site_id':meter,'timestamp':pd.Timestamp(ts)})
    for building,ts in [(1099,'2016-06-20'),(1099,'2016-07-02'),(50,'2016-05-19'),(50,'2016-05-20')]:
        rows.append({'original_row_id':len(rows),'building_id':building,'meter':0,'site_id':0,'timestamp':pd.Timestamp(ts)})
    meta=pd.DataFrame(rows)
    for origin,declared in zip(c.ORIGINS,protocol['rolling_origins']):
        split=c.split_metadata(meta,origin);start,es_start,end=c.origin_window(origin)
        assert str(es_start.date())==declared['inner_es_start_inclusive'] and str(end.date())==declared['score_end_exclusive']
        assert split['inner_fit'].timestamp.lt(es_start).all() and split['full_refit'].timestamp.lt(start).all()
        assert split['score_raw'].timestamp.ge(start).all() and split['score_raw'].timestamp.lt(end).all()
        assert (end-start).days==62 and split['inner_es'].timestamp.ge(es_start).all()
        shuffled=c.split_metadata(meta.sample(frac=1,random_state=2),origin)
        np.testing.assert_array_equal(split['inner_es'].original_row_id,shuffled['inner_es'].original_row_id)
    split=c.split_metadata(meta,'2016-07-01')
    assert split['inner_es'].building_id.eq(1099).any() and split['score_raw'].building_id.eq(1099).any()
    assert not split['full_refit'].building_id.eq(1099).any()
    assert split['full_refit'].loc[split['full_refit'].building_id.eq(50),'timestamp'].tolist()==[pd.Timestamp('2016-05-20')]
    rejects(lambda:c.split_metadata(meta.assign(meter_reading=0),'2016-07-01'))
    rejects(lambda:c.split_metadata(pd.concat([meta,meta.iloc[:1]]),'2016-07-01'))
    rejects(lambda:c.split_metadata(meta,'2016-11-01'))
    checks['all_three_28day_ES_62day_score_boundaries_legacy_only_train']=True
    ids=np.arange(300013,dtype='int64');selected=c.es_sample_ids(ids)
    assert len(selected)==300000 and np.all(np.diff(selected)>0)
    np.testing.assert_array_equal(selected,c.es_sample_ids(ids[::-1]))
    checks['sorted_ID_PCG64_uniform_ES_selection_at_most300000']=True
    curve=[3.,2.,1.]+[1.]+[2.]*59
    choice=c.freeze_rounds(binding.lgb,0,'2016-07-01',train_rows=5,es_rows=2,curve=curve)
    assert choice.rounds==3 and choice.evaluated_rounds==63
    rejects(lambda:c.freeze_rounds(binding.lgb,0,'2016-07-01',train_rows=5,es_rows=2,curve=curve[:-1]))
    capchoice=c.freeze_rounds(binding.lgb,0,'2016-07-01',train_rows=5,es_rows=2,curve=np.arange(9999,0,-1))
    assert capchoice.rounds==9999
    previous=[c.RoundChoice(binding.lgb,0,'2016-06-01',100,160,'toy'),c.RoundChoice(binding.lgb,0,'2016-07-01',101,161,'toy')]
    assert c.freeze_rounds(binding.lgb,0,'2016-08-01',train_rows=1,es_rows=0,prior=previous).rounds==101
    assert c.freeze_rounds(binding.lgb,0,'2016-06-01',train_rows=1,es_rows=0,prior=previous).rounds==800
    rejects(lambda:c.freeze_rounds(binding.lgb,0,'2016-07-01',train_rows=0,es_rows=1,curve=curve),c.IncompleteStudy)
    checks['complete_curves_first_minimum_cap_prior_only_half_up_fallback']=True
    specs=[]
    for family in binding.unique_families:
        frozen=c.freeze_rounds(family,0,'2016-07-01',train_rows=5,es_rows=2,curve=curve)
        selector=c.estimator_spec(binding,family,'2016-07-01',0,phase='round_selector',seed=c.SEEDS[0],splits=split)
        assert selector['num_boost_round']==9999 and selector['early_stopping_rounds']==60
        for seed in c.SEEDS:
            spec=c.estimator_spec(binding,family,'2016-07-01',0,phase='full_refit',seed=seed,splits=split,rounds=frozen)
            assert spec['num_boost_round']==3 and spec['eval_set_role'] is None and spec['early_stopping_rounds'] is None
            assert spec['train_rows']>selector['train_rows'] and spec['actual_execution_supported'] is False
            assert spec['parameters'].get('n_jobs',spec['parameters'].get('nthread'))==2
            specs.append({k:spec[k] for k in ['family','backend','phase','num_boost_round','train_rows','inner_es_rows','actual_execution_supported']})
    rejects(lambda:c.estimator_spec(binding,binding.lgb,'2016-07-01',0,phase='full_refit',seed=c.SEEDS[0],splits=split,rounds=choice,eval_set='future'))
    wrong=copy.deepcopy(split);wrong['full_refit']=pd.concat([wrong['full_refit'],wrong['score_raw'].iloc[:1]])
    rejects(lambda:c.estimator_spec(binding,binding.lgb,'2016-07-01',0,phase='full_refit',seed=c.SEEDS[0],splits=wrong,rounds=choice))
    rejects(lambda:c.estimator_spec(binding,binding.lgb,'2016-08-01',0,phase='full_refit',seed=c.SEEDS[0],splits=split,rounds=choice))
    checks['LGB_XGB_full_preorigin_three_seed_fixed_round_refit_no_eval_set']=True
    mean=c.mean_seeds(dict(zip(c.SEEDS,[[-1.,3.],[2.,0.],[4.,6.]])))
    np.testing.assert_array_equal(mean,[2.,3.]);np.testing.assert_array_equal(c.fixed_blend(mean,[4.,1.]),[3.,2.])
    rejects(lambda:c.mean_seeds({c.SEEDS[0]:[1.]}))
    np.testing.assert_array_equal(c.mean_seeds({c.SEEDS[0]:[-1.,2.]},stage='first_seed'),[0.,2.])
    rejects(lambda:c.mean_seeds({c.SEEDS[1]:[1.]},stage='first_seed'))
    checks['declared_first_or_three_clipped_log_seed_stage_fixed_half_blend']=True
    grouped=[]
    for i,origin in enumerate(c.ORIGINS):
        for building in (11,22):
            for meter in range(4):
                n=[1,100,3][i]
                for system,mult in [('reference',1.),('primary',.5)]:
                    grouped.append(dict(origin=origin,building_id=building,site_id=int(building==22),meter=meter,system=system,n=n,sse=n*((i+1)*mult)**2))
    group=pd.DataFrame(grouped);summary=c.grouped_aggregate(group)
    assert summary['reference']['equal_origin_rmsle']==2 and summary['primary']['equal_origin_rmsle']==1
    assert summary['reference']['equal_origin_macro']==2
    draws=list(c.cluster_draws(group.building_id));assert len(draws)==2000 and all(sum(d.values())==2 for d in draws)
    for draw in draws[:8]:
        z=c.grouped_aggregate(group,draw)
        assert z['primary']['equal_origin_rmsle']==.5*z['reference']['equal_origin_rmsle']
    site_draw=next(c.cluster_draws(group.site_id));z=c.grouped_aggregate(group,site_draw,cluster='site_id')
    assert z['primary']['equal_origin_rmsle']==.5*z['reference']['equal_origin_rmsle']
    rejects(lambda:c.grouped_aggregate(group.iloc[1:]))
    rejects(lambda:c.grouped_aggregate(group.loc[group.meter.ne(3)]))
    rejects(lambda:c.grouped_aggregate(group,{11:1,22:2}))
    checks['equal_origin_micro_macro_and_shared_overlapping_building_site_draws']=True
    weather_spec=importlib.util.spec_from_file_location('frozen_weather_context_v2_synthetic_only',weather_path)
    weather_module=importlib.util.module_from_spec(weather_spec);weather_spec.loader.exec_module(weather_module)
    weather_receipt=weather_module.check_synthetic();assert weather_receipt['energy_rows_read']==0
    checks['pinned_weather_helper_future_of_t_and_exclusive_end_synthetic']=True
    rejects(lambda:c.execute_real_data(binding=binding))
    checks['real_execution_hard_disabled_even_with_synthetic_binding']=True
    return {'status':'PASS_SYNTHETIC_CORE_ONLY_NOT_EXECUTION_ADMISSION','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'checks':checks,'check_count':len(checks),'synthetic_refit_specs':specs,
            'grouped_scalar_oracle':summary,'weather_synthetic_receipt':weather_receipt,
            'source_sha256':{str(p.relative_to(STAGE3)):c.digest(b) for p,b in [(capacity_path,capacity),(forward_path,forward),(weather_path,weather),
                (HERE/'forward_core.py',(HERE/'forward_core.py').read_bytes()),(Path(__file__),Path(__file__).read_bytes())]},
            'actual_energy_rows_read':0,'actual_prediction_or_feature_files_read':0,'model_libraries_imported':False,'model_fits':0,'GPU_used':False,'test_unlock':False,
            'limitations':['No actual preprocessing/estimator/storage/scorer integration.','Only synthetic weather invariance; observed-data parity not established by this suite.','Grouped aggregation accepts precomputed sufficient statistics; it does not independently validate actual scores.','Synthetic fixture release is in memory only and is not an actual root authorization.']}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);args=ap.parse_args()
    if Path(args.tag).name!=args.tag or args.tag in ('.','..'):raise ValueError('New local tag required')
    dest=HERE/args.tag
    if dest.exists():raise FileExistsError('Preserve previous synthetic receipts')
    result=run();dest.mkdir()
    with (dest/'checks.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'status':result['status'],'check_count':result['check_count'],'output':str(dest/'checks.json'),'sha256':c.digest((dest/'checks.json').read_bytes())}))

if __name__=='__main__':main()
