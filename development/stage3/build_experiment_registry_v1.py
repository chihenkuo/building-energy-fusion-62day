"""Build an immutable metadata-only experiment evidence snapshot.

Only explicitly named small JSON receipts are read. Never read data, arrays,
predictions, model files, source code, or sealed evaluation material.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'stage3/experiment_registry_v1.json'
GAPS = ROOT / 'stage3/experiment_registry_coverage_gaps_v1.json'
CACHE, SOURCES, RECORDS = {}, {}, []

def read(path, mutable=False):
    path = str(path).replace('\\', '/')
    if path in CACHE:
        return CACHE[path]
    assert path.endswith('.json') and not any(x in path for x in ['external_sealed', 'data_cache', '.venv', '..'])
    p = ROOT / path
    assert p.stat().st_size <= 200000, (path, p.stat().st_size)
    raw = p.read_bytes()
    obj = json.loads(raw.decode('utf-8-sig'))
    SOURCES[path] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw), 'mutable_snapshot': mutable}
    CACHE[path] = obj
    return obj

def ref(path, pointer=''):
    read(path)
    return {'path': path, 'sha256': SOURCES[path]['sha256'], 'json_pointer': pointer}

def at(obj, pointer):
    for part in pointer.strip('/').split('/') if pointer else []:
        part = part.replace('~1', '/').replace('~0', '~')
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj

METRIC_KEYS = {'n', 'rows', 'rmsle', 'pooled_rmsle', 'mae_log', 'by_meter', 'zero_rmsle', 'positive_rmsle',
               'macro_building_meter_rmsle', 'sse', 'squared_log_error_sum', 'mse_log', 'base_rmsle',
               'relative_gain_pct', 'relative_improvement_pct', 'support_strata'}
ITER_KEYS = {'best_iteration', 'best_iterations', 'best_iterations_by_meter', 'classifier_dev_binary_logloss',
             'classifier_dev_brier', 'classifier_early_stop_best_score', 'positive_regressor_early_stop_best_score'}
DEV = 'reused_2016_07_08_development'
CONF = 'exposed_2016_09_10_confirmation_not_final_test'
ROLL = 'retrospective_training_period_forward_development'

def role(model):
    if model.startswith('C') or 'calibration' in model: return ['calibration']
    if model.startswith('full_'): return ['baseline', 'density'] + (['weather'] if 'clock' in model else [])
    if 'rank1' in model: return ['baseline', 'category', 'history', 'capacity']
    if 'cutoff' in model: return ['history', 'ablation']
    if 'hurdle' in model: return ['hurdle', 'baseline']
    if 'blend' in model: return ['ensemble', 'baseline']
    if 'raw' in model or 'soft_legacy' in model: return ['cleaning', 'ablation']
    if 'weather' in model: return ['weather']
    if 'climate' in model: return ['weather', 'history']
    if 'profile' in model or model in ['last_observed', 'seasonal_daily', 'seasonal_weekly']: return ['history', 'baseline']
    return ['baseline']

def budget(manifest_path, row, meter_path=None):
    m = read(manifest_path) if manifest_path else {}
    evidence = [ref(manifest_path)] if manifest_path else []
    params = row.get('parameters', m.get('parameters', m.get('parameters_both_families', {})))
    train = next((m[k] for k in ['clean_fit_rows', 'fit_rows_after_cleaning', 'train_rows', 'full_training_rows', 'sample_fit_rows'] if k in m), None)
    if 'row_counts' in m: train = m['row_counts']['train']
    early_rows = next((m[k] for k in ['early_stop_rows', 'early_stopping_rows', 'early_rows'] if k in m), None)
    if 'row_counts' in m: early_rows = m['row_counts']['early_stop']
    es = next((m[k] for k in ['early_stopping_rounds', 'early_stop', 'early_stopping'] if k in m), None)
    names = row.get('feature_names', m.get('feature_names', m.get('features')))
    names = names if isinstance(names, list) and all(isinstance(x, str) for x in names) else None
    fc = len(names) if names else None
    details = []
    if meter_path and (ROOT / meter_path).exists():
        evidence.append(ref(meter_path))
        for x in read(meter_path):
            if x.get('family', x.get('model', row.get('model'))) != row.get('model'): continue
            n = x.get('feature_names', x.get('features'))
            details.append({k: x[k] for k in ['meter', 'train_rows', 'early_rows', 'best_iteration', 'best_iteration_zero_based', 'evaluated_rounds', 'hit_9999_round_cap'] if k in x})
            if n: details[-1]['feature_count'] = len(n)
        counts = {x['feature_count'] for x in details if 'feature_count' in x}
        if len(counts) == 1: fc = next(iter(counts))
    b = {'train_rows': train, 'feature_count': fc,
         'round_cap': params.get('n_estimators', m.get('max_rounds')) if isinstance(params, dict) else None,
         'early_stopping': es, 'early_stop_rows': early_rows,
         'seed': m.get('seed', params.get('random_state', params.get('seed'))) if isinstance(params, dict) else m.get('seed'),
         'parameters_reported': params or None, 'evidence': evidence}
    if details: b['per_meter_reported'] = details
    if 'positive_fit_rows' in m: b['positive_regressor_train_rows'] = m['positive_fit_rows']
    if 'classifier_early_stopping' in m:
        b['early_stopping'] = {'classifier': m['classifier_early_stopping'], 'positive_regressor': m['regressor_early_stopping']}
        b['round_cap'] = {k: v['n_estimators'] for k, v in params.items()}
        b['feature_count'] = len(m['feature_schema']['feature_names'])
    if row.get('model') in ['time_only_profile_clean', 'climate_profile_clean', 'stage1_weekly_profile_clean']:
        # The manifest explicitly calls these parameters_both_families: they
        # describe its two downstream LightGBM families, not the profile scores.
        for k in ['round_cap', 'early_stopping', 'early_stop_rows', 'seed', 'parameters_reported']:
            b[k] = None
        b['budget_applicability'] = 'Non-boosting profile; shared downstream LightGBM parameters do not apply.'
    if row.get('model') in ['last_observed', 'seasonal_daily', 'seasonal_weekly', 'weekly_profile_28d', 'seasonal_profile']:
        b['budget_applicability'] = 'History/profile baseline; boosting cap and early stopping do not apply. Train rows describe the available history pool.'
    return b

def audit_for(path, model, evalrole):
    d = read(path)
    status = d.get('status', 'passed' if d.get('passed') is True else 'unreported')
    rec = None; pointer = None
    if path == 'results/final_verification.json':
        block = 'confirmation' if evalrole == CONF else 'dev'
        rec = d['checks'][block]['models'].get(model)
        pointer = '/checks/' + block + '/models/' + model
    else:
        for i, x in enumerate(d.get('models', [])):
            if x.get('model') == model: rec = x; pointer = '/models/' + str(i); break
    return {'status_reported': status, 'source': ref(path, pointer or ''),
            'model_specific_metric_receipt_found': rec is not None,
            'verification_level': 'existing_receipt_inspected_not_reexecuted'}, rec

def add(path, pointer, stage, evalrole=DEV, manifest=None, meter=None, audit=None, model=None, caveats=None, budget_override=None):
    row = at(read(path), pointer)
    model = model or row.get('model', row.get('variant'))
    ident = f'{stage}:{model}:{evalrole}'
    if 'origin' in row: ident += ':' + row['origin']
    if 'month' in row: ident += ':month_' + str(row['month'])
    result = {'id': ident, 'stage': stage, 'model': model, 'scientific_role': role(model),
              'status': 'completed_result', 'source_result_path': path,
              'source_result_sha256': SOURCES[path]['sha256'], 'source_result_json_pointer': pointer,
              'evaluation_role': evalrole,
              'metric_units': 'RMSLE/MAE in log1p(original native meter reading); RMSLE is not kWh and native meter types are not physically unified',
              'reported_metrics': {k:v for k,v in row.items() if k in METRIC_KEYS},
              'training_budget': budget_override or budget(manifest, row, meter),
              'audit': None, 'caveats': list(caveats or [])}
    if row.get('evaluation_scope'): result['reported_evaluation_scope'] = row['evaluation_scope']
    aux = {k:v for k,v in row.items() if k in ITER_KEYS or k.endswith('_seconds')}
    if aux: result['reported_runtime_and_iterations'] = aux
    if audit:
        a, ar = audit_for(audit, model, evalrole); result['audit'] = a
        if ar:
            am = {k:v for k,v in ar.items() if k in METRIC_KEYS or k in ['reported_rmsle', 'float64_recomputed_rmsle', 'rmsle_with_float64_log_target', 'rmsle_float64_log_target', 'rmsle_float64_log_target_sensitivity', 'mae_log_float64']}
            if am: a['reported_metrics'] = am
            if 'rmsle' in row and ('rmsle' in ar or 'reported_rmsle' in ar):
                a['primary_rmsle_exact_match'] = row['rmsle'] == ar.get('rmsle', ar.get('reported_rmsle'))
            if not a['model_specific_metric_receipt_found']: result['caveats'].append('No model-specific score in this audit receipt.')
    if result['audit'] is None: result['caveats'].append('No independent output-audit receipt assigned; result/manifest only.')
    elif not result['audit']['model_specific_metric_receipt_found']:
        result['caveats'].append('Audit receipt has no model-specific numeric entry; its scope/status alone is recorded.')
    if manifest:
        m=read(manifest); result['run_manifest_status_reported']=m.get('status')
        if 'results_sha256' in m and path.endswith('/results.json'):
            result['manifest_results_hash_matches']=m['results_sha256']==SOURCES[path]['sha256']
            assert result['manifest_results_hash_matches'], path
    RECORDS.append(result)
    return result

def add_run(directory, stage, audit=None, caveats=None):
    p=directory+'/results.json'
    for i in range(len(read(p))): add(p,'/'+str(i),stage,manifest=directory+'/manifest.json',meter=directory+'/meter_results.json',audit=audit,caveats=caveats)

def main():
    assert not OUT.exists() and not GAPS.exists(), 'Preserve any existing registry; choose a new version.'
    stage1 = ['screen_v1','reference_forward_adaptation','meter_models_v1','hurdle_v1']
    for d in stage1:
        caveats=['One fixed seed; reused development includes early-stopping rows.']
        if d=='reference_forward_adaptation': caveats += ['Forward adaptation of one published-code configuration; 1280 leaves/1000 rounds differs from local 127-leaf/800-round models; not equal-capacity or exact leaderboard reproduction.']
        add_run('experiments/'+d,'stage1','results/final_verification.json',caveats)
        p='experiments/'+d+'/confirmation_results.json'
        for i in range(len(read(p))):
            rr=add(p,'/'+str(i),'stage1',CONF,'experiments/'+d+'/manifest.json','experiments/'+d+'/meter_results.json','results/final_verification.json',caveats=['Historical confirmation is now exposed; it is not a fresh final test. No refit is implied by this evaluation row.'])
            dev=next(x for x in RECORDS if x['model']==rr['model'] and x['evaluation_role']==DEV)
            rr['training_budget']=dev['training_budget']
            rr['same_fitted_family_as']=dev['id']
    add('experiments/blend_v1/weights.json','/development_metrics','stage1',audit='results/final_verification.json',model='development_tuned_blend',caveats=['Ordinary convex blend weights fit on the same Jul-Aug development labels used for early stopping; not OOF stacking or novelty.'])
    blend_rows=read('experiments/blend_v1/confirmation_results.json')
    i=next(i for i,x in enumerate(blend_rows) if x['model']=='development_tuned_blend')
    add('experiments/blend_v1/confirmation_results.json','/'+str(i),'stage1',CONF,audit='results/final_verification.json',caveats=['Other models in this file duplicate their original confirmation results and are not counted again.'])
    for d in ['stage2/baselines/xgboost_v1','stage2/baselines/catboost_v1','stage2/weather_context/run_v1','stage2/climate_profile/run_v1']:
        add_run(d,'stage2','stage2/audits/all_v1/audit.json',['Fixed configuration development comparison; cross-algorithm search/compute budgets are not demonstrated equal.'])
    rollreg='stage2/rolling/baseline_registry_v1.json'; reg=read(rollreg)
    roll='stage2/rolling/baseline_v1/results.json'
    for i,x in enumerate(read(roll)):
        d='stage2/rolling/baseline_v1/'+x['origin']; b=budget(d+'/manifest.json',x,d+'/meter_training_results.json')
        b['early_stopping']=reg['early_stopping_rounds']; b['feature_count']=len(reg['feature_names']);b['evidence'].append(ref(rollreg))
        rr=add(roll,'/'+str(i),'stage2',ROLL,d+'/manifest.json',audit='stage2/rolling/baseline_independent_audit_v1/audit.json',budget_override=b,caveats=['One-month horizons in training-period development; not an untouched final test or the required multi-origin 62-day validation.'])
        ap='stage2/rolling/baseline_independent_audit_v1/audit.json'
        ar=read(ap)['origins'][i]; assert ar['origin']==x['origin']
        rr['audit']['source']=ref(ap,'/origins/'+str(i))
        rr['audit']['model_specific_metric_receipt_found']=True
        rr['audit']['reported_metrics']={k:v for k,v in ar.items() if k=='rows' or k.startswith('rmsle_')}
        rr['audit']['primary_rmsle_exact_match']=ar['rmsle_recomputed_float64_errors']==x['rmsle']
        rr['caveats']=[c for c in rr['caveats'] if not c.startswith('Audit receipt has no')]
    add_run('stage3/full_data_v1','stage3','stage3/audits/full_v1/audit.json',['Full-data versus sampled models changes training density; combined density/weather change is not a pure module ablation. One seed and reused development.'])
    for d in ['meter_lgb_raw_v1','meter_lgb_soft_legacy_v1']:
        add_run('stage3/cleaning_ablation/'+d,'stage3',caveats=['Cleaning/weighting intervention changes retained rows or effective weights; heuristic exclusions are not verified fault labels.'])
        RECORDS[-1]['audit'], ar = audit_for('stage3/cleaning_ablation/comparison_v1/comparison.json',RECORDS[-1]['model'],DEV)
        RECORDS[-1]['audit']['reported_metrics']={k:v for k,v in ar.items() if k in METRIC_KEYS}
        RECORDS[-1]['caveats']=[x for x in RECORDS[-1]['caveats'] if not x.startswith('No independent')]
    for d in ['cutoff_direct_v1','cutoff_level_v1','cutoff_state_v1']:
        add_run('stage3/cutoff_history_experiment/'+d,'stage3','stage3/cutoff_history_analysis/run_v1/audit.json',['Fixed July-1 origin without energy feedback; compared on reused development. History levels/state include different representations, and clock baseline also changes weather.'])
        for j,a in enumerate(read('stage3/cutoff_history_analysis/run_v1/overall_metrics.json')):
            if a['model']==RECORDS[-1]['model']:
                RECORDS[-1]['audit']['metric_source']=ref('stage3/cutoff_history_analysis/run_v1/overall_metrics.json','/'+str(j))
                RECORDS[-1]['audit']['reported_metrics']={k:v for k,v in a.items() if k in METRIC_KEYS}
                RECORDS[-1]['audit']['rounding_note']='Runner RMSLE and grouped audit pooled RMSLE retain their separately reported last-bit precision; neither overwrites the other.'
    add_run('stage3/naive_baselines/run_v1','stage3','stage3/naive_baselines_review/audit.json',['Standard fixed-origin forecasting baseline; no tuning. Raw reported macro metric may differ from independent audit at floating-point reduction precision.'])
    add_run('stage3/rank1_comparator/run_v1','stage3','stage3/rank1_output_audit/audit_v1/audit.json',['Source-derived static Rank1 branch only; sparse arithmetic category adaptation differs from original strings/global pandas vocabulary. In-sample GTE training encodings; no OOF claim. 500 leaves/9999 cap versus 127/800 is not a pure GTE ablation or equal-capacity comparison. Native-unit inverse independently audited.'])
    cal='stage3/calibration/run_v1/results.json'
    for i,x in enumerate(read(cal)):
        rr=add(cal,'/'+str(i),'stage3','uncalibrated_april_control' if x['month']==4 else ROLL,'stage3/calibration/run_v1/manifest.json',caveats=['No new energy base model fits; sequential prior-origin residual labels add information beyond older base fit. Gains are not equal-label-budget algorithm-only effects.'])
        rr['model']='calibration_'+x['variant'];rr['reported_variant']=x['variant'];rr['month']=x['month'];rr['scientific_role']=['calibration']
        rr['training_budget']['base_models_fitted_in_calibration_run']=0
        rr['training_budget']['budget_applicability']='Post-processing calibration; boosting cap/early stopping/seed do not apply to the calibration itself.'
        rr['calibration_registry']=ref('stage3/calibration/registry_v1.json')
    p='stage3/calibration_application/audit_native_v1/audit.json'
    for i,x in enumerate(read(p)['models']):
        rr=add(p,'/models/'+str(i),'stage3',manifest='stage3/calibration_application/applied_native_v1/manifest.json',audit=p,caveats=['All three fixed calibrations worsened native-baseline RMSLE and macro RMSLE; no promotion. Transfer of sampled rolling residuals to the full-data base is unverified.'])
        rr['model']='calibration_'+x['model'];rr['scientific_role']=['calibration'];rr['reported_metrics']['rows']=read(p)['score_rows']
        rr['training_budget']['budget_applicability']='Post-processing calibration; boosting cap/early stopping/seed do not apply to the calibration itself.'
        rr['training_budget']['base_model_train_rows']=read('stage3/full_data_v1/manifest.json')['full_training_rows']
        rr['training_budget']['calibration_residual_fit_rows']=read('stage3/calibration/run_v1/july_frozen/freeze.json')['fit_rows']
        rr['training_budget']['evidence'] += [ref('stage3/full_data_v1/manifest.json','/full_training_rows'),ref('stage3/calibration/run_v1/july_frozen/freeze.json','/fit_rows')]
    excluded=[]
    for p,label in [('stage3/extended_cap_control/run_v1/manifest.json','active_cap_control_no_partial_score_counted'),('stage3/rank1_categorical_v2/prepared_v1/manifest.json','prepared_category_no_fits'),('stage3/capacity_search/prepared_v1/manifest.json','prepared_capacity_no_fits'),('experiments/screen_v1_failed_unicode_save/manifest.json','failed_save_partial_not_separate_completed_family'),('experiments/reference_forward_adaptation_failed_unicode_save/manifest.json','failed_save_not_completed')]:
        d=read(p,mutable='extended_cap_control' in p)
        excluded.append({'status':label,'status_reported':d.get('status'),'new_model_fits_reported':d.get('new_model_fits'),'source':ref(p)})
    ids=[x['id'] for x in RECORDS];assert len(ids)==len(set(ids))
    for rec in RECORDS:
        src=at(CACHE[rec['source_result_path']],rec['source_result_json_pointer'])
        for k,v in rec['reported_metrics'].items():
            if k in src: assert src[k]==v, (rec['id'],k)
    for p,meta in SOURCES.items():
        if not meta['mutable_snapshot']: assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==meta['sha256'], 'Source changed: '+p
    counts={'completed_evaluation_records':len(RECORDS),'unique_completed_model_families':len({x['model'] for x in RECORDS}),
            'by_stage':dict(Counter(x['stage'] for x in RECORDS)), 'by_evaluation_role':dict(Counter(x['evaluation_role'] for x in RECORDS)),
            'source_json_files':len(SOURCES),'excluded_pending_or_failed_entries':len(excluded)}
    result={'schema_version':'experiment_evidence_registry_v1','created_utc':datetime.now(timezone.utc).isoformat(),'research_root':str(ROOT),
            'scope':'Completed result/manifest/audit JSON receipts only; metadata compilation, not score recomputation or a new experiment.',
            'counts':counts,'interpretation_rules':['Source file SHA256 is computed from bytes; JSON pointers locate exact evidence. All source paths are relative to research_root.',
             'Reported primary overall and by-meter numerical metrics are copied without rounding; detailed strata remain inspectable in the cited JSON. Null budget fields mean not verified in admitted small receipts or not applicable as explicitly noted; they are not inferred from orchestration notes.',
             'Audit status is transcribed from an existing receipt, not independently rerun by this registry builder. Diagnostic model/prediction artifacts were never read.',
             'One record is one model-family/evaluation-block observation, not one estimator fit; four per-meter boosters are one family. Calibration months are repeated observations of three variants.',
             'No SOTA, genuine algorithmic novelty, locked-test superiority, equal-budget HPO, multi-seed robustness, or cross-year generalization is established by this registry.',
             'Nov-Dec 2016 and 2017 sealed evaluation data were not accessed. Sep-Oct confirmation scores are historical and already exposed.',
             'Active cap output is deliberately excluded from completed scores; prepared category/capacity work is not a trained result.'],
            'records':RECORDS,'pending_failed_or_partial':excluded,'sources':SOURCES,
            'verification':{'all_copied_primary_fields_equal_source_json':True,'all_immutable_source_hashes_unchanged_at_end':True,'raw_label_files_read':0,'prediction_or_array_files_read':0,'feature_matrices_read':0,'model_files_read':0,'model_fits':0,'GPU_used':False}}
    gaps={'schema_version':'experiment_registry_coverage_gaps_v1','created_utc':result['created_utc'],'registry_path':str(OUT),
          'counts':counts,'budget_fields_not_verified':{x['id']:[k for k in ['train_rows','feature_count','round_cap','early_stopping','early_stop_rows','seed'] if x['training_budget'][k] is None] for x in RECORDS if any(x['training_budget'][k] is None for k in ['train_rows','feature_count','round_cap','early_stopping','early_stop_rows','seed'])},
          'receipt_scope_gaps':[x['id'] for x in RECORDS if x['audit'] is None or not x['audit']['model_specific_metric_receipt_found']],
          'scientific_gaps':['Fair compute/search-budget multi-algorithm optimization is not established.','At least three seeds and common multi-origin 62-day comparisons remain missing.','No fresh locked Nov-Dec 2016 or external 2017 model-score evidence is included.','Published-code forward adaptations are not exact leaderboard or whole-ensemble replications.','Observed weather conditional accuracy does not validate real-time forecast-weather deployment.','Neither completed negative/positive development comparisons nor prepared modules establish genuine novelty.'],
          'exclusions':excluded,'deduplication':['Seven model entries copied into blend confirmation_results.json are represented by their original per-run result source.','Rolling aggregate results represent the three origin results once; per-origin duplicate files are not counted again.','Failed Unicode-save runs and synthetic fixtures are excluded from completed-family counts.'],
          'precision_note':'Runner and existing independent-audit values are retained separately where aggregation produces last-bit differences. No rounding or replacement with orchestration-checkpoint text.'}
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    gaps['registry_sha256']=hashlib.sha256(OUT.read_bytes()).hexdigest()
    GAPS.write_text(json.dumps(gaps,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'counts':counts,'outputs':[{'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [OUT,GAPS]]},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
