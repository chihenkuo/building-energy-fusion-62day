"""Independent all-origin scorer for the validation-policy ablation.

No model imports or training entry point. Original raw populations, including
unseen pairs and excluded training buildings, must be retained exactly.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
RUN = HERE.parent/'forward_validation_runner/runs/run_v1'
sys.path.insert(0,str(HERE.parent/'forward_validation_scoring'))
import score_forward as metric

ARMS = ('clean_validation','clean_seen_validation')
FAMILIES = ('full_clock_lgb255','full_clock_xgb10')
SCORE_SHA = '65f3ceebdc7e29e5d33030214a5d7edda72e150401b5262e929ac96441d5e35d'
METRIC_SHA = 'b25b098f1421a52561e9c8602eb527d1f36e644aeea0175e51fd12d4e177439e'


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checked(path,digest):
    path = Path(path).resolve()
    metric.need(metric.file_sha(path) == digest,'Changed input: '+str(path))
    return path


def verify_completion(c):
    metric.need(c['status'] == 'COMPLETE_VALIDATION_SUPPORT_PREDICTIONS_PENDING_INDEPENDENT_SCORING' and
                c['real_model_fits'] == 24 and c['source_unchanged'] is True and c['outer_targets_read'] is False and
                c['final_test_accessed'] is False,'Incomplete prediction stage')
    metric.need(tuple(c['origins']) == metric.ORIGINS and tuple(c['arms']) == ARMS and
                tuple(c['families']) == FAMILIES,'Changed experiment roster')
    fits = [(x['origin'],x['arm'],x['family'],x['phase']) for x in c['fits']]
    expected = set(itertools.product(metric.ORIGINS,ARMS,FAMILIES,('round_selector','full_refit')))
    metric.need(len(fits) == len(expected) and set(fits) == expected,'Missing/duplicate fit')
    expected3 = set(itertools.product(metric.ORIGINS,ARMS,FAMILIES))
    for key in ('predictions','selections'):
        rows = [(x['origin'],x['arm'],x['family']) for x in c[key]]
        metric.need(len(rows) == len(expected3) and set(rows) == expected3,'Missing/duplicate '+key)
    metric.need([x['origin'] for x in c['prepared']] == list(metric.ORIGINS),'Incomplete prepared roster')


def replace_electricity(meta,original,new_frame):
    mask = meta.meter.eq(0).to_numpy()
    replacement = metric.align_prediction(meta.loc[mask].reset_index(drop=True),new_frame)
    out = np.asarray(original,dtype='float64').copy()
    metric.need(out.shape == (len(meta),),'Wrong complete-system size')
    out[mask] = replacement
    np.testing.assert_array_equal(out[~mask],original[~mask])
    return out


def strata(meta,raw,y,systems,inner,full,origin):
    keys = ['building_id','meter']
    outer_keys = pd.MultiIndex.from_frame(meta[keys])
    inner_seen = outer_keys.isin(pd.MultiIndex.from_frame(inner[keys]))
    full_seen = outer_keys.isin(pd.MultiIndex.from_frame(full[keys]))
    electricity = meta.meter.eq(0).to_numpy()
    site0 = electricity & meta.site_id.eq(0).to_numpy()
    masks = {'all':np.ones(len(meta),dtype=bool),'zero':raw == 0,'positive':raw > 0,
             'electricity_site0':site0,'electricity_other_sites':electricity & ~site0,
             'electricity_unseen_inner':electricity & ~inner_seen,
             'electricity_seen_inner':electricity & inner_seen,
             'electricity_unseen_full_refit':electricity & ~full_seen,
             'electricity_seen_full_refit':electricity & full_seen,
             **{f'meter_{m}':meta.meter.eq(m).to_numpy() for m in range(4)}}
    records = []
    for name,pred in systems.items():
        error = pred-y
        for label,take in masks.items():
            n = int(take.sum()); sse = float(np.sum(error[take]**2,dtype='float64'))
            records.append({'origin':origin,'system':name,'stratum':label,'rows':n,'sse':sse,
                'rmsle':float(np.sqrt(sse/n)) if n else None,
                'mean_signed_log_residual':float(error[take].mean()) if n else None})
    return records


def comparisons(summary,by_origin):
    out = []
    for family in (*FAMILIES,metric.BLEND):
        a,b = (arm+'__'+family for arm in ARMS)
        for candidate,reference,label in [(a,family,'cleaning_policy'),(b,a,'additional_seen_pair_policy'),
                                          (b,family,'combined_policy'),(a,metric.ANCHOR,'against_reference'),
                                          (b,metric.ANCHOR,'against_reference')]:
            c,r = summary[candidate],summary[reference]
            metric.need(r['equal_origin_rmsle'] > 0,'Undefined relative gain')
            out.append({'candidate':candidate,'reference':reference,'comparison':label,
                'relative_equal_origin_rmsle_gain_pct':100*(1-c['equal_origin_rmsle']/r['equal_origin_rmsle']),
                'absolute_macro_change':c['equal_origin_macro']-r['equal_origin_macro'],
                'origins_better':sum(by_origin[o][candidate]['rmsle'] < by_origin[o][reference]['rmsle'] for o in metric.ORIGINS),
                'per_meter_absolute_change':{str(m):c['equal_origin_per_meter_rmsle'][str(m)]-r['equal_origin_per_meter_rmsle'][str(m)] for m in range(4)}})
    return out


def score(completion,completion_sha,output):
    path = checked(completion,completion_sha); run = path.parent
    metric.need(run.is_relative_to(HERE/'runs'),'Wrong control run location')
    c = read(path); verify_completion(c)
    checked(Path(metric.__file__),METRIC_SHA)
    frozen = c['source_sha256']
    metric.need(frozen.get(str(Path(__file__).resolve())) == metric.file_sha(__file__),'Scorer was not frozen before fitting')
    pins = {str(path):completion_sha,**frozen,str(Path(metric.__file__).resolve()):METRIC_SHA}
    for artifact in c['artifacts']:
        p = metric.safe_child(run,artifact['path'])
        metric.need(p.stat().st_size == artifact['bytes'],'Artifact size changed')
        metric.need(str(p) not in pins,'Repeated artifact identity')
        pins[str(p)] = artifact['sha256']
    selection = {(s['origin'],s['arm'],s['family']):s for s in c['selections']}
    fit_cost = []
    for f in c['fits']:
        p = Path(f['receipt_path']).resolve()
        metric.need(p.is_relative_to(run) and pins.get(str(p)) == f['receipt_sha256'],'Uninventoried receipt')
        receipt = read(checked(p,f['receipt_sha256']))
        metric.need(receipt['status'] == 'COMPLETE_VALIDATION_SUPPORT_'+f['phase'].upper() and
                    receipt['real_model_fit_executed'] is True and receipt['outer_targets_available'] is False and
                    receipt['model_serialization_roundtrip_passed'] is True and receipt['source_sha256'] == frozen,
                    'Invalid completed fit receipt')
        metric.need(all(receipt[k] == f[k] for k in ('origin','arm','family','phase')) and
                    receipt['meter'] == 0 and receipt['seed'] == 20261009 and receipt['cpu_threads'] == 2 and
                    receipt['GPU_used'] is False,'Fit identity/resource mismatch')
        s = selection[f['origin'],f['arm'],f['family']]
        metric.need(receipt['rounds'] == s['rounds'] and receipt['eligibility']['selected_ids_sha256'] == s['selected_ids_sha256'],
                    'Round/roster choice changed')
        fit_cost.append({k:receipt[k] for k in ('origin','arm','family','phase','rounds','seconds',
            'training_and_backend_preparation_wall_seconds','restored_model_prediction_wall_seconds','serialized_model_bytes')})
    old_path = RUN/'continuation_supervisor_v1/scoring_first_seed/scoring_receipt.json'
    old = read(checked(old_path,SCORE_SHA)); pins[str(old_path)] = SCORE_SHA
    original_path = RUN/'first_seed/completion_manifest.json'
    original_sha = old['input_sha256'][str(original_path)]
    original = read(checked(original_path,original_sha)); pins[str(original_path)] = original_sha
    metric.need(original['complete'] and original['stage'] == 'first_seed' and original['origins'] == list(metric.ORIGINS),
                'Wrong original completed stage')
    for item in original['predictions']:
        p = metric.safe_child(RUN,item['path'])
        metric.need(old['input_sha256'][str(p)] == item['sha256'],'Original prediction not authenticated by old score')
        pins[str(p)] = item['sha256']
    for item in c['predictions']:
        p = Path(item['path']).resolve()
        metric.need(p.is_relative_to(run) and pins.get(str(p)) == item['sha256'] and item['meter'] == 0,'Uninventoried changed prediction')
    prepared = {}
    for item in c['prepared']:
        p = Path(item['path']).resolve()
        metric.need(old['input_sha256'][str(p)] == item['sha256'],'Prepared data identity changed')
        m = read(checked(p,item['sha256'])); pins[str(p)] = item['sha256']
        metric.need(m['origin'] == item['origin'] and m['outer_targets_stored'] is False,'Wrong prepared origin')
        prepared[item['origin']] = (p.parent,m)
        for role in ('score_raw','inner_fit','full_refit'):
            a = m['roles'][role]['metadata']; pins[str(metric.safe_child(p.parent,a['path']))] = a['sha256']
    caches = [RESEARCH/'data_cache'/name for name in metric.CACHES]
    for p in caches: pins[str(p)] = old['input_sha256'][str(p)]
    for p,h in pins.items(): checked(p,h)
    # Completion, every prediction partition, and model artifacts are authenticated
    # across all origins before any outer target is decoded.
    results,group_frames,stratum_rows = {},[],[]
    for origin in metric.ORIGINS:
        root,m = prepared[origin]
        metadata = {role:pd.read_parquet(metric.safe_child(root,m['roles'][role]['metadata']['path']),columns=metric.META)
                    for role in ('score_raw','inner_fit','full_refit')}
        meta = metric.sorted_meta(metadata['score_raw'],origin)
        systems = {}
        for family in (*FAMILIES,metric.ANCHOR):
            items = [x for x in original['predictions'] if x['origin'] == origin and x['family'] == family]
            metric.need(len(items) == 4 and {x['meter'] for x in items} == set(range(4)),'Incomplete original system')
            parts = [metric.validate_partition(pd.read_parquet(metric.safe_child(RUN,x['path'])),x) for x in items]
            systems[family] = metric.align_prediction(meta,pd.concat(parts,ignore_index=True))
        systems[metric.BLEND] = .5*systems[FAMILIES[0]]+.5*systems[FAMILIES[1]]
        for arm in ARMS:
            for family in FAMILIES:
                item = next(x for x in c['predictions'] if (x['origin'],x['arm'],x['family']) == (origin,arm,family))
                frame = pd.read_parquet(item['path'])
                metric.need(len(frame) == item['rows'],'New partition length changed')
                systems[arm+'__'+family] = replace_electricity(meta,systems[family],frame)
            systems[arm+'__'+metric.BLEND] = .5*systems[arm+'__'+FAMILIES[0]]+.5*systems[arm+'__'+FAMILIES[1]]
        start,end = pd.Timestamp(origin),pd.Timestamp(origin)+pd.Timedelta(days=62)
        raw_frames = [pd.read_parquet(p,columns=metric.TRUTH,filters=[('timestamp','>=',start),('timestamp','<',end)])
                      for p in caches if pd.Timestamp(metric.CACHES[p.name][0]) < end and pd.Timestamp(metric.CACHES[p.name][1]) > start]
        truth = pd.concat(raw_frames,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        metric.need(truth[metric.META].equals(meta),'Raw truth population changed')
        raw = truth.meter_reading.to_numpy(); y,y64 = metric.log_targets(raw)
        results[origin] = {}
        for name,pred in systems.items():
            result,groups = metric.error_metrics(meta,y,pred,y64); results[origin][name] = result
            groups['origin'],groups['system'] = origin,name; group_frames.append(groups)
            if name in old['origin_metrics'][origin]:
                prior = old['origin_metrics'][origin][name]
                metric.need(abs(result['rmsle']-prior['rmsle']) < 1e-12 and
                            abs(result['macro_building_meter_rmsle']-prior['macro_building_meter_rmsle']) < 1e-12,
                            'Original scores do not replay')
        stratum_rows.extend(strata(meta,raw,y,systems,metadata['inner_fit'],metadata['full_refit'],origin))
    summary = {name:metric.equal_origin_summary(results,metric.ORIGINS,name) for name in results[metric.ORIGINS[0]]}
    changes = comparisons(summary,results)
    for p,h in pins.items(): checked(p,h)
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    pd.concat(group_frames,ignore_index=True).to_csv(output/'pair_errors.csv',index=False)
    pd.DataFrame(stratum_rows).to_csv(output/'strata.csv',index=False)
    pd.DataFrame(fit_cost).to_csv(output/'fit_cost.csv',index=False)
    report = {'status':'PASS_VALIDATION_SUPPORT_DEVELOPMENT_SCORING','completion_sha256':completion_sha,
        'origin_metrics':results,'equal_origin_metrics':summary,'comparisons':changes,'input_sha256':pins,
        'checks':{'all_24_fits_and_12_partitions_authenticated':True,'all_original_scores_replayed':True,
                  'all_outer_rows_retained':True,'other_meter_predictions_unchanged':True,'all_input_hashes_rechecked':True},
        'admitted':False,'final_test_authorized':False,'original_primary_failed_gate_preserved':True,
        'limitations':['Exploratory ablation after inspecting these development outcomes, not an independent test.',
            'This conventional validation-policy change is not a novel architecture.',
            'Different eligible sample sizes/populations confound an equal-size causal interpretation.',
            'Same observed-weather conditional task as the original; no measured energy or cost savings.',
            'Prediction timings use restored models in this run; training includes backend/matrix preparation.']}
    with (output/'scoring_receipt.json').open('x',encoding='utf8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'status':report['status'],'comparisons':changes},ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--completion',required=True)
    parser.add_argument('--sha256',required=True); parser.add_argument('--output',required=True)
    args = parser.parse_args(); score(args.completion,args.sha256,args.output)
