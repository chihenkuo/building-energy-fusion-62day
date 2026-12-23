"""Independent July-development scorer; only complete frozen predictions qualify."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
FORWARD_RUN = HERE.parent/'forward_validation_runner/runs/run_v1'
sys.path.insert(0, str(HERE.parent/'forward_validation_scoring'))
import score_forward as metric

PRIMARY = 'full_meter_lgb127_hurdle_aligned67'
PILOT_SHA = 'b00d7f07b1016cd888193e3e37567e269b49baedd4f41ebcaa4dc84de93915d2'
PILOT_SCORE_SHA = '3f138a1f4b21d2afefddd2dfb52ca1860c2de1f96f473d9ab8a3c66a1c7ce22b'
METRIC_SHA = 'b25b098f1421a52561e9c8602eb527d1f36e644aeea0175e51fd12d4e177439e'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checked_file(path, expected):
    path = Path(path).resolve()
    metric.need(metric.file_sha(path) == expected, 'Changed input: '+str(path))
    return path


def align_components(meta, components, combined):
    expected = metric.META+['probability_positive','conditional_positive_log']
    metric.need(list(components.columns) == expected and len(components) == len(meta), 'Wrong component schema/rows')
    metric.need(components.original_row_id.is_unique, 'Duplicate component IDs')
    frame = components.sort_values('original_row_id').reset_index(drop=True)
    metric.need(frame[metric.META].equals(meta), 'Component row identities differ')
    p = frame.probability_positive.to_numpy(dtype='float64')
    mu = frame.conditional_positive_log.to_numpy(dtype='float64')
    metric.need(np.isfinite(p).all() and np.isfinite(mu).all() and ((p >= 0)&(p <= 1)).all(), 'Invalid component predictions')
    recomputed = np.maximum(p*mu, 0).astype('float32')
    np.testing.assert_array_equal(recomputed.astype('float64'), combined)
    return p, mu


def summarize(meta, raw, systems, probability):
    y, y64 = metric.log_targets(raw)
    metrics, groups, strata = {}, {}, []
    for name, prediction in systems.items():
        metrics[name], groups[name] = metric.error_metrics(meta, y, prediction, y64)
        error = prediction-y
        masks = {'zero':raw == 0, 'positive':raw > 0, **{f'meter_{m}':meta.meter.eq(m).to_numpy() for m in range(4)}}
        for label, mask in masks.items():
            n = int(mask.sum()); sse = float(np.sum(error[mask]**2))
            strata.append({'system':name, 'stratum':label, 'rows':n, 'sse':sse,
                           'rmsle':float(np.sqrt(sse/n)) if n else None})
    positive = (raw > 0).astype('float64')
    probability = np.asarray(probability, dtype='float64')
    metric.need(probability.shape == positive.shape and np.isfinite(probability).all() and
                ((probability >= 0)&(probability <= 1)).all(), 'Invalid probability vector')
    clipped = np.clip(probability, 1e-15, 1-1e-15)
    occurrence = {'brier':float(np.mean((probability-positive)**2)),
                  'binary_logloss':float(-np.mean(positive*np.log(clipped)+(1-positive)*np.log1p(-clipped))),
                  'observed_positive_fraction':float(positive.mean()), 'mean_predicted_positive_probability':float(probability.mean())}
    return metrics, groups, strata, occurrence


def score(completion_path, expected_sha, output):
    path = checked_file(completion_path, expected_sha); run = path.parent
    metric.need(run.is_relative_to(HERE/'runs'), 'Wrong hurdle run location')
    c = read(path)
    metric.need(c['status'] == 'COMPLETE_MATCHED_HURDLE_PREDICTIONS_PENDING_INDEPENDENT_SCORING' and
                c['real_model_fits'] == 16 and c['source_unchanged'] and c['outer_targets_read'] is False and
                c['sealed_test_accessed'] is False and c['origin'] == '2016-07-01', 'Hurdle predictions incomplete')
    checked_file(Path(metric.__file__), METRIC_SHA)
    expected = {str(path):expected_sha, **c['source_sha256'], str(Path(metric.__file__).resolve()):METRIC_SHA}
    metric.need(c['source_sha256'].get(str(Path(__file__).resolve())) == metric.file_sha(Path(__file__)), 'Scorer was not frozen before fitting')
    for item in c['artifacts']:
        p = metric.safe_child(run, item['path'])
        metric.need(p.stat().st_size == item['bytes'], 'Artifact size differs')
        expected[str(p)] = item['sha256']
    required_fits = {(m,h,p) for m in range(4) for h in ('occurrence','positive_log') for p in ('selector','refit')}
    actual_fits = [(x['meter'],x['head'],x['phase']) for x in c['fits']]
    metric.need(len(actual_fits) == 16 and set(actual_fits) == required_fits, 'Missing/duplicate head fits')
    rounds = {(x['meter'],x['head']):x['rounds'] for x in c['round_choices']}
    metric.need(len(c['round_choices']) == len(rounds) == 8, 'Missing/duplicate round choices')
    for fit in c['fits']:
        rp = Path(fit['receipt_path']).resolve()
        metric.need(rp.is_relative_to(run) and expected.get(str(rp)) == fit['receipt_sha256'], 'Uninventoried fit receipt')
        checked_file(rp, fit['receipt_sha256']); receipt = read(rp)
        metric.need(receipt['status'] == 'COMPLETED_HURDLE_HEAD' and receipt['phase'] == fit['phase'] and
                    receipt['head'] == fit['head'] and receipt['rounds'] == rounds[fit['meter'],fit['head']] and
                    receipt['restored_model_replay_passed'] and receipt['outer_labels_received'] is False and
                    receipt['cpu_threads'] == 2, 'Invalid completed head receipt')
        model = rp.parent/'model.txt'
        metric.need(expected.get(str(model)) == receipt['model_sha256'], 'Model/receipt hash differs')
    pilot_path = FORWARD_RUN/'pilot_july/completion_manifest.json'
    pilot_score_path = FORWARD_RUN/'continuation_supervisor_v1/scoring_pilot_july/scoring_receipt.json'
    checked_file(pilot_path, PILOT_SHA); checked_file(pilot_score_path, PILOT_SCORE_SHA)
    pilot, old_score = read(pilot_path), read(pilot_score_path)
    expected[str(pilot_path)] = PILOT_SHA; expected[str(pilot_score_path)] = PILOT_SCORE_SHA
    prepared_path = next(Path(p) for p in c['source_sha256'] if p.endswith('prepared/manifest.json') or p.endswith('prepared\\manifest.json'))
    checked_file(prepared_path, c['prepared_manifest_sha256'])
    prepared = read(prepared_path)
    metaitem = prepared['roles']['score_raw']['metadata']
    metapath = metric.safe_child(prepared_path.parent, metaitem['path'])
    expected[str(metapath)] = metaitem['sha256']
    for item in pilot['predictions']:
        expected[str(metric.safe_child(FORWARD_RUN, item['path']))] = item['sha256']
    rawpath = RESEARCH/'data_cache/dev_month07_08.parquet'
    expected[str(rawpath)] = pilot['source_sha256'][str(rawpath.resolve())]
    for p,h in expected.items(): checked_file(p,h)
    meta = metric.sorted_meta(pd.read_parquet(metapath, columns=metric.META), '2016-07-01')
    metric.need(len(c['predictions']) == 4 and {x['meter'] for x in c['predictions']} == set(range(4)), 'Incomplete meter predictions')
    parts = []
    for item in c['predictions']:
        p = Path(item['path']).resolve()
        metric.need(p.is_relative_to(run) and expected.get(str(p)) == item['sha256'], 'Uninventoried prediction')
        frame = pd.read_parquet(p)
        parts.append(metric.validate_partition(frame, item))
    systems = {PRIMARY:metric.align_prediction(meta, pd.concat(parts, ignore_index=True))}
    component_paths = [run/f'meter{m}_components.parquet' for m in range(4)]
    metric.need(all(str(p) in expected for p in component_paths), 'Uninventoried head predictions')
    probability, _ = align_components(meta, pd.concat([pd.read_parquet(p) for p in component_paths], ignore_index=True), systems[PRIMARY])
    for family in pilot['unique_families']:
        items = [x for x in pilot['predictions'] if x['family'] == family]
        metric.need(len(items) == 4 and {x['meter'] for x in items} == set(range(4)), 'Wrong reference roster')
        frames = [metric.validate_partition(pd.read_parquet(metric.safe_child(FORWARD_RUN,x['path'])),x) for x in items]
        systems[family] = metric.align_prediction(meta, pd.concat(frames, ignore_index=True))
    systems[metric.BLEND] = .5*systems['full_clock_lgb255']+.5*systems['full_clock_xgb10']
    # First target decode: every model, head, prediction and row identity is now authenticated.
    truth = pd.read_parquet(rawpath, columns=metric.TRUTH,
        filters=[('timestamp','>=',pd.Timestamp('2016-07-01')),('timestamp','<',pd.Timestamp('2016-09-01'))])
    metric.need(len(truth) == len(meta), 'Raw evaluation row count differs')
    truth = truth.sort_values('original_row_id').reset_index(drop=True)
    metric.need(truth[metric.META].equals(meta), 'Raw truth identities differ from fixed prediction rows')
    results, groups, strata, occurrence = summarize(meta, truth.meter_reading.to_numpy(), systems, probability)
    for family in (*pilot['unique_families'],metric.BLEND):
        metric.need(abs(results[family]['rmsle']-old_score['equal_origin_metrics'][family]['equal_origin_rmsle']) < 1e-12,
                    'Reference score does not reproduce completed July score')
    comparisons = {name:{'relative_rmsle_improvement_pct':100*(1-results[PRIMARY]['rmsle']/v['rmsle']),
                         'relative_macro_improvement_pct':100*(1-results[PRIMARY]['macro_building_meter_rmsle']/v['macro_building_meter_rmsle'])}
                   for name,v in results.items() if name != PRIMARY}
    for p,h in expected.items(): checked_file(p,h)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    for name, frame in groups.items(): frame.to_csv(output/(name+'_pair_errors.csv'), index=False)
    pd.DataFrame(strata).to_csv(output/'strata.csv', index=False)
    report = {'status':'PASS_COMPLETED_MATCHED_HURDLE_DEVELOPMENT_SCORING', 'origin':'2016-07-01',
        'completion_sha256':expected_sha, 'source_sha256':expected, 'script_sha256':metric.file_sha(Path(__file__)),
        'metrics':results, 'comparisons':comparisons, 'occurrence_diagnostics':occurrence,
        'checks':{'all_16_fits_complete':True,'all_rows_same_as_reference':True,'components_reproduce_combined_predictions':True,
                  'all_four_reference_system_scores_reproduced':True,'inputs_unchanged':True},
        'limits':['Previously inspected development data; not an untouched test or an automatic promotion.',
                  'Ordinary hurdle baseline, not a novel method. Total compute is not matched to one direct model.',
                  'Subgroup zero labels are used only after predictions; no oracle routing or threshold adjustment.',
                  'Class probability diagnostics do not by themselves establish calibrated probabilities.']}
    with (output/'scoring_receipt.json').open('x', encoding='utf8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'status':report['status'],'comparisons':comparisons},ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--completion',required=True)
    parser.add_argument('--sha256',required=True); parser.add_argument('--output',required=True)
    args = parser.parse_args(); score(args.completion,args.sha256,args.output)
