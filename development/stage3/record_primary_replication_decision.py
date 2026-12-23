"""Record the completed primary's negative replication decision, without refitting."""
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name('primary_replication_decision_v1.json')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    main_path = ROOT/'stage3/forward_validation_runner/runs/run_v1/continuation_supervisor_v1/scoring_first_seed/scoring_receipt.json'
    external_path = ROOT/'external_candidates/cu_bems/external_runs/run_v1/independent_scoring_v1/summary.json'
    review_path = ROOT/'external_candidates/cu_bems/completed_review_v1/review.json'
    cost_path = ROOT/'external_candidates/cu_bems/completed_review_v1/method_cost.csv'
    pins = {str(main_path):'65f3ceebdc7e29e5d33030214a5d7edda72e150401b5262e929ac96441d5e35d',
            str(external_path):'e9b95ccdec1fa2d68301cbb3f52ad3a9a892642a97619e2149aa3da9a6424328',
            str(review_path):'1bf2dbf10f15a0138374c3e205c7c6305f5d8f2041c447bcc2be73726d251f68',
            str(cost_path):sha(cost_path),str(Path(__file__).resolve()):sha(__file__)}
    assert all(sha(p) == h for p,h in pins.items())
    read = lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    m,e,r = read(main_path),read(external_path),read(review_path)
    assert m['complete'] and all(m['checks'].values()) and not m['admitted'] and not m['scientific_gate']['pass']
    assert e['status'] == 'EXTERNAL_ALL_ORIGINS_SCORED' and not e['numerical_guards']['passes_all_predeclared_numerical_guards']
    assert r['status'] == 'PASS_COMPLETED_EXTERNAL_AGGREGATE_AND_COST_REVIEW' and r['all_240_models_and_receipts_reauthenticated']
    mm = m['equal_origin_metrics']; primary,reference = m['primary'],m['reference']
    overall = {x['method']:x for x in r['overall']}
    cost = pd.read_csv(cost_path)
    totals = {}
    for name in ('reference','blend'):
        selected = cost.loc[cost.method.eq(name)]
        assert len(selected) == 4
        totals[name] = {'fit_operation_seconds_all_origins':float(selected.selector_plus_refit_operation_seconds.sum()),
                        'serialized_deployed_bytes_all_origins':int(selected.serialized_deployed_bytes.sum()),
                        'deployed_boosters_per_origin':int(selected.deployed_boosters.iloc[0])}
    relative = lambda c,b:100*(1-c/b)
    report = {
        'status':'FIXED_CAPACITY_BLEND_REJECTED_AS_PAPER_PRIMARY_AFTER_COMPLETED_REPLICATION',
        'source_sha256':pins,
        'candidate':'Preselected LGB255/XGB-depth10 equal clipped-log mixture',
        'original_ASHRAE':{
            'stage':'Three 62-day forward development origins, first seed only',
            'reference_equal_origin_rmsle':mm[reference]['equal_origin_rmsle'],
            'candidate_equal_origin_rmsle':mm[primary]['equal_origin_rmsle'],
            'relative_improvement_pct':relative(mm[primary]['equal_origin_rmsle'],mm[reference]['equal_origin_rmsle']),
            'gate_passed':False,'additional_seeds_started':False},
        'external_CU_BEMS':{
            'stage':'Four 62-day origins, three seeds, 240 completed fits, one independent building',
            'reference_equal_origin_rmsle_kw':overall['reference']['equal_origin_rmsle_kw'],
            'candidate_equal_origin_rmsle_kw':overall['blend']['equal_origin_rmsle_kw'],
            'relative_improvement_pct':r['primary_review']['relative_gain_pct'],
            'improved_origins':r['primary_review']['improved_origins'],
            'relative_improvement_ci95':e['comparisons']['blend_versus_reference']['relative_improvement_percent_ci95_percentile'],
            'gate_passed':False,'load_type_gains_pct':{k:v['relative_gain_pct'] for k,v in r['primary_review']['load_guards'].items()},
            'secondary_blend_native_MAE_gain_pct':relative(overall['blend']['equal_origin_mae_kw'],overall['reference']['equal_origin_mae_kw']),
            'secondary_blend_native_RMSE_gain_pct':relative(overall['blend']['equal_origin_rmse_kw'],overall['reference']['equal_origin_rmse_kw']),
            'seasonal_native_MAE_gain_vs_reference_pct':relative(overall['seasonal']['equal_origin_mae_kw'],overall['reference']['equal_origin_mae_kw']),
            'seasonal_native_RMSE_gain_vs_reference_pct':relative(overall['seasonal']['equal_origin_rmse_kw'],overall['reference']['equal_origin_rmse_kw']),
            'cost':totals,
            'blend_to_reference_fit_operation_ratio':totals['blend']['fit_operation_seconds_all_origins']/totals['reference']['fit_operation_seconds_all_origins'],
            'blend_to_reference_serialized_bytes_ratio':totals['blend']['serialized_deployed_bytes_all_origins']/totals['reference']['serialized_deployed_bytes_all_origins']},
        'decisions':[
            'Do not advance this fixed capacity/blend recipe as the claimed improved primary or allocate more seeds to rescue its failed original gate.',
            'Retain all original components, negative origins, external ablations, seasonal baseline and fixed primary identity. Do not replace the primary after seeing the results.',
            'Continue the already frozen aligned-weather, matched-hurdle and validation-support controls as diagnostic experiments. Success of a later variant cannot reverse these recorded failures.',
            'Further method development must address a demonstrated limitation and compare against the stronger LGB127 reference as well as a strict prior-history seasonal model.',
            'Native-unit MAE/RMSE and log-error rankings disagree. Report this tradeoff; do not rename a secondary favorable metric as the completed study primary.',
            'No final-test release, literature-superiority claim, Energy submission-ready claim, or new-algorithm claim is supported by these results.'
        ],
        'boundaries':[
            'Both studies condition on retrospective weather; neither proves operational performance with forecasts of future weather.',
            'The external bootstrap describes temporal uncertainty conditional on a single building and observed coverage, not generalization across buildings.',
            'Model operation times include serialization/prediction and do not measure electricity, carbon, or energy savings.',
            'The 2016 November-December final assessment and sealed 2017 data remain unaccessed for model scoring.'
        ],
        'new_model_fits':0,'new_raw_target_or_prediction_rows_read':0,
        'goal_achieved':False,'original_documents_and_all_prior_reports_preserved':True,
        'report_v5_status':'Historical 14:28 snapshot; it predates these completed failures and must not be presented as the current scientific conclusion.'}
    assert all(sha(p) == h for p,h in pins.items())
    with OUT.open('x',encoding='utf8') as f: json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'status':report['status'],'external_CU_BEMS':report['external_CU_BEMS']},ensure_ascii=False))


if __name__ == '__main__': main()
