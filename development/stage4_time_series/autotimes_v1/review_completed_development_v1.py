"""Review the fixed AutoTimes comparison after all72 jobs and scoring complete.

No fitting, inference, target decoding, bootstrap, or model promotion. Direct
GPT2 control contrasts use existing point estimates, without borrowed intervals.
"""
from pathlib import Path
from datetime import datetime
import csv,hashlib,json,math,statistics

P=Path(__file__).resolve().parent
OUT=P/'completed_development_review_v1'
RELEASE_SHA='cd73e4505879298d4fade3fc6dc8fa3dd799e570fde4adefbb716864b8128891'
FAMILIES=['AutoTimes_GPT2','AutoTimes_RandomFrozen','AutoTimes_NoLM']
MAIN_ORIGINS=['2016-06-01','2016-07-01','2016-08-01']
CU_ORIGINS=['2019-01-01','2019-04-01','2019-07-01','2019-10-01']
verified={}

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def verify(p,digest):
    p=str(Path(p).resolve())
    if p in verified:
        assert verified[p]==digest,'Conflicting pins';return
    assert sha(p)==digest,'Changed artifact: '+p
    verified[p]=digest
    if len(verified)%50==0:print(json.dumps(dict(state='AUTHENTICATING_COMPLETED_AUTOTIMES',files=len(verified))),flush=True)
def write_json(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def write_csv(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    # A live run is not a completed comparison. Never create a partial output.
    if not (P/'summary_v1.json').exists():
        print(json.dumps(dict(status='WAIT_COMPLETED72_AUTOTIMES_AND_EXISTING_SCORING',
            output_created=False,targets_decoded=False,models_fitted=0)),flush=True);return
    assert not OUT.exists(),'Preserve existing or partial review'
    summary=read(P/'summary_v1.json')
    assert summary['status']=='COMPLETE_AUTOTIMES_TWO_DATASET_COMPARISON'
    assert summary['completed_jobs']==72 and summary['real_supervised_model_fits']==144 and summary['real_SSL_fits']==0
    assert summary['release_sha256']==RELEASE_SHA
    assert not any(summary[k] for k in ['final_test_read','primary_promoted','novelty_claim'])
    verify(P/'release_v1.json',RELEASE_SHA);release=read(P/'release_v1.json')
    assert release['families']==FAMILIES and len(release['jobs'])==72
    for p,digest in release['pins'].items():verify(p,digest)
    for name in ['summary_v1.json','predictions_summary_v1.json']:verify(P/name,sha(P/name))
    pred=read(P/'predictions_summary_v1.json')
    assert pred['status']=='COMPLETE72_AUTOTIMES_JOBS' and pred['completed_jobs']==pred['planned_jobs']==72
    assert pred['release_sha256']==RELEASE_SHA and not pred['outer_targets_read']
    key=lambda j:(j['dataset'],j['origin'],j['family'],j['meter'])
    assert len({key(j) for j in pred['results']})==72
    assert {key(j) for j in pred['results']}=={key(j) for j in release['jobs']}
    import pyarrow.parquet as pq
    training=[];footer_checks=[]
    for job in pred['results']:
        assert job['status']=='COMPLETE' and job['returncode']==0
        folder=Path(job['path']);verify(folder/'result.json',job['result_sha256'])
        r=read(folder/'result.json');details=r['details']
        assert r['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING'
        assert r['family']==job['family'] and r['meter']==job['meter'] and r['origin'][:10]==job['origin']
        assert not r['outer_target_values_read'] and not r['final_test_read']
        assert details['checkpoint_reload_prediction_verified'] and details['checkpoint_reload_max_abs_difference']==0
        assert not details['observed_future_target_feedback']
        assert details['future_covariates']==details['historical_covariates']==[]
        assert details['forecast_horizon_hours']==1488 and details['recursive_token_hours']==96 and details['recursive_steps']==16
        assert 0<int(details['selected_steps'])<=200
        for p,digest in r['artifact_pins'].items():verify(p,digest)
        prediction=folder/'predictions_with_fallback_required.parquet';verify(prediction,r['prediction_sha256'])
        allrows=pq.read_metadata(prediction).num_rows
        fullrows=pq.read_metadata(folder/'full_eligible_horizons.parquet').num_rows
        assert allrows==r['all_rows']==r['eligible_rows']+r['fallback_required_rows']
        assert fullrows==int(details['forecast_series'])*1488
        footer_checks.append(dict(**{k:job[k] for k in ['dataset','origin','family','meter']},
            prediction_rows=allrows,full_eligible_horizon_rows=fullrows,
            forecast_series=details['forecast_series'],values_decoded=False))
        training.append(dict(**{k:job[k] for k in ['dataset','origin','family','meter']},
            selected_steps=details['selected_steps'],selection_seconds=details['selection_seconds'],
            refit_seconds=details['refit_seconds'],prediction_seconds=details['prediction_seconds'],
            worker_wall_seconds=r['wall_seconds'],parameter_count=details['parameter_count'],
            checkpoint_reload_max_abs_difference=details['checkpoint_reload_max_abs_difference'],
            input_contract='Energy history only; recursive predictions; no timestamp embeddings',
            adaptation=details['adaptation']))
    for p,digest in summary['score_pins'].items():verify(p,digest)
    assert len(summary['score_pins'])==10
    rows=[];references={}
    for origin in MAIN_ORIGINS:
        for family in FAMILIES:
            p=P/'main_scoring_v1'/f'{origin}_{family}'/'summary.json'
            assert str(p.resolve()) in summary['score_pins']
            s=read(p)
            assert s['status']=='COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING'
            assert s['family']==family and s['origin']==origin
            assert not any(s[k] for k in ['final_test_read','primary_promoted','novelty_claim'])
            for path,digest in s['input_pins'].items():verify(path,digest)
            assert sha(P/'score_main.py')==s['scorer_sha256']
            m=s['metrics']['sequence_plus_fixed_fallback'];ref=s['metrics']['fixed_LGB127']
            for metric in [m,ref]:
                assert math.isclose(math.sqrt(metric['sse']/metric['rows']),metric['rmsle'],rel_tol=1e-12)
            assert m['rows']==ref['rows']==s['eligible_rows']+s['fallback_rows']
            assert math.isclose(s['relative_rmsle_gain_vs_LGB127'],1-m['rmsle']/ref['rmsle'],abs_tol=1e-12)
            rows.append(dict(dataset='ASHRAE development',origin=origin,model=family,rmsle=m['rmsle'],
                observed_rows=m['rows'],target_scale='original mixed meter units'))
            if origin in references:assert references[origin]==ref
            else:references[origin]=ref
    for origin,ref in references.items():
        rows.append(dict(dataset='ASHRAE development',origin=origin,model='reference',rmsle=ref['rmsle'],
            observed_rows=ref['rows'],target_scale='original mixed meter units'))
    external=read(P/'external_scoring_v1/summary.json')
    assert external['status']=='COMPLETE_EXTERNAL_AUTOTIMES_REPLICATION'
    assert external['all72prediction_jobs_preceded_target_scoring'] and external['existing_reference_scores_replayed']
    assert external['physical_buildings']==1 and not external['final_test_read'] and not external['primary_promoted']
    perpath=P/'external_scoring_v1/per_origin_metrics.json';verify(perpath,sha(perpath));per=read(perpath)
    assert set(per)==set(FAMILIES+['reference','seasonal'])
    for model,entries in per.items():
        assert [e['origin'] for e in entries]==CU_ORIGINS
        assert math.isclose(statistics.mean(e['rmsle_kw'] for e in entries),
            external['equal_origin_metrics'][model]['equal_origin_rmsle_kw'],rel_tol=1e-12)
        for i,e in enumerate(entries):
            assert e['n']==per['reference'][i]['n'] and e['n']+e['missing_target_rows']==e['metadata_rows']
            rows.append(dict(dataset='CU-BEMS development',origin=e['origin'],model=model,rmsle=e['rmsle_kw'],
                observed_rows=e['n'],target_scale='kW'))
    assert len(rows)==32
    means=[];contrasts=[]
    for dataset in ['ASHRAE development','CU-BEMS development']:
        models=FAMILIES+['reference']+(['seasonal'] if dataset.startswith('CU') else [])
        for model in models:
            group=[r for r in rows if r['dataset']==dataset and r['model']==model]
            means.append(dict(dataset=dataset,model=model,equal_origin_rmsle=statistics.mean(r['rmsle'] for r in group),
                origin_count=len(group)))
        candidate=next(r['equal_origin_rmsle'] for r in means if r['dataset']==dataset and r['model']=='AutoTimes_GPT2')
        for control in FAMILIES[1:]:
            baseline=next(r['equal_origin_rmsle'] for r in means if r['dataset']==dataset and r['model']==control)
            contrasts.append(dict(dataset=dataset,candidate='AutoTimes_GPT2',control=control,
                candidate_rmsle=candidate,control_rmsle=baseline,gain_percent=100*(baseline-candidate)/baseline,
                uncertainty='No paired interval for this direct pretrained-backbone contrast'))
    assert len(means)==9 and len(contrasts)==4
    # Authenticate the ordering enforced by the frozen producer, without rerunning scoring.
    assert (P/'predictions_summary_v1.json').stat().st_mtime<min(Path(p).stat().st_mtime for p in summary['score_pins'])
    for p,digest in verified.items():assert sha(p)==digest,'Source changed during review'
    OUT.mkdir()
    for name,data in [('all32_origin_scores.csv',rows),('all9_equal_origin_scores.csv',means),
            ('all4_direct_gpt2_control_contrasts.csv',contrasts),('all72_training_details.csv',training)]:write_csv(name,data)
    write_json(OUT/'all72_parquet_footer_checks.json',footer_checks)
    outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}
    write_json(OUT/'manifest.json',dict(status='AUTHENTICATED_COMPLETE_AUTOTIMES_DEVELOPMENT_PENDING_FIGURES_AND_MANUSCRIPT',
        time=datetime.now().astimezone().isoformat(),source_pins=verified,outputs=outputs,code_sha256=sha(__file__),
        prediction_jobs=72,supervised_fits_in_original_batch=144,origin_score_cells=32,equal_origin_cells=9,direct_contrasts=4,
        original_checkpoint_replay_authenticated=True,independently_reperformed_model_inference=False,
        independently_redecoded_targets=False,bootstrap_rerun=False,models_fitted_by_review=0,
        independent_year_accuracy=False,primary_method_changed=False,visual_qa_complete=False,manuscript_updated=False,
        limitations=['Previously exposed development origins; ASHRAE windows overlap and CU-BEMS represents one building.',
            'Same maximum supervised updates do not equate selected steps, wall time or FLOPs.',
            'Author GPT2 adaptation omits timestamps and uses masked outer scaling, unmasked inner normalization and constant learning rate.',
            'No direct-control confidence intervals were computed; comparisons with the tree cannot supply them.',
            'Tree reference may use conditional future weather; three AutoTimes arms receive energy history only.',
            'Concurrent GPU workloads prevent interpreting recorded wall times as a controlled efficiency benchmark.']))
    print(json.dumps(dict(status='COMPLETE_AUTHENTICATED_AUTOTIMES_DEVELOPMENT_REVIEW',output=str(OUT),
        authenticated_files=len(verified),means=means,contrasts=contrasts),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
