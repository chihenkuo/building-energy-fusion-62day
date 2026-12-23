"""Authenticate completed development outputs and prepare scientific figures.

No fits, inference, bootstrap reruns or raw-target decoding. Original receipts
and score summaries remain immutable. This review does not promote a model.
"""
from pathlib import Path
from datetime import datetime
import csv, hashlib, json, math, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
OUT = P / 'completed_development_review_v1'
RELEASE_SHA = '837b15124f5a1fb5c51226424c06045baf2b6a434cb8c4f17b6997cdd85837d4'
FAMILIES = ['ConvTimeNet', 'TimeMAE_scratch', 'TimeMAE_SSL', 'TimeMAE_scratch400']
NAMES = {'ConvTimeNet':'ConvTimeNet', 'TimeMAE_scratch':'TimeMAE scratch (200)',
         'TimeMAE_SSL':'TimeMAE SSL (200 + 200)', 'TimeMAE_scratch400':'TimeMAE scratch (400)',
         'reference':'LightGBM reference', 'seasonal':'Weekly reference'}
COLORS = {'ConvTimeNet':'#B97732', 'TimeMAE_scratch':'#356E9A',
          'TimeMAE_SSL':'#78834B', 'TimeMAE_scratch400':'#AA667C',
          'reference':'#383838', 'seasonal':'#777777'}
verified = {}

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def verify(p, digest):
    p = str(Path(p).resolve())
    if p in verified:
        assert verified[p] == digest, 'Conflicting source pins'
        return
    assert sha(p) == digest, 'Changed artifact: ' + p
    verified[p] = digest
    if len(verified) % 50 == 0:
        print(json.dumps({'state':'AUTHENTICATING_COMPLETE_DEVELOPMENT_OUTPUTS',
                          'verified_unique_files':len(verified)}), flush=True)

def write_json(p, payload):
    with p.open('x', encoding='utf8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)

def write_csv(name, rows):
    with (OUT/name).open('x', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    assert not OUT.exists(), 'Preserve existing or partial review'
    verify(P/'release_v1.json', RELEASE_SHA)
    release=read(P/'release_v1.json')
    assert release['families']==FAMILIES and len(release['jobs'])==96
    for p,digest in release['pins'].items(): verify(p,digest)
    summary=read(P/'summary_v1.json')
    assert summary['status']=='COMPLETE_CONVTIMENET_TIMEMAE_TWO_DATASET_COMPARISON'
    assert summary['release_sha256']==RELEASE_SHA
    assert summary['completed_jobs']==96 and summary['real_supervised_model_fits']==192
    assert summary['real_SSL_fits']==48 and not summary['final_test_read']
    assert not summary['primary_promoted'] and not summary['novelty_claim']
    verify(P/'summary_v1.json',sha(P/'summary_v1.json'))
    predictions=read(P/'predictions_summary_v1.json')
    assert predictions['status']=='COMPLETE96_PAPER_MODEL_JOBS'
    assert predictions['completed_jobs']==predictions['planned_jobs']==96
    assert not predictions['outer_targets_read'] and predictions['release_sha256']==RELEASE_SHA
    verify(P/'predictions_summary_v1.json',sha(P/'predictions_summary_v1.json'))
    key=lambda j:(j['dataset'],j['origin'],j['family'],j['meter'])
    assert {key(j) for j in predictions['results']}=={key(j) for j in release['jobs']}
    training=[]
    for job in predictions['results']:
        assert job['status']=='COMPLETE' and job['returncode']==0
        folder=Path(job['path']);verify(folder/'result.json',job['result_sha256'])
        r=read(folder/'result.json')
        assert r['family']==job['family'] and r['meter']==job['meter']
        assert r['origin'][:10]==job['origin']
        assert not r['outer_target_values_read'] and not r['final_test_read']
        assert r['details']['checkpoint_reload_prediction_verified']
        assert not r['details']['observed_future_target_feedback']
        assert r['details']['future_covariates']==[]
        for path,digest in r['artifact_pins'].items():verify(path,digest)
        verify(folder/'predictions_with_fallback_required.parquet',r['prediction_sha256'])
        training.append({**{k:job[k] for k in ['dataset','origin','family','meter']},
                         'selected_steps':r['details']['selected_steps'],
                         'selection_seconds':r['details']['selection_seconds'],
                         'refit_seconds':r['details']['refit_seconds'],
                         'worker_wall_seconds':r['wall_seconds'],
                         'input_contract':'History only; no future exogenous inputs'})
    for path,digest in summary['score_pins'].items():verify(path,digest)
    rows=[];refs={}
    for origin in ['2016-06-01','2016-07-01','2016-08-01']:
        for family in FAMILIES:
            s=read(P/'main_scoring_v1'/f'{origin}_{family}'/'summary.json')
            assert s['status']=='COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING'
            assert s['origin']==origin and s['family']==family and not s['final_test_read']
            for path,digest in s['input_pins'].items():verify(path,digest)
            assert sha(P/'score_main.py')==s['scorer_sha256']
            m=s['metrics']['sequence_plus_fixed_fallback'];ref=s['metrics']['fixed_LGB127']
            for entry in [m,ref]:
                assert math.isclose(math.sqrt(entry['sse']/entry['rows']),entry['rmsle'],rel_tol=1e-12)
            assert m['rows']==ref['rows']==s['eligible_rows']+s['fallback_rows']
            assert math.isclose(s['relative_rmsle_gain_vs_LGB127'],1-m['rmsle']/ref['rmsle'],abs_tol=1e-12)
            rows.append(dict(dataset='ASHRAE development',origin=origin,model=family,
                             rmsle=m['rmsle'],observed_rows=m['rows'],target_scale='original mixed meter units'))
            if origin in refs:assert refs[origin]==ref
            else:refs[origin]=ref
    for origin,ref in refs.items():
        rows.append(dict(dataset='ASHRAE development',origin=origin,model='reference',
                         rmsle=ref['rmsle'],observed_rows=ref['rows'],target_scale='original mixed meter units'))
    external=read(P/'external_scoring_v1/summary.json')
    assert external['all96prediction_jobs_preceded_target_scoring']
    assert external['existing_reference_scores_replayed'] and external['physical_buildings']==1
    assert not external['final_test_read'] and not external['primary_promoted']
    per_path=P/'external_scoring_v1/per_origin_metrics.json'
    verify(per_path,sha(per_path));per=read(per_path)
    expected_origins=['2019-01-01','2019-04-01','2019-07-01','2019-10-01']
    for model,entries in per.items():
        assert model in FAMILIES+['reference','seasonal']
        assert [s['origin'] for s in entries]==expected_origins
        actual=statistics.mean(s['rmsle_kw'] for s in entries)
        assert math.isclose(actual,external['equal_origin_metrics'][model]['equal_origin_rmsle_kw'],rel_tol=1e-12)
        for i,s in enumerate(entries):
            assert s['n']==per['reference'][i]['n']
            assert s['n']+s['missing_target_rows']==s['metadata_rows']
            rows.append(dict(dataset='CU-BEMS development',origin=s['origin'],model=model,
                             rmsle=s['rmsle_kw'],observed_rows=s['n'],target_scale='kW'))
    assert len(rows)==39
    means=[];contrasts=[]
    datasets=['ASHRAE development','CU-BEMS development']
    for dataset in datasets:
        models=FAMILIES+['reference']+(['seasonal'] if dataset==datasets[1] else [])
        for model in models:
            group=[r for r in rows if r['dataset']==dataset and r['model']==model]
            means.append(dict(dataset=dataset,model=model,equal_origin_rmsle=statistics.mean(r['rmsle'] for r in group),origin_count=len(group)))
        for candidate in ['TimeMAE_SSL','TimeMAE_scratch400']:
            cand=next(r['equal_origin_rmsle'] for r in means if r['dataset']==dataset and r['model']==candidate)
            control=next(r['equal_origin_rmsle'] for r in means if r['dataset']==dataset and r['model']=='TimeMAE_scratch')
            contrasts.append(dict(dataset=dataset,candidate=candidate,control='TimeMAE_scratch',
                                  candidate_rmsle=cand,control_rmsle=control,gain_percent=100*(control-cand)/control,
                                  uncertainty='No interval computed for this direct contrast'))
    OUT.mkdir()
    write_csv('all39_origin_scores.csv',rows);write_csv('all11_equal_origin_scores.csv',means)
    write_csv('all4_direct_timemae_contrasts.csv',contrasts);write_csv('all96_training_details.csv',training)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                         'axes.linewidth':0.8,'savefig.facecolor':'white'})
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.8),layout='constrained')
    for ax,dataset in zip(axes,datasets):
        models=FAMILIES+['reference']+(['seasonal'] if dataset==datasets[1] else [])
        for y,model in enumerate(models):
            vals=[r['rmsle'] for r in rows if r['dataset']==dataset and r['model']==model]
            offsets=[-.13,0,.13] if len(vals)==3 else [-.15,-.05,.05,.15]
            ax.scatter(vals,[y+o for o in offsets],s=24,facecolors='none',edgecolors=COLORS[model],linewidths=1)
            avg=statistics.mean(vals)
            ax.scatter([avg],[y],s=48,marker='D',color=COLORS[model],edgecolors='#333333',linewidths=.5,zorder=4)
        ax.set_yticks(range(len(models)),[NAMES[x] for x in models]);ax.invert_yaxis()
        ax.set_xlabel('RMSLE (lower is better)');ax.set_title(dataset,loc='left',fontsize=10)
        ax.grid(axis='x',color='#E5E5E5',linewidth=.6);ax.set_axisbelow(True)
        ref=next(r['equal_origin_rmsle'] for r in means if r['dataset']==dataset and r['model']=='reference')
        ax.axvline(ref,color='#555555',ls='--',lw=.8)
    save_figure(fig,'development_convtimenet_timemae_scores')
    fig,axes=plt.subplots(1,2,figsize=(8.2,2.8),layout='constrained')
    labels=['SSL vs scratch 200','Scratch 400 vs scratch 200']
    all_gains=[]
    for ax,dataset in zip(axes,datasets):
        for y,candidate in enumerate(['TimeMAE_SSL','TimeMAE_scratch400']):
            by_origin={(r['origin'],r['model']):r['rmsle'] for r in rows if r['dataset']==dataset}
            origins=sorted({r['origin'] for r in rows if r['dataset']==dataset})
            vals=[100*(by_origin[(o,'TimeMAE_scratch')]-by_origin[(o,candidate)])/by_origin[(o,'TimeMAE_scratch')] for o in origins]
            all_gains.extend(vals)
            offsets=[-.13,0,.13] if len(vals)==3 else [-.15,-.05,.05,.15]
            ax.scatter(vals,[y+o for o in offsets],s=24,facecolors='none',edgecolors=COLORS[candidate],linewidths=1)
            gain=next(r['gain_percent'] for r in contrasts if r['dataset']==dataset and r['candidate']==candidate)
            all_gains.append(gain);ax.scatter([gain],[y],s=48,marker='D',color=COLORS[candidate],edgecolors='#333333',linewidths=.5)
            ax.annotate(f'{gain:+.2f}%',(gain,y),xytext=(0,12),textcoords='offset points',ha='center',fontsize=8)
        ax.set_yticks([0,1],labels);ax.set_ylim(1.45,-.45)
        ax.set_title(dataset,loc='left',fontsize=10);ax.axvline(0,color='#555555',ls='--',lw=.8)
        ax.set_xlabel('Relative RMSLE improvement (%)');ax.grid(axis='x',color='#E5E5E5',lw=.6);ax.set_axisbelow(True)
    lo=min([0]+all_gains);hi=max([0]+all_gains);pad=max((hi-lo)*.15,1)
    for ax in axes:ax.set_xlim(lo-pad,hi+pad)
    save_figure(fig,'development_timemae_ssl_budget_contrasts')
    captions={
      'development_convtimenet_timemae_scores':
      'Completed ConvTimeNet and TimeMAE configurations across three ASHRAE and four CU-BEMS development origins. Open circles show individual origins; filled diamonds show equal-origin mean RMSLE, and dashed lines mark the paired LightGBM reference. Dataset scales differ; ASHRAE retains original mixed meter units and CU-BEMS uses kW targets. These configurations use historical inputs only, whereas the tree reference can receive conditional future weather. All 96 forecasts and checkpoint replays preceded scoring. Single-seed, finite-budget results do not isolate architecture or establish independent accuracy. No uncertainty interval is displayed.',
      'development_timemae_ssl_budget_contrasts':
      'Direct TimeMAE SSL and supervised-budget comparisons against the 200-step scratch arm. Positive values favor the first arm. Open circles show origin-specific gains; filled diamonds and annotations compare equal-origin mean RMSLE, rather than averaging origin gains. Panels share a percentage scale. SSL uses 200 additional self-supervised steps per selector and refit; the 400-step scratch arm approximately controls the total update budget, but does not match wall time or FLOPs, and early stopping reduces actual supervised updates. No paired interval has been computed for these direct contrasts. All outcomes are development evidence.'}
    write_json(OUT/'captions.json',captions)
    for path,digest in verified.items():assert sha(path)==digest,'Source changed during review'
    outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}
    write_json(OUT/'manifest.json',dict(status='AUTHENTICATED_COMPLETE_DEVELOPMENT_FIGURES_PENDING_VISUAL_QA_AND_MANUSCRIPT_INTEGRATION',
        time=datetime.now().astimezone().isoformat(),source_pins=verified,outputs=outputs,
        source_code_sha256=sha(__file__),prediction_jobs=96,origin_score_cells=39,equal_origin_cells=11,
        direct_contrasts=4,training_receipts=96,independently_replayed_model_inference=False,
        independently_redecoded_targets=False,bootstrap_rerun=False,model_fits=0,
        independent_year_accuracy=False,primary_method_changed=False,
        visual_qa_complete=False,manuscript_updated=False))
    print(json.dumps({'state':'COMPLETE_AUTHENTICATED_DEVELOPMENT_REVIEW_PENDING_VISUAL_QA',
                      'output':str(OUT),'unique_verified_files':len(verified),'means':means,'contrasts':contrasts}),flush=True)

def save_figure(fig,name):
    for ext in ['png','svg','pdf']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=300)
    plt.close(fig)

if __name__=='__main__':main()
