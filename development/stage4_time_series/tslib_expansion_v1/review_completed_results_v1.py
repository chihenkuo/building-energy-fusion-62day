"""Authenticate all120 completed jobs and export full development comparisons.

Reconciles stored scores and group arithmetic; does not rescore raw labels,
change any model, select a winner, or claim independent-test performance.
"""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import math
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import fitz
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'completed_development_review_v2'
RELEASE_SHA = '33529214f7c96421e0c5ccd0e2cc107c9367243d7029d5a6ea1b839246ebff30'
FAMILIES = ['TimeXer', 'iTransformer', 'TimeMixer', 'TSMixer', 'TiDE']
MAIN_ORIGINS = ['2016-06-01', '2016-07-01', '2016-08-01']
CU_ORIGINS = ['2019-01-01', '2019-04-01', '2019-07-01', '2019-10-01']


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    need(not OUT.exists(), 'Never overwrite a completed review')
    summary_path = ROOT / 'summary_v1.json'
    if not summary_path.is_file():
        print('WAIT_COMPLETE_TWO_DATASET_SCORING_NO_REVIEW_OUTPUT', flush=True)
        return
    summary = read(summary_path)
    need(summary['status'] == 'COMPLETE_FIVE_TSLIB_MODELS_TWO_DATASET_COMPARISON', 'Incomplete comparison')
    need(summary['completed_jobs'] == 120 and summary['real_model_fits'] == 240, 'Wrong fixed budget')
    need(summary['final_test_read'] is False and summary['primary_promoted'] is False, 'Wrong evaluation scope')
    release_path = ROOT / 'release_v1.json'
    need(sha(release_path) == summary['release_sha256'] == RELEASE_SHA, 'Changed release')
    release = read(release_path)
    predictions_path = ROOT / 'predictions_summary_v1.json'
    completed = read(predictions_path)
    need(completed['status'] == 'COMPLETE120_TSLIB_EXPANSION_JOBS' and completed['completed_jobs'] == 120,
         'Incomplete prediction population')
    pins = dict(release['pins'])
    pins.update(summary['score_pins'])
    pins.update({str(p):sha(p) for p in [summary_path, release_path, predictions_path, Path(__file__)]})
    expected = {('main', o, f, m) for o in MAIN_ORIGINS for f in FAMILIES for m in range(4)}
    expected |= {('external', o, f, m) for o in CU_ORIGINS for f in FAMILIES for m in range(3)}
    keys = [(x['dataset'], x['origin'], x['family'], x['meter']) for x in completed['results']]
    need(len(keys) == 120 and set(keys) == expected, 'Wrong or duplicated job roster')
    fit_rows = []
    for item in completed['results']:
        need(item['status'] == 'COMPLETE', 'Incomplete fixed job')
        folder = Path(item['path'])
        path = folder / 'result.json'
        receipt = read(path)
        need(sha(path) == item['result_sha256'], 'Changed training receipt')
        need(receipt['family'] == item['family'] and receipt['meter'] == item['meter'], 'Wrong receipt identity')
        need(pd.Timestamp(receipt['origin']) == pd.Timestamp(item['origin']), 'Wrong receipt origin')
        need(receipt['outer_target_values_read'] is False, 'Target feedback in fit')
        detail = receipt['details']
        need(detail['checkpoint_reload_prediction_verified'] and not detail['observed_future_target_feedback'],
             'Unverified prediction/model boundary')
        need(detail['direct_horizon_hours'] == 1488 and detail['selected_steps'] <= 200, 'Changed horizon/budget')
        for p, digest in receipt['artifact_pins'].items():
            need(p not in pins or pins[p] == digest, 'Conflicting source pin')
            pins[p] = digest
        pins[str(path)] = item['result_sha256']
        pins[str(folder / 'predictions_with_fallback_required.parquet')] = receipt['prediction_sha256']
        need(detail['checkpoint_reload_max_abs_difference'] == 0., 'Stored reload differs')
        need((len(detail['future_covariates']) == 10 if item['family'] == 'TiDE' else detail['future_covariates'] == []), 'Changed information contract')
        fit_rows.append({k:item[k] for k in ['dataset','origin','family','meter']} |
                        dict(selected_steps=detail['selected_steps'], cap_hit=(detail['selected_steps'] == 200),
                             implementation=detail['implementation'],
                             checkpoint_reload_max_abs_difference=detail['checkpoint_reload_max_abs_difference'],
                             parameter_count=detail['parameter_count'], future_covariates=';'.join(detail['future_covariates'])))
    rows, means, arithmetic_checks = [], {}, 0
    for family in FAMILIES:
        for origin in MAIN_ORIGINS:
            folder = ROOT / 'main_scoring_v1' / f'{origin}_{family}'
            report = read(folder / 'summary.json')
            need(report['status'] == 'COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING', 'Missing main score')
            need(report['family'] == family and report['origin'] == origin, 'Wrong main score identity')
            pins.update(report['input_pins'])
            need(report['scorer_sha256'] == sha(ROOT / 'score_main.py'), 'Changed main scorer')
            strata = pd.read_csv(folder / 'strata.csv', float_precision='round_trip')
            pins[str(folder / 'strata.csv')] = sha(folder / 'strata.csv')
            for system in ['sequence_plus_fixed_fallback', 'fixed_LGB127']:
                metric = report['metrics'][system]
                group_path = folder / (system + '_groups.csv')
                groups = pd.read_csv(group_path, float_precision='round_trip')
                pins[str(group_path)] = sha(group_path)
                need(int(groups.n.sum()) == metric['rows'], 'Group population differs')
                np.testing.assert_allclose(groups.sse.sum(), metric['sse'], rtol=1e-12)
                np.testing.assert_allclose(math.sqrt(groups.sse.sum()/groups.n.sum()), metric['rmsle'], rtol=1e-12)
                np.testing.assert_allclose(np.sqrt(groups.sse/groups.n).mean(), metric['macro_stream_rmsle'], rtol=1e-12)
                selected = strata.loc[strata.system.eq(system)].set_index('stratum')
                for partitions in [['zero','positive'], ['sequence_eligible','fallback'], ['meter0','meter1','meter2','meter3'], ['horizon_days1_7','horizon_days8_28','horizon_days29_62']]:
                    need(int(selected.loc[partitions,'rows'].sum()) == metric['rows'], 'Stratum population differs')
                    np.testing.assert_allclose(selected.loc[partitions,'sse'].sum(), metric['sse'], rtol=1e-12)
                arithmetic_checks += 7
                method = family if system == 'sequence_plus_fixed_fallback' else 'direct_LGB127'
                row = dict(dataset='ASHRAE development', origin=origin, method=method,
                           rmsle=metric['rmsle'], observed_rows=metric['rows'], target_scale='original mixed meter units')
                if not any(x['dataset']==row['dataset'] and x['origin']==origin and x['method']==method for x in rows):
                    rows.append(row)
                else:
                    prior = next(x for x in rows if x['dataset']==row['dataset'] and x['origin']==origin and x['method']==method)
                    need(prior == row, 'Reference differs between paired family scorers')
    cu_folder = ROOT / 'external_scoring_v1'
    cu_path = cu_folder / 'per_origin_metrics.json'
    cu = read(cu_path); cu_summary = read(cu_folder / 'summary.json')
    need(cu_summary['status'] == 'COMPLETE_EXTERNAL_TSLIB_EXPANSION_REPLICATION', 'Missing complete CU comparison')
    need(cu_summary['existing_reference_scores_replayed'] and cu_summary['all120prediction_jobs_preceded_target_scoring'],
         'Missing paired reference/barrier evidence')
    pins[str(cu_path)] = sha(cu_path)
    for original, method in [('reference','direct_LGB127'), ('seasonal','weekly_28d'), *[(f,f) for f in FAMILIES]]:
        records = cu[original]
        need(len(records) == 4 and {x['origin'] for x in records} == set(CU_ORIGINS), 'Wrong CU origin population')
        for metric in records:
            streams = list(metric['per_stream'].values())
            need(sum(x['n'] for x in streams) == metric['n'], 'CU stream count differs')
            for group_key in ['per_stream', 'per_load_type', 'per_floor']:
                groups = list(metric[group_key].values())
                need(sum(x['n'] for x in groups) == metric['n'], 'CU grouped population differs')
                for key in ['rmsle_kw', 'rmse_kw']:
                    value = math.sqrt(sum(x['n'] * x[key]**2 for x in groups) / metric['n'])
                    np.testing.assert_allclose(value, metric[key], rtol=1e-11)
                np.testing.assert_allclose(sum(x['n']*x['mae_kw'] for x in groups)/metric['n'], metric['mae_kw'], rtol=1e-11)
                arithmetic_checks += 4
            np.testing.assert_allclose(np.mean([x['rmsle_kw'] for x in streams]), metric['macro_stream_rmsle_kw'], rtol=1e-11)
            arithmetic_checks += 1
            need(np.isfinite(metric['rmsle_kw']) and metric['n'] > 0, 'Invalid stored CU metric')
            rows.append(dict(dataset='CU-BEMS development', origin=metric['origin'], method=method,
                             rmsle=metric['rmsle_kw'], observed_rows=metric['n'], target_scale='kW'))
        np.testing.assert_allclose(np.mean([x['rmsle_kw'] for x in records]),
                                   cu_summary['equal_origin_metrics'][original]['equal_origin_rmsle_kw'], rtol=1e-13)
        arithmetic_checks += 1
    need(len(rows) == 46, 'Missing full46 model-origin records')
    frame = pd.DataFrame(rows)
    for dataset in frame.dataset.unique():
        means[dataset] = {method:float(part.rmsle.mean()) for method,part in frame.loc[frame.dataset.eq(dataset)].groupby('method')}
        base = means[dataset]['direct_LGB127']
        means[dataset]['relative_gain_pct_vs_LGB127'] = {f:100*(base-means[dataset][f])/base for f in FAMILIES}
    for p, digest in pins.items():
        need(sha(p) == digest, 'Changed completed evidence: '+p)
    OUT.mkdir()
    frame.to_csv(OUT / 'per_origin_rmsle.csv', index=False)
    pd.DataFrame(fit_rows).to_csv(OUT / 'fit_budget_and_reload.csv', index=False)

    mean_rows=[]
    for dataset,part in frame.groupby('dataset',sort=False):
        reference=float(part.loc[part.method.eq('direct_LGB127'),'rmsle'].mean())
        for method,group in part.groupby('method',sort=False):
            value=float(group.rmsle.mean())
            mean_rows.append(dict(dataset=dataset,method=method,origins=len(group),equal_origin_rmsle=value,
                relative_gain_pct_vs_LGB127=100*(reference-value)/reference,
                min_origin_rmsle=float(group.rmsle.min()),max_origin_rmsle=float(group.rmsle.max())))
    pd.DataFrame(mean_rows).to_csv(OUT/'equal_origin_comparison.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
        'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    colors=['#19698B','#B5641E','#7A698D','#79814D']
    markers=['o','s','^','v']
    exported=[]
    def export(fig,name):
        stem=OUT/name
        for ext in ['png','svg','pdf']:
            path=stem.with_suffix('.'+ext);fig.savefig(path,dpi=600,facecolor='white');exported.append(path)
        fig.savefig(OUT/(name+'_preview.png'),dpi=150,facecolor='white')
        fig.savefig(OUT/(name+'_page_width.png'),dpi=200,facecolor='white')
        plt.close(fig)
        with Image.open(stem.with_suffix('.png')) as im:
            need(min(im.info['dpi'])>599,'PNG resolution too low')
        with Image.open(OUT/(name+'_preview.png')) as im:
            im.convert('L').save(OUT/(name+'_grayscale_preview.png'))
        need(len(ET.parse(stem.with_suffix('.svg')).getroot().findall('.//{http://www.w3.org/2000/svg}text'))>10,'SVG not editable')
        with fitz.open(stem.with_suffix('.pdf')) as pdf:
            need(len(pdf)==1 and not pdf[0].get_images(),'PDF not vector')
            need(pdf[0].get_fonts() and all(pdf.extract_font(x[0])[3] for x in pdf[0].get_fonts()),'PDF fonts not embedded')
    fig,axes=plt.subplots(1,2,figsize=(6.6,4.6))
    for index,(ax,dataset,origins) in enumerate(zip(axes,['ASHRAE development','CU-BEMS development'],[MAIN_ORIGINS,CU_ORIGINS])):
        methods=['direct_LGB127']+FAMILIES+(['weekly_28d'] if index else [])
        offsets=np.linspace(-.22,.22,len(origins))
        for i,origin in enumerate(origins):
            vals=frame.loc[frame.dataset.eq(dataset)&frame.origin.eq(origin)].set_index('method').loc[methods,'rmsle']
            ax.scatter(vals,np.arange(len(methods))+offsets[i],s=25,marker=markers[i],c=colors[i],
                linewidths=.6,label=pd.Timestamp(origin).strftime('%b %Y'),zorder=3)
        vals=[means[dataset][m] for m in methods]
        ax.scatter(vals,np.arange(len(methods)),s=42,marker='D',facecolor='none',edgecolor='#202020',
                   linewidth=1.1,label='Equal-origin mean',zorder=4)
        ax.set_yticks(np.arange(len(methods)),['LightGBM']+FAMILIES+(['Weekly 28d'] if index else []))
        ax.invert_yaxis();ax.set_ylim(len(methods)-.55,-.55)
        ax.set_xlim(0,max(frame.loc[frame.dataset.eq(dataset),'rmsle'])*1.12)
        ax.set_title(f'({chr(97+index)}) '+('ASHRAE' if index==0 else 'CU-BEMS'),loc='left',fontsize=10)
        ax.set_xlabel('RMSLE (lower is better)',fontsize=9); ax.grid(axis='x',color='#D9DDE1',lw=.5)
        ax.tick_params(axis='both',labelsize=8.5)
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.22),ncol=2,frameon=False,fontsize=8,handletextpad=.45,
                  columnspacing=.8,borderaxespad=0)
    fig.text(.5,.015,'Fixed-budget development only; panel units and scales differ.',ha='center',fontsize=8)
    fig.subplots_adjust(left=.13,right=.98,top=.88,bottom=.35,wspace=.58)
    export(fig,'five_models_complete_origin_comparison')
    gain_rows=[]
    columns=[('ASHRAE development',o) for o in MAIN_ORIGINS]+[('CU-BEMS development',o) for o in CU_ORIGINS]
    matrix=np.empty((5,7))
    for j,(dataset,origin) in enumerate(columns):
        part=frame.loc[frame.dataset.eq(dataset)&frame.origin.eq(origin)].set_index('method')
        reference=part.loc['direct_LGB127','rmsle']
        for i,family in enumerate(FAMILIES):
            v=100*(reference-part.loc[family,'rmsle'])/reference;matrix[i,j]=v
            gain_rows.append(dict(dataset=dataset,origin=origin,family=family,relative_gain_pct_vs_LGB127=v))
    pd.DataFrame(gain_rows).to_csv(OUT/'paired_origin_relative_gain.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.6,3.6))
    bound=float(np.ceil(abs(matrix).max()/5)*5)
    from matplotlib.colors import TwoSlopeNorm
    image=ax.pcolormesh(np.arange(8),np.arange(6),matrix,cmap='PuOr',norm=TwoSlopeNorm(0,-bound,bound),
        edgecolors='white',linewidth=.8,rasterized=False)
    for i in range(5):
        for j in range(7):
            ax.text(j+.5,i+.5,f'{matrix[i,j]:+.1f}',ha='center',va='center',fontsize=8.5,
                color='white' if abs(matrix[i,j])>bound*.60 else '#202020')
    ax.set_xticks(np.arange(7)+.5,['Jun','Jul','Aug','Jan','Apr','Jul','Oct']);ax.set_yticks(np.arange(5)+.5,FAMILIES)
    ax.set_ylim(5,0);ax.tick_params(length=0,labelsize=9)
    ax.axvline(3,color='#202020',lw=1.1)
    ax.text(1.5,-.38,'ASHRAE: 2016 origins',ha='center',fontsize=9)
    ax.text(5,-.38,'CU-BEMS: 2019 origins',ha='center',fontsize=9)
    ax.set_xlabel('Forecast origin',fontsize=9)
    colorbar=fig.colorbar(image,ax=ax,pad=.025,fraction=.04);colorbar.ax.tick_params(labelsize=8.5)
    colorbar.set_label('RMSLE gain vs LightGBM (%)',fontsize=8.5)
    colorbar.solids.set_rasterized(False)
    fig.text(.5,.025,'Positive = lower error; negative = higher error. No confidence intervals.',ha='center',fontsize=8)
    fig.subplots_adjust(left=.17,right=.91,top=.84,bottom=.22)
    export(fig,'five_models_paired_gain_heatmap')
    caption=('Complete fixed-budget development screen of TimeXer, iTransformer, TimeMixer, TSMixer and TiDE. '
        'All120 prediction jobs, comprising240 selector/refit fits, preceded scoring. All eligible forecast rows are evaluated; '
        'ineligible sequence rows retain the same fixed LightGBM fallback. ASHRAE contains three overlapping62-day origins '
        'in2016 using original mixed meter units; CU-BEMS contains four2019 origins in kW from one physical building. '
        'The46 exported records include every five-model/origin score, paired LightGBM references and the CU-BEMS weekly28-day '
        'reference. Panel scales differ; RMSLE values must not be pooled across datasets. Points are complete-origin estimates '
        'and outlined diamonds their equally weighted means; no intervals are implied. The35 heatmap cells show100 times '
        '(paired LightGBM RMSLE minus model RMSLE) divided by paired LightGBM RMSLE. This is one configuration and seed '
        'per family, with at most200 selector steps. Four models use pinned author TSLib networks in a NeuralForecast wrapper '
        'with ten historical calendar/weather variables and one target channel. TiDE uses the NeuralForecast3.3 implementation '
        'and known-future calendar/weather variables, as does LightGBM; information access is therefore not matched for all '
        'architectures. Native zero placeholders may affect internal normalization where an architecture does not consume '
        'the availability mask. These are locally refitted, previously exposed development datasets, not unchanged-weight '
        'transfer, independent final testing, exhaustive tuning, convergence proof, architectural innovation or literature superiority.')
    (OUT/'caption.txt').write_text(caption+'\n',encoding='utf8')
    lines=['# Completed five-model development comparison','',
        'Numerical outcomes belong in Results; interpretation and negative-result limitations belong in Discussion.','',
        '|Dataset|Method|Equal-origin RMSLE|Gain vs paired LightGBM (%)|',
        '|---|---|---:|---:|']
    for row in mean_rows:
        lines.append(f"|{row['dataset']}|{row['method']}|{row['equal_origin_rmsle']:.6f}|{row['relative_gain_pct_vs_LGB127']:+.3f}|")
    total_cap=sum(x['cap_hit'] for x in fit_rows)
    lines+=['','Results: All five families completed both datasets. '+str(total_cap)+'/120 selectors chose the200-step cap.',
        'Discussion: Separate representation quality from information availability, missing-input handling and finite optimization budgets. '
        'A negative result under this screen does not establish that the architecture cannot perform well after other configurations. '
        'Do not substitute these exposed development outcomes for the frozen primary independent-method evaluation.',
        '',caption]
    (OUT/'manuscript_additions.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    result=dict(status='PASS_COMPLETE120_JOBS_AND46_DEVELOPMENT_SCORE_RECORDS_ARITHMETIC_REVIEW',
        checked_at=datetime.now().astimezone().isoformat(),source_pins=pins,means=means,
        completed_jobs=120,real_model_fits=240,model_origin_records=46,neural_model_origin_records=35,
        group_and_stratum_checks=arithmetic_checks,
        fit_budget_counts={f:{ds:dict(jobs=sum(x['family']==f and x['dataset']==ds for x in fit_rows),
            cap_hits=sum(x['family']==f and x['dataset']==ds and x['cap_hit'] for x in fit_rows))
            for ds in ['main','external']} for f in FAMILIES},
        raw_target_scoring_rerun=False,bootstrap_replicates_recomputed=False,independent_final_accuracy=False,
        primary_promoted=False,manuscript_docx_modified=False,
        scope='Stored score/source authentication and grouped arithmetic, not new independent testing.',
        visual_qa='Pending color, grayscale and6.6inch page-width export inspection',
        outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
    (OUT/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(result['status'],flush=True);print(json.dumps(means,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
