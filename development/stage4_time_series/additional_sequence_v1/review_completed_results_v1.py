"""Authenticate all48 completed jobs and export full development comparisons.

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
OUT = ROOT / 'completed_development_review_v1'
RELEASE_SHA = '7eb9edf10a046f68b2d82cb5a034d8a8b96865361acd97b137ac4563aaa06794'
FAMILIES = ['xLSTM_mLSTM', 'TimesNet']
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
    need(summary['status'] == 'COMPLETE_XLSTM_TIMESNET_TWO_DATASET_COMPARISON', 'Incomplete comparison')
    need(summary['completed_jobs'] == 48 and summary['real_model_fits'] == 96, 'Wrong fixed budget')
    need(summary['final_test_read'] is False and summary['primary_promoted'] is False, 'Wrong evaluation scope')
    release_path = ROOT / 'release_v1.json'
    need(sha(release_path) == summary['release_sha256'] == RELEASE_SHA, 'Changed release')
    release = read(release_path)
    predictions_path = ROOT / 'predictions_summary_v1.json'
    completed = read(predictions_path)
    need(completed['status'] == 'COMPLETE48ADDITIONAL_SEQUENCE_JOBS' and completed['completed_jobs'] == 48,
         'Incomplete prediction population')
    pins = dict(release['pins'])
    pins.update(summary['score_pins'])
    pins.update({str(p):sha(p) for p in [summary_path, release_path, predictions_path, Path(__file__)]})
    expected = {('main', o, f, m) for o in MAIN_ORIGINS for f in FAMILIES for m in range(4)}
    expected |= {('external', o, f, m) for o in CU_ORIGINS for f in FAMILIES for m in range(3)}
    keys = [(x['dataset'], x['origin'], x['family'], x['meter']) for x in completed['results']]
    need(len(keys) == 48 and set(keys) == expected, 'Wrong or duplicated job roster')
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
        fit_rows.append({k:item[k] for k in ['dataset','origin','family','meter']} |
                        dict(selected_steps=detail['selected_steps'], cap_hit=(detail['selected_steps'] == 200),
                             implementation=detail['implementation'],
                             checkpoint_reload_max_abs_difference=detail['checkpoint_reload_max_abs_difference']))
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
                for partitions in [['zero','positive'], ['sequence_eligible','fallback'], ['meter0','meter1','meter2','meter3']]:
                    need(int(selected.loc[partitions,'rows'].sum()) == metric['rows'], 'Stratum population differs')
                    np.testing.assert_allclose(selected.loc[partitions,'sse'].sum(), metric['sse'], rtol=1e-12)
                arithmetic_checks += 6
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
    need(cu_summary['status'] == 'COMPLETE_EXTERNAL_XLSTM_TIMESNET_REPLICATION', 'Missing complete CU comparison')
    need(cu_summary['existing_reference_scores_replayed'] and cu_summary['all48prediction_jobs_preceded_target_scoring'],
         'Missing paired reference/barrier evidence')
    pins[str(cu_path)] = sha(cu_path)
    for original, method in [('reference','direct_LGB127'), *[(f,f) for f in FAMILIES]]:
        records = cu[original]
        need(len(records) == 4 and {x['origin'] for x in records} == set(CU_ORIGINS), 'Wrong CU origin population')
        for metric in records:
            need(np.isfinite(metric['rmsle_kw']) and metric['n'] > 0, 'Invalid stored CU metric')
            rows.append(dict(dataset='CU-BEMS development', origin=metric['origin'], method=method,
                             rmsle=metric['rmsle_kw'], observed_rows=metric['n'], target_scale='kW'))
        np.testing.assert_allclose(np.mean([x['rmsle_kw'] for x in records]),
                                   cu_summary['equal_origin_metrics'][original]['equal_origin_rmsle_kw'], rtol=1e-13)
        arithmetic_checks += 1
    need(len(rows) == 21, 'Missing full21 model-origin records')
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
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig, axes = plt.subplots(1,2,figsize=(7.2,3.6))
    style={'direct_LGB127':('#666666','o','--','LightGBM'),
           'xLSTM_mLSTM':('#19698B','s','-','xLSTM (mLSTM)'),
           'TimesNet':('#B5641E','^',':','TimesNet')}
    for index,(ax,dataset,origins) in enumerate(zip(axes,['ASHRAE development','CU-BEMS development'],[MAIN_ORIGINS,CU_ORIGINS])):
        for method,(color,marker,line,label) in style.items():
            series=frame.loc[frame.dataset.eq(dataset)&frame.method.eq(method)].set_index('origin').loc[origins]
            ax.plot(np.arange(len(origins)),series.rmsle,color=color,marker=marker,linestyle=line,
                    linewidth=1.2,markersize=5,label=label)
        ax.set_xticks(np.arange(len(origins)),[pd.Timestamp(o).strftime('%b %Y') for o in origins],fontsize=8)
        ax.set_title(f'({chr(97+index)}) {dataset}',loc='left',fontsize=10)
        ax.set_ylabel('RMSLE');ax.set_xlabel('Forecast origin')
        ax.grid(axis='y',color='#D9DDE1',linewidth=.5)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.96),ncol=3,frameon=False,fontsize=8.5)
    fig.text(.5,.015,'Fixed 48-job development comparison; independent panel scales; no final-test result.',ha='center',fontsize=7.5)
    fig.subplots_adjust(left=.09,right=.98,bottom=.20,top=.76,wspace=.32)
    stem=OUT/'xlstm_timesnet_completed_development'
    for ext in ['png','svg','pdf']:
        fig.savefig(str(stem)+'.'+ext,dpi=600,facecolor='white')
    fig.savefig(OUT/'preview.png',dpi=150,facecolor='white');plt.close(fig)
    with Image.open(str(stem)+'.png') as im:
        need(min(im.info['dpi'])>599,'PNG resolution too low');im.convert('L').save(OUT/'grayscale_preview.png')
    need(len(ET.parse(str(stem)+'.svg').getroot().findall('.//{http://www.w3.org/2000/svg}text'))>10,'SVG not editable')
    with fitz.open(str(stem)+'.pdf') as pdf:
        need(len(pdf)==1 and not pdf[0].get_images(),'PDF not vector')
        need(pdf[0].get_fonts() and all(pdf.extract_font(x[0])[3] for x in pdf[0].get_fonts()),'PDF fonts not embedded')
    caption=('Completed fixed-budget development comparison of xLSTM (official mLSTM backend), '
             'TimesNet (NeuralForecast implementation), and the paired LightGBM reference. All 48 prediction '
             'jobs preceded scoring; ineligible sequence streams retain the same fixed LightGBM fallback. '
             'Points show complete-origin RMSLE, not confidence intervals. ASHRAE uses three overlapping '
             '62-day origins in 2016 and original mixed meter units; CU-BEMS uses four origins in 2019 '
             'and kW-scale targets from one physical building. Panel y scales differ, and values must not '
             'be pooled across datasets. Each model is locally refitted at the origin with one configuration '
             'and one seed, up to 200 selector steps; reaching that cap does not establish convergence. '
             'TimesNet consumes historical covariates while xLSTM and LightGBM use known-future covariates. '
             'These exposed development comparisons do not establish novel architecture, literature '
             'superiority, or independent final-test accuracy.')
    (OUT/'caption.txt').write_text(caption+'\n',encoding='utf8')
    result=dict(status='PASS_COMPLETE48_JOBS_AND21_DEVELOPMENT_SCORE_RECORDS_ARITHMETIC_REVIEW',
                checked_at=datetime.now().astimezone().isoformat(),source_pins=pins,means=means,
                completed_jobs=48,real_model_fits=96,model_origin_records=21,group_and_stratum_checks=arithmetic_checks,
                fit_budget_counts={f:{ds:dict(jobs=sum(x['family']==f and x['dataset']==ds for x in fit_rows),
                                      cap_hits=sum(x['family']==f and x['dataset']==ds and x['cap_hit'] for x in fit_rows))
                                     for ds in ['main','external']} for f in FAMILIES},
                raw_target_scoring_rerun=False,bootstrap_replicates_recomputed=False,
                independent_final_accuracy=False,primary_promoted=False,
                scope='Stored score/source authentication and grouped arithmetic, not new independent testing.',
                visual_qa='Pending color and grayscale export inspection',
                outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
    (OUT/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(result['status'],flush=True)
    print(json.dumps(means,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
