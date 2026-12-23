"""Publication-size scientific plots from complete frozen score outputs; never source targets.

Synthetic chart checks call the pure renderer with an explicit watermark.
Production CLI requires the real completed closeout and its authenticated outputs.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import math
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H=Path(__file__).resolve().parent
RELEASE_SHA='5985c58da202192e3bc2a6cefe4046793000505c1d12d0135fb2eab85a0f8e97'
POLICY_SHA='2fe9826309dcfffdf7e07852ab10465257089e0bc10354001a28467d15514ba2'
METHODS=['half_hurdle_equal4','equal4','equal3_chronos','direct_lgb127','ordinary_hurdle','half_lgb_weekly']
LABELS=dict(zip(METHODS,['H4','E4','E3','LightGBM','Hurdle','Half tree + weekly']))
COLORS=['#222222','#27638D','#377E79','#B36B34','#78588C','#66717B']
MARKERS=['D','o','^','s','P','v']
LINES=['-','--','-.',':','--',':']
DATASETS=['bdg2017','cofactor2021']
TITLES={'bdg2017':'BDG2 2017 temporal evaluation','cofactor2021':'COFACTOR 2021 dataset evaluation'}
SCOPES=['year_entry_primary','four_origin_prequential_secondary']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
    'axes.labelsize':9,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white'})

def need(ok,message):
    if not ok:raise ValueError(message)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def canonical_origins(dataset):
    year='2017' if dataset=='bdg2017' else '2021'
    return [year+suffix for suffix in ('-01-01','-04-01','-07-01','-10-01')]

def validate_payloads(release,score,energy):
    need([(m['name'],m['role']) for m in release['models']]==
         [(m,'candidate' if i==0 else 'control') for i,m in enumerate(METHODS)],'Changed model roster')
    need(score['status']=='COMPLETE_BOUND_SCORING_AND_FROZEN_INTERVALS_NO_MODEL_SELECTION'
         and score['uncertainty_intervals_computed'] is True and score['model_fits']==0,'Incomplete scores')
    expected={(d,o,m) for d in DATASETS for o in canonical_origins(d) for m in METHODS}
    metrics=score['per_origin_metrics']
    keys=[(r['dataset'],r['origin'],r['model']) for r in metrics]
    need(len(keys)==48 and set(keys)==expected,'Missing or duplicate score cell')
    by_key=dict(zip(keys,metrics))
    for row in metrics:
        need(row['observed_rows']>0 and row['metadata_rows']>=row['observed_rows'],'Invalid coverage')
        need(math.isfinite(row['rmsle']) and row['rmsle']>=0 and row['sse']>=0,'Invalid RMSLE')
        need(math.isclose(row['rmsle'],math.sqrt(row['sse']/row['observed_rows']),rel_tol=1e-10,abs_tol=1e-12),'Stored RMSLE arithmetic differs')
    for dataset in DATASETS:
        for origin in canonical_origins(dataset):
            cover={(by_key[(dataset,origin,m)]['observed_rows'],by_key[(dataset,origin,m)]['metadata_rows']) for m in METHODS}
            need(len(cover)==1,'Model score populations differ')
    analysis=score['statistical_analysis']
    need(analysis['status']=='COMPLETE_ALL_FROZEN_CLUSTER_CONTRASTS' and analysis['count']==20,'Incomplete contrast analysis')
    contrasts=analysis['contrasts']
    declared={(f['name'],f['scope'],c['dataset'],c['candidate'],c['control'])
        for f in release['statistical_analysis']['families'] for c in f['contrasts']}
    actual=[(r['family_name'],r['scope'],r['dataset'],r['candidate'],r['control']) for r in contrasts]
    need(len(actual)==20 and set(actual)==declared,'Incomplete or changed contrast family')
    for r in contrasts:
        expected_origins=canonical_origins(r['dataset'])[:1] if r['scope']==SCOPES[0] else canonical_origins(r['dataset'])
        need(r['origins']==expected_origins and r['family_size']==10,'Wrong contrast origins or multiplicity')
        need(r['replicates_requested']==10000 and r['seed']==20261010,'Wrong bootstrap budget or seed')
        need(r['family_size_derived_from_full_declaration'] is True,'Unbound multiplicity')
        for role in ('candidate','control'):
            mean=np.mean([by_key[(r['dataset'],o,r[role])]['rmsle'] for o in expected_origins])
            need(math.isclose(mean,r['point'][role+'_rmsle'],rel_tol=1e-10,abs_tol=1e-12),'Contrast point differs')
        a,b=r['point']['candidate_rmsle'],r['point']['control_rmsle']
        gain=r['point']['gain_pct']
        need((gain is None and b==0) or (b>0 and gain is not None and math.isclose(gain,100*(1-a/b),abs_tol=1e-10)),'Wrong signed gain')
        interval=r['intervals']['gain_pct']
        if interval is not None:
            need(len(interval)==2 and np.isfinite(interval).all() and interval[0]<=interval[1],'Invalid interval')
            need(r['interval_status']=='COMPUTED' and r['empty_resamples']==0 and r['zero_control_resamples']==0,'Invalid interval availability')
        else:need(r['interval_status']=='SUPPRESSED_DEGENERATE_RESAMPLES','Silent missing interval')
        need(np.allclose(r['quantile_tails'],[.0025,.9975],rtol=0,atol=1e-12),'Wrong adjusted interval tails')
    need(energy['status']=='COMPLETE_DESCRIPTIVE48CELL_ENERGY_DIAGNOSTICS_AFTER_FROZEN_SCORING'
         and energy['original_primary_scores_replayed'] is True,'Incomplete energy diagnostics')
    applications=energy['per_origin_model']
    appkeys=[(r['dataset'],r['origin'],r['model']) for r in applications]
    need(len(appkeys)==48 and set(appkeys)==expected,'Missing or duplicate energy cell')
    for r in applications:
        need(r['cross_meter_native_aggregation_performed'] is False,'Mixed meter pooling')
        if r['dataset']=='cofactor2021':
            need(len(r['by_meter'])==1 and r['by_meter'][0]['meter']==0,'Invalid COFACTOR meter')
            p=r['by_meter'][0]
            need(p['hourly_native']['n']==by_key[(r['dataset'],r['origin'],r['model'])]['observed_rows'],'Energy coverage differs')
            need(p['complete_observed_days']+p['excluded_incomplete_days']==p['metadata_days'],'Wrong daily coverage')
            for field in ('hourly_native','daily_total','daily_max_hour_interval'):
                t=p[field]
                need(t['n']>=0 and (field=='hourly_native' or t['n']==p['complete_observed_days']),'Wrong metric population')
                for key in ('rmse','mae'):
                    value=t[key]
                    need((t['n']==0 and value is None) or (t['n']>0 and value is not None and math.isfinite(value) and value>=0),'Invalid native error')
            expected_units={'hourly_native':'kWh_per_hour_interval','daily_total':'kWh_per_day','daily_max_hour_interval':'kW_mean_over_one_hour'}
            need(p['units']==expected_units,'Unverified COFACTOR units')
    return by_key

def load_real(root=H):
    complete=root/'independent_closeout_completion_v1.json'
    if not complete.exists():return None
    closeout=read(complete)
    need(closeout['status']=='COMPLETE_FROZEN_INDEPENDENT_SCORING_AND_DESCRIPTIVE_ENERGY_NO_MODEL_SELECTION','Incomplete closeout')
    need(closeout['release_sha256']==RELEASE_SHA and closeout['policy_sha256']==POLICY_SHA,'Wrong release or diagnostic policy')
    release_path=root/'final_evaluation_release_v1.json'
    need(sha(release_path)==RELEASE_SHA,'Changed evaluation release')
    expected=[root/'final_evaluation_inventory_v1'/'completion.json',
              root/'final_independent_scores_v1'/'summary.json',
              root/'final_independent_energy_diagnostics_v1'/'summary.json']
    need({Path(p).resolve() for p in closeout['outputs']}=={p.resolve() for p in expected},'Closeout output roster differs')
    for path,digest in closeout['outputs'].items():need(sha(path)==digest,'Changed completed output')
    inventory,score,energy=map(read,expected)
    need(inventory['status']=='PASS96_NATIVE_FORECASTS_PRIMARY48_BARRIER_AND_PROXY48_GRIDS_NO_TARGET_ACCESS','Incomplete joint forecast barrier')
    need(score['release_sha256']==energy['release_sha256']==RELEASE_SHA,'Wrong score provenance')
    need(energy['summary_sha256']==sha(expected[1]) and energy['policy_sha256']==POLICY_SHA,'Wrong diagnostic score binding')
    barrier=score['barrier']
    need(barrier['status']=='PASS_COMPLETE_FORECAST_ARTIFACT_BARRIER' and barrier['windows']==8 and barrier['models']==6,'Incomplete score barrier')
    intervals=root/'final_independent_scores_v1'/'intervals.json'
    need(read(intervals)==score['statistical_analysis'],'Interval export differs from authenticated report')
    release=read(release_path)
    validate_payloads(release,score,energy)
    paths=[complete,release_path,intervals,*expected,Path(__file__)]
    return release,score,energy,{str(p.resolve()):sha(p) for p in paths}

def tidy(ax,title,ylabel=None):
    ax.set_title(title,loc='left',fontweight='bold',pad=10)
    for edge in ('top','right'):ax.spines[edge].set_visible(False)
    ax.grid(color='#E6E6E6',lw=.6);ax.set_axisbelow(True)
    if ylabel:ax.set_ylabel(ylabel)

def footer(fig,text,synthetic):
    fig.text(.04,.014,textwrap.fill(text,width=92),ha='left',va='bottom',fontsize=8,color='#555555')
    if synthetic:fig.text(.5,.53,'SYNTHETIC DATA ONLY',ha='center',fontsize=25,color='#777777',alpha=.35,rotation=15)

def render(release,score,energy,output,*,source_pins=None,synthetic=False):
    validate_payloads(release,score,energy)
    output=Path(output)
    need(not output.exists(),'Preserve existing figure output')
    output.mkdir(parents=True)
    figures=[]
    def save(fig,key,caption,data):
        if synthetic:key='SYNTHETIC_'+key
        fig.canvas.draw()
        for ext in ('png','svg','pdf'):
            fig.savefig(output/f'{key}.{ext}',dpi=600)
        fig.savefig(output/f'{key}_preview.png',dpi=140)
        pd.DataFrame(data).to_csv(output/f'{key}.csv',index=False,float_format='%.16g')
        (output/f'{key}_caption.txt').write_text(('SYNTHETIC DATA ONLY. ' if synthetic else '')+caption,encoding='utf-8')
        figures.append({'key':key,'caption':caption,'data_rows':len(data)})
        plt.close(fig)
    scoremap={(r['dataset'],r['origin'],r['model']):r for r in score['per_origin_metrics']}
    fig,axs=plt.subplots(1,2,figsize=(6.8,3.9))
    fig.subplots_adjust(left=.10,right=.98,top=.89,bottom=.38,wspace=.40)
    for j,ds in enumerate(DATASETS):
        ax=axs[j]
        for i,method in enumerate(METHODS):
            values=[scoremap[(ds,o,method)]['rmsle'] for o in canonical_origins(ds)]
            ax.plot(range(4),values,color=COLORS[i],marker=MARKERS[i],ls=LINES[i],lw=1.2,ms=5,label=LABELS[method])
        ax.set_xticks(range(4),['Jan','Apr','Jul','Oct']);ax.set_xlabel('Prediction origin')
        tidy(ax,f'({chr(97+j)}) '+('BDG2 2017' if ds=='bdg2017' else 'COFACTOR 2021'),'RMSLE (lower is better)')
        ax.set_ylim(bottom=0)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.12),ncol=3,frameon=False)
    footer(fig,'January is the year-entry primary assessment; the four-origin mean is secondary. Observed-weather conditional forecasts; all six methods retained.',synthetic)
    save(fig,'independent_origin_rmsle','Complete six-method conditional RMSLE at all eight independent origins. January uses preceding-year history; later origins refit on permitted earlier observations with fixed fusion weights. Lines connect discrete assessments and do not supply confidence intervals. BDG2 and ASHRAE share provenance; COFACTOR supplies the separate-dataset assessment.',score['per_origin_metrics'])
    fig,axs=plt.subplots(2,2,figsize=(6.8,7.0),sharex=True)
    fig.subplots_adjust(left=.20,right=.98,top=.93,bottom=.17,wspace=.65,hspace=.48)
    contrastmap={(r['scope'],r['dataset'],r['control']):r for r in score['statistical_analysis']['contrasts']}
    plotted=[];extents=[0.]
    for row,scope in enumerate(SCOPES):
        for col,ds in enumerate(DATASETS):
            ax=axs[row,col]
            for y,control in enumerate(METHODS[1:]):
                r=contrastmap[(scope,ds,control)];gain=r['point']['gain_pct'];bounds=r['intervals']['gain_pct']
                if gain is not None:
                    ax.plot(gain,y,marker='D',color='#222222',ms=5);extents.append(gain)
                else:ax.text(.98,y,'Undefined gain',transform=ax.get_yaxis_transform(),ha='right',fontsize=8)
                if bounds is not None:
                    lo,hi=bounds;ax.hlines(y,lo,hi,color='#27638D',lw=1.4);ax.vlines([lo,hi],y-.09,y+.09,color='#27638D',lw=1)
                    extents.extend(bounds)
                elif gain is not None:ax.text(gain,y+.20,'Interval suppressed',fontsize=7,ha='center',color='#555555')
                plotted.append({'dataset':ds,'scope':scope,'candidate':r['candidate'],'control':control,'gain_pct':gain,
                    'lower_gain_pct':None if bounds is None else bounds[0],'upper_gain_pct':None if bounds is None else bounds[1],
                    'interval_status':r['interval_status'],'family_name':r['family_name'],'family_size':r['family_size'],
                    'cluster_unit':r['cluster_unit'],'cluster_count':len(r['cluster_ids']),
                    'observed_rows_by_origin':json.dumps(r['coverage'])})
            ax.axvline(0,color='#666666',lw=.8,ls='--')
            ax.set_yticks(range(5),[LABELS[m] for m in METHODS[1:]]);ax.set_ylim(4.55,-.45)
            title=('January (primary)' if row==0 else 'Four origins (secondary)')+'\n'+('BDG2 2017' if col==0 else 'COFACTOR 2021')
            tidy(ax,f'({chr(97+row*2+col)}) '+title)
            ax.set_xlabel('H4 gain in RMSLE (%)')
    span=max(extents)-min(extents);pad=max(span*.07,.5)
    axs[0,0].set_xlim(min(extents)-pad,max(extents)+pad)
    footer(fig,'Positive values favor H4. Approximate 99.5% percentile intervals within each separate ten-contrast family; no joint primary-secondary guarantee. No significance test is inferred.',synthetic)
    save(fig,'independent_h4_cluster_intervals','All twenty fixed H4 contrasts, with paired cluster percentile intervals allocated by Bonferroni tails within separate January-primary and four-origin-secondary families of ten. The same cluster draw is used across models and origins. BDG2 clusters are sites; COFACTOR clusters are buildings. Intervals condition on fitted models, observed weather, clusters and origins. Degenerate intervals remain explicitly suppressed; zero is retained.',plotted)
    appmap={(r['origin'],r['model']):r['by_meter'][0] for r in energy['per_origin_model'] if r['dataset']=='cofactor2021'}
    fields=[('hourly_native','rmse','Hourly RMSE','kWh per hour interval'),
            ('daily_total','rmse','Daily total RMSE','kWh per complete day'),
            ('daily_max_hour_interval','rmse','Daily maximum hour RMSE','kW mean over one hour'),
            ('hourly_native','aggregate_bias_pct','Aggregate hourly bias','Signed bias (%)')]
    fig,axs=plt.subplots(2,2,figsize=(6.8,5.9))
    fig.subplots_adjust(left=.13,right=.98,top=.93,bottom=.33,wspace=.52,hspace=.66)
    plotted=[]
    for j,(field,metric,title,unit) in enumerate(fields):
        ax=axs.flat[j];finite=[]
        for i,method in enumerate(METHODS):
            values=[]
            for origin in canonical_origins('cofactor2021'):
                p=appmap[(origin,method)];v=p[field][metric]
                need(v is None or math.isfinite(v),'Nonfinite energy metric')
                values.append(np.nan if v is None else v)
                if v is not None:finite.append(v)
                plotted.append({'dataset':'cofactor2021','origin':origin,'model':method,'field':field,'metric':metric,
                    'value':v,'unit':unit,'observations':p[field]['n'],'complete_observed_days':p['complete_observed_days'],
                    'excluded_incomplete_days':p['excluded_incomplete_days']})
            ax.plot(range(4),values,color=COLORS[i],marker=MARKERS[i],ls=LINES[i],lw=1.2,ms=5,label=LABELS[method])
        ax.set_xticks(range(4),['Jan','Apr','Jul','Oct']);ax.set_xlabel('2021 prediction origin')
        tidy(ax,f'({chr(97+j)}) '+('Daily maximum hour\nRMSE' if j==2 else title),unit)
        if metric=='rmse':ax.set_ylim(bottom=0)
        else:ax.axhline(0,color='#666666',lw=.8,ls='--')
        if not finite:ax.text(.5,.5,'No eligible observations',transform=ax.transAxes,ha='center')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.10),ncol=3,frameon=False)
    footer(fig,'COFACTOR only; BDG mixed-meter units are not pooled. Daily metrics require 24 observed hours. Maximum-hour load is an hourly mean-power proxy, not instantaneous peak demand.',synthetic)
    save(fig,'independent_cofactor_energy_errors','Descriptive COFACTOR energy errors of the sealed inverse-log point forecasts, without bias correction. Hourly errors use observed hours; daily totals and daily maximum-hour errors use only days with all 24 target hours. Every origin and method is retained, with population counts in the source CSV. These metrics do not measure realized energy, carbon, tariff or control savings.',plotted)
    if source_pins:
        for p,digest in source_pins.items():need(sha(p)==digest,'Source changed during plotting')
    report={'status':'SYNTHETIC_LAYOUT_CHECK_ONLY' if synthetic else 'COMPLETE_THREE_SCIENTIFIC_FIGURE_EXPORTS_FROM_AUTHENTICATED_INDEPENDENT_RESULTS',
        'created_at':datetime.now().astimezone().isoformat(),'synthetic':synthetic,'figures':figures,
        'source_pins':source_pins or {},'new_target_access':False,'model_selection':False,
        'proxy_accuracy_plotted':False,'visual_qa':'Pending native-size color and grayscale inspection',
        'parent_figure_builder_sha256':'b6c565c421fd335ddaf5ad1a4f12e2d4e6c0d736418f747c7c5dec4653d58df2',
        'formatting_only_derivation':True,'native_width_inches':6.8,
        'outputs':{p.name:sha(p) for p in sorted(output.iterdir())}}
    (output/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return report

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=H/'final_independent_scientific_figures_v3')
    args=parser.parse_args();loaded=load_real()
    if loaded is None:
        print(json.dumps({'status':'WAIT_COMPLETE_INDEPENDENT_CLOSEOUT','output_created':False,'source_targets_read':False}));return
    release,score,energy,pins=loaded
    result=render(release,score,energy,args.output,source_pins=pins)
    print(json.dumps({'status':result['status'],'figures':len(result['figures'])}))

if __name__=='__main__':main()
