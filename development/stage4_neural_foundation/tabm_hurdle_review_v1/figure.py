from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
summary=json.loads((HERE/'summary.json').read_text(encoding='utf8'))
assert summary['status']=='PASS96_STRATUM_REPLAYS_24_POOLED_REPLAYS_12_FORMULAS_AND3_PRIOR_INTERVALS'
data=pd.read_csv(HERE/'comparison.csv');contrasts=pd.read_csv(HERE/'paired_site_intervals.csv')
arms=['half_lgb_tabm','lgb_all','tabm_cpu','hurdle_tabm','hurdle_lgb','tabm_positive_ungated']
labels=['Equal LightGBM + TabM','LightGBM','TabM (CPU)','Occurrence × positive TabM','Occurrence × positive LightGBM','Positive-only TabM']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={'width_ratios':[1.35,1]});fig.subplots_adjust(left=.27,right=.98,bottom=.25,top=.86,wspace=.68)
scores=data[data.stratum=='all'].set_index('arm').rmsle
for i,arm in enumerate(arms):
    color='#246a73' if arm=='half_lgb_tabm' else '#536477';ax[0].plot(scores[arm],i,'o',color=color,markersize=7);ax[0].annotate(f'{scores[arm]:.4f}',(scores[arm],i),xytext=(7,0),textcoords='offset points',va='center',fontsize=8)
ax[0].set_yticks(range(len(arms)),labels);ax[0].invert_yaxis();ax[0].set_xlim(1.29,1.86);ax[0].set_ylim(5.5,-.5);ax[0].set_xlabel('Pooled RMSLE (lower is better)');ax[0].set_title('A  Completed sampled-cohort screen',loc='left',fontsize=10);ax[0].grid(axis='x',alpha=.18)
idx=data.set_index(['arm','stratum']).rmsle
groups=['all','positive','zero'];gains=[100*(1-idx['half_lgb_tabm',s]/idx['lgb_all',s]) for s in groups]
ax[1].axvline(0,color='#777777',lw=1)
for i,(g,v) in enumerate(zip(groups,gains)):
    color='#246a73' if v>0 else '#b75443';ax[1].plot(v,i,'o',color=color,markersize=7)
    if g=='all':
        c=contrasts[(contrasts.candidate=='half_lgb_tabm')&(contrasts.reference=='lgb_all')].iloc[0];ax[1].errorbar(v,i,xerr=np.array([[v-c.low95],[c.high95-v]]),fmt='none',ecolor=color,capsize=4,lw=1.4)
    ax[1].annotate(f'{v:+.2f}%',(v,i),xytext=(0,-17),textcoords='offset points',ha='center',fontsize=8)
ax[1].set_yticks(range(3),['All observations','Positive load','Zero load']);ax[1].set_ylim(2.65,-.5);ax[1].set_xlim(-8,9);ax[1].set_xlabel('RMSLE reduction versus LightGBM (%)');ax[1].set_title('B  Benefit and zero-load trade-off',loc='left',fontsize=10);ax[1].grid(axis='x',alpha=.18)
fig.text(.035,.11,'8,192 reused development observations; 2,048 per meter type. One training seed. No reserved-test evaluation.',fontsize=8)
fig.text(.035,.055,'Panel B: overall interval uses 2,000 paired site bootstraps (16 sites); subgroup dots are descriptive. Multiple search not adjusted.',fontsize=8)
fig.savefig(HERE/'tabm_mixture_tradeoff.png',dpi=180);fig.savefig(HERE/'tabm_mixture_tradeoff.svg');plt.close(fig)
(HERE/'figure_values.json').write_text(json.dumps({'all_scores':scores[arms].to_dict(),'half_vs_lgb_gains':dict(zip(groups,gains)),'overall_ci':[float(c.low95),float(c.high95)],'png_sha256':hashlib.sha256((HERE/'tabm_mixture_tradeoff.png').read_bytes()).hexdigest()},indent=2),encoding='utf8');print('FIGURE_CREATED')
