"""Standalone scientific exports from checked decomposition tables."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parent
f=pd.read_csv(ROOT/'equal_origin_summary.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
order=['hurdle_half','lstm_fifth','lstm_half'];labels=['Hurdle\n50% weight','LSTM\n20% weight','LSTM\n50% weight']
gold='#BD7B2E';blue='#2878A3';dark='#242424'
fig,axes=plt.subplots(1,2,figsize=(7.4,4.25),sharex=True,sharey=True)
plotted=[]
for ax,ds,title in zip(axes,['main','external'],['(a) ASHRAE: 3 origins','(b) CU-BEMS: 4 origins']):
    sub=f[f.dataset==ds].set_index('comparison').loc[order]
    for i,(case,row) in enumerate(sub.iterrows()):
        cost=row.expert_error_change_pct_base_mse;credit=-row.disagreement_reduction_pct_base_mse;net=row.net_mse_change_pct_base_mse
        ax.barh(i-.12,cost,height=.22,color=gold,edgecolor=dark,linewidth=.45)
        ax.barh(i+.12,credit,height=.22,color=blue,edgecolor=dark,linewidth=.45,hatch='///')
        ax.scatter([net],[i],marker='D',s=30,c=dark,zorder=5)
        ax.annotate(f'{net:+.2f}',(net,i),xytext=(0,-17),textcoords='offset points',ha='center',fontsize=8,color=dark)
        plotted.append(dict(dataset=ds,comparison=case,cost_percent=cost,negative_disagreement_percent=credit,net_percent=net))
    ax.set_yticks(range(3),labels);ax.tick_params(axis='y',labelleft=True,length=0,pad=6)
    ax.set_ylim(2.65,-.55);ax.axvline(0,color=dark,linewidth=.8);ax.set_axisbelow(True)
    ax.grid(axis='x',color='#DEDEDE',linewidth=.6);ax.set_xlim(-20,32);ax.set_xticks([-20,-10,0,10,20,30])
    ax.set_title(title,loc='left',pad=10);ax.set_xlabel('Change (% of baseline mean MSE)')
    ax.spines['left'].set_visible(False)
fig.legend(handles=[Patch(facecolor=gold,edgecolor=dark,label='Weighted expert-error change'),
    Patch(facecolor=blue,edgecolor=dark,hatch='///',label='Negative disagreement term'),
    Line2D([0],[0],marker='D',color='none',markerfacecolor=dark,markeredgecolor=dark,label='Net change (negative is better)')],
    loc='lower center',bbox_to_anchor=(.52,.095),ncol=1,frameon=False,fontsize=8.5)
fig.text(.02,.025,'Equal-origin MSE decomposition; baseline = four-expert mean. Descriptive, without confidence intervals.\nPrimary ranking uses mean RMSLE; its direction can differ from mean MSE (CU-BEMS hurdle case).',fontsize=7.8)
fig.subplots_adjust(left=.13,right=.985,top=.91,bottom=.36,wspace=.55)
for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'fusion_error_decomposition.{ext}',dpi=300,facecolor='white')
plt.close(fig)

# Separate demand-regime diagnostics: individual origin marks are NOT confidence intervals.
s=pd.read_csv(ROOT/'main_stratum_decomposition.csv');means=pd.read_csv(ROOT/'main_stratum_summary.csv')
fig,axes=plt.subplots(1,2,figsize=(7.4,3.8),sharey=True,sharex=True)
markers=['o','s','^'];colors=[blue,gold,'#87548C']
for ax,regime,title in zip(axes,['zero','positive'],['(a) Observed zero demand','(b) Observed positive demand']):
    for i,case in enumerate(order):
        rows=s[(s.stratum==regime)&(s.comparison==case)].sort_values('origin')
        vals=100*rows.net_mse_change/rows.base_mse
        for j,v in enumerate(vals):ax.scatter(v,i+(j-1)*.14,marker=markers[j],s=30,facecolors='none',edgecolors=colors[j],linewidths=1,zorder=3)
        avg=means[(means.stratum==regime)&(means.comparison==case)].iloc[0].net_mse_change_pct_base_mse
        ax.scatter(avg,i,marker='D',s=32,color=dark,zorder=4)
    ax.set_title(title,loc='left',pad=10);ax.axvline(0,c=dark,lw=.8);ax.set_axisbelow(True);ax.grid(axis='x',c='#DEDEDE',lw=.6)
    ax.set_yticks(range(3),labels);ax.tick_params(axis='y',labelleft=True,length=0,pad=6);ax.set_ylim(2.5,-.5);ax.spines['left'].set_visible(False)
    ax.set_xlabel('MSE change vs four-expert mean (%)');ax.set_xlim(-16,13);ax.set_xticks([-15,-10,-5,0,5,10])
handles=[Line2D([0],[0],marker=m,color='none',markerfacecolor='none',markeredgecolor=c,label=o) for m,c,o in zip(markers,colors,['June 2016','July 2016','August 2016'])]
handles.append(Line2D([0],[0],marker='D',color='none',markerfacecolor=dark,markeredgecolor=dark,label='Aggregated change'))
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.09),ncol=2,frameon=False,fontsize=8)
fig.text(.02,.02,'ASHRAE development origins; negative is better. Open marks denote individual origins, not uncertainty bounds.\nBlack diamonds normalize the equal-origin mean MSE change by the equal-origin mean baseline MSE.',fontsize=7.8)
fig.subplots_adjust(left=.13,right=.985,top=.89,bottom=.32,wspace=.60)
for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'demand_regime_diagnostics.{ext}',dpi=300,facecolor='white')
plt.close(fig)
pd.DataFrame(plotted).to_csv(ROOT/'figure1_plotted_values.csv',index=False)
paths=[ROOT/'equal_origin_summary.csv',ROOT/'main_stratum_decomposition.csv',ROOT/'main_stratum_summary.csv',Path(__file__)]
outputs=[ROOT/f'{name}.{ext}' for name in ['fusion_error_decomposition','demand_regime_diagnostics'] for ext in ['png','pdf','svg']]
manifest=dict(source_pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    output_pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs},
    visual_inspection_complete=False,matplotlib_version=matplotlib.__version__,plot_data_rows=len(plotted))
(ROOT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
print('GENERATED6_SCIENTIFIC_FIGURE_EXPORTS')
