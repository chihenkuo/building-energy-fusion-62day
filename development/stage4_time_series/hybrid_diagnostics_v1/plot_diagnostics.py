"""Source-backed, post-hoc development figures; no fits or target-file reads."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures_v1'
OUT.mkdir(exist_ok=False)
source = ROOT / 'results/stratum_comparison.csv'
counts_source = ROOT / 'results/equal_origin_strata.csv'
data = pd.read_csv(source)
counts = pd.read_csv(counts_source)
arms = [('equal3_chronos', 'Three experts: tree + weekly + Chronos-2', '#1764A3'),
        ('equal4', 'Four experts: add TimesFM 3', '#AC6700')]
specs = {
    'horizon': [('horizon_days1_7','Days 1–7'), ('horizon_days8_28','Days 8–28'),
                ('horizon_days29_62','Days 29–62')],
    'history_conditions': [('history_coverage_below95pct','Observed history <95%'),
                           ('history_coverage_atleast95pct','Observed history ≥95%'),
                           ('history_zero_none','Historical zeros: none'),
                           ('history_zero_upto50pct','Historical zeros: (0, 50%]'),
                           ('history_zero_over50pct','Historical zeros: >50%')]
}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})
export=[]
for tag, strata in specs.items():
    fig, axes = plt.subplots(1,2,figsize=(12, 4.8 if tag=='horizon' else 6.2), sharex=True, sharey=True)
    all_values=[]
    for ax, ds, title, expected_origins in zip(axes,['main','external'],
        ['ASHRAE development · 3 origins','CU-BEMS development · 4 origins'],[3,4]):
        sub=data.set_index(['dataset','stratum'])
        for j,(arm,label,color) in enumerate(arms):
            vals=[]
            for stratum, displayed in strata:
                row=sub.loc[ds,stratum]
                value=float(row[arm+'_gain_pct_vs_half'])
                np.testing.assert_allclose(value,100*(1-row[arm]/row['half_control']),rtol=1e-10,atol=1e-10)
                count=counts.loc[(counts.dataset==ds)&(counts.stratum==stratum)&(counts.arm==arm)].iloc[0]
                assert int(count.origins)==expected_origins
                vals.append(value)
                export.append({'figure':tag,'dataset':ds,'stratum':stratum,'label':displayed,'arm':arm,
                  'gain_pct_vs_half':value,'rmsle':row[arm],'control_rmsle':row['half_control'],
                  'origins':int(count.origins),'observations_counting_overlapping_windows':int(count.observations_counting_overlapping_windows)})
            all_values.extend(vals)
            y=np.arange(len(strata))+(j-.5)*.27
            ax.barh(y,vals,height=.24,color=color,label=label,zorder=3)
            for yy,v in zip(y,vals):
                ax.annotate(f'{v:+.2f}%',(v,yy),xytext=(4 if v>=0 else -4,0),
                            textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=9)
        ax.axvline(0,color='#333333',linewidth=1,zorder=4)
        ax.grid(axis='x',color='#D7D7D7',linewidth=.6,zorder=0)
        ax.set_title(title,fontweight='bold',fontsize=12,pad=13)
        ax.set_yticks(np.arange(len(strata)),[s[1] for s in strata])
        ax.set_xlabel('Relative RMSLE reduction vs fixed tree–weekly blend (%)')
    axes[0].invert_yaxis()
    lo=min(0,min(all_values)); hi=max(all_values)
    pad=max(1.2,(hi-lo)*.16)
    axes[0].set_xlim(lo-pad,hi+pad)
    fig.suptitle('Forecast horizon' if tag=='horizon' else 'Historical coverage and zero-load prevalence',
                 fontsize=15,fontweight='bold',y=.98)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.067),ncol=1,frameon=False,fontsize=10)
    fig.text(.5,.016,'Post-hoc development analysis · equal weight per origin · positive values indicate lower error · no confidence intervals',
             ha='center',fontsize=9,color='#444444')
    fig.tight_layout(rect=[0,.19,1,.94],w_pad=2)
    fig.savefig(OUT/(tag+'.png'),dpi=240,facecolor='white')
    fig.savefig(OUT/(tag+'.svg'),facecolor='white')
    plt.close(fig)
pd.DataFrame(export).to_csv(OUT/'chart_data.csv',index=False)
caption='''Post-hoc stratified comparison of fixed ensembles on development windows. Control: equal log-space weights for LightGBM-127 and weekly-mean history. Three-expert ensemble adds Chronos-2; four-expert ensemble also adds TimesFM 3, with equal weights among all included experts. For each stratum, RMSLE is calculated within each origin and averaged equally across three ASHRAE or four CU-BEMS origins. Relative reduction is 100 × (1 − ensemble RMSLE / control RMSLE); positive values indicate lower error. These are descriptive results after inspecting the overall comparison, not independent hypothesis tests. No stratum confidence intervals or multiplicity correction are supplied. Historical coverage and zero proportions use only pre-origin history. Observation counts in chart_data.csv count overlapping forecast windows and are not independent sample sizes. ASHRAE combines multiple meter types and original units; CU-BEMS measures hourly mean power in kW. Their raw errors should not be interpreted as the same physical-energy quantity. The panels share the same signed percentage scale. Future weather inputs are conditional benchmark covariates. Neither figure demonstrates causal mechanisms, superiority to all literature, or final-test performance.\n'''
(OUT/'caption.txt').write_text(caption,encoding='utf-8')
(OUT/'verification.json').write_text(json.dumps({'status':'SOURCE_VALUES_AND_GAIN_FORMULAS_VERIFIED',
 'chart_rows':len(export),'visual_qa':'pending','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
 'counts_source_sha256':hashlib.sha256(counts_source.read_bytes()).hexdigest(),
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'new_fits':0,'new_target_access':False},indent=2),encoding='utf-8')
print(OUT)
