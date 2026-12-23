"""Scientific figure from completed diagnostic aggregates, no new model claims."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
H=Path(__file__).resolve().parent;O=H/'results';D=H/'figure_v1';D.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
qa=read(H/'report_qa.json');assert qa['status']=='PASS21_CONTROL_REPLAYS_AND_7_ORIGIN_AGGREGATE_IDENTITIES'
for path,pin in qa['source_pins'].items():assert sha(Path(path))==pin
raw=pd.read_csv(O/'per_origin_capacity.csv');avg=pd.read_csv(O/'equal_origin_capacity.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold','svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'xtick.labelsize':8,'ytick.labelsize':8,'hatch.linewidth':.45})
fig,axs=plt.subplots(2,2,figsize=(8.3,6.9))
fig.subplots_adjust(left=.17,right=.90,bottom=.17,top=.84,wspace=.78,hspace=.70)
fig.suptitle('Five-expert fusion: observed errors and oracle limits',x=.055,y=.982,ha='left',fontsize=12,fontweight='bold')
fig.text(.055,.941,'Development data only. Oracle bounds use the observed targets and cannot be deployed.',fontsize=9)
labels=['Equal four','Half hurdle blend','Oracle four','Oracle five']
cols=['equal4_rmsle','half_hurdle_equal4_rmsle','oracle_convex4_rmsle','oracle_convex5_rmsle']
mark_rows=[];bar_rows=[]
for j,(dataset,name,norigins,limit) in enumerate([('main','ASHRAE',3,1.16),('external','CU-BEMS',4,.48)]):
    ax=axs[0,j];sub=raw[(raw.dataset==dataset)&(raw.stratum=='all')].sort_values('origin');assert len(sub)==norigins
    means=avg[(avg.dataset==dataset)&(avg.stratum=='all')].iloc[0]
    jitter=np.linspace(-.16,.16,norigins)
    for k,col in enumerate(cols):
        vals=sub[col].to_numpy();m=float(means[col]);np.testing.assert_allclose(vals.mean(),m,atol=1e-12)
        ax.scatter(vals,k+jitter,s=16,c='#787878',marker='o',alpha=.9,zorder=3)
        if k<2:ax.scatter([m],[k],s=54,marker='s',c='#242424',zorder=4)
        else:ax.scatter([m],[k],s=62,marker='D',facecolors='white',edgecolors='#242424',linewidths=1.0,zorder=4)
        ax.text(limit*1.02,k,f'{m:.3f}',va='center',fontsize=8,clip_on=False)
        for origin,v in zip(sub.origin,vals):mark_rows.append({'dataset':dataset,'origin':origin,'method':labels[k],'rmsle':float(v),'mean_rmsle':m,'oracle':k>=2})
    ax.axhline(1.5,color='#D9D9D9',linewidth=.7)
    ax.set(yticks=range(4),yticklabels=labels,ylim=(3.5,-.5),xlim=(0,limit),xlabel='RMSLE (lower is better)')
    ax.set_title(f"{'A' if j==0 else 'B'}  {name} · {norigins} origins",loc='left',pad=12)
    ax.grid(axis='x',color='#E8E8E8',linewidth=.6);ax.set_axisbelow(True)
    ax=axs[1,j]
    for i,(stratum,label) in enumerate([('all','All rows'),('zero','Zero load'),('positive','Positive load')]):
        r=avg[(avg.dataset==dataset)&(avg.stratum==stratum)].iloc[0]
        vals=np.array([r.all5_under_fraction,1-r.outside5_fraction,r.all5_over_fraction])*100
        np.testing.assert_allclose(vals.sum(),100,atol=1e-10)
        left=0
        for segment,value,color,hatch in zip(['All underestimate','Within expert range','All overestimate'],vals,['#C48A45','#ECECEC','#436E88'],['///','','...']):
            ax.barh(i,value,left=left,height=.62,color=color,edgecolor='#5A5A5A',linewidth=.5,hatch=hatch)
            if value>=8:ax.text(left+value/2,i,f'{value:.1f}',ha='center',va='center',fontsize=8,color='white' if segment=='All overestimate' else '#1C1C1C')
            bar_rows.append({'dataset':dataset,'stratum':stratum,'segment':segment,'fraction_pct':float(value),'aggregation':'equal origin mean'})
            left+=value
    ax.set(yticks=range(3),yticklabels=['All rows','Zero load','Positive load'],ylim=(2.6,-.6),xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Observed rows (%)')
    ax.set_title(f"{'C' if j==0 else 'D'}  Five-expert forecast range",loc='left',pad=12)
    ax.grid(axis='x',color='#E8E8E8',linewidth=.6);ax.set_axisbelow(True)
legend=[Line2D([],[],marker='o',linestyle='',color='#787878',markersize=4,label='Individual origin'),Line2D([],[],marker='s',linestyle='',color='#242424',markersize=6,label='Actual method mean'),Line2D([],[],marker='D',linestyle='',markerfacecolor='white',markeredgecolor='#242424',color='#242424',markersize=6,label='Oracle mean (not deployable)')]
fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.055,.921),ncol=3,frameon=False,fontsize=8,columnspacing=1.6,handletextpad=.6)
legend2=[Patch(facecolor=c,edgecolor='#5A5A5A',hatch=h,label=l) for c,h,l in [('#C48A45','///','All underestimate'),('#ECECEC','','Within expert range'),('#436E88','...','All overestimate')]]
fig.legend(handles=legend2,loc='lower left',bbox_to_anchor=(.055,.071),ncol=3,frameon=False,fontsize=8,columnspacing=1.8)
fig.text(.055,.043,'Means give equal weight to origins; no confidence intervals are shown. A and B use different horizontal scales.',fontsize=8)
fig.text(.055,.021,'ASHRAE origins overlap. CU-BEMS represents one building. Bounds diagnose capacity, not achievable accuracy.',fontsize=8)
pd.DataFrame(mark_rows).to_csv(D/'panel_AB_values.csv',index=False);pd.DataFrame(bar_rows).to_csv(D/'panel_CD_values.csv',index=False)
for ext in ['png','svg','pdf']:fig.savefig(D/('fusion_capacity.'+ext),dpi=300,facecolor='white')
fig.savefig(D/'review.png',dpi=150,facecolor='white')
plt.close(fig)
caption='''Figure. Complementarity and limitations of five-expert building-load fusion on development data. (A,B) RMSLE for the four-expert equal mean, its fixed half blend with the hurdle predictor, and pointwise oracle convex-mixture bounds for four and five experts. Small gray points represent the individual forecast origins; larger symbols represent their unweighted mean. Oracle bounds use evaluation outcomes to select a value within each row's expert forecast interval and are not deployable predictions. The oracle quantities must not be presented as achieved forecasting results. (C,D) Mean proportions of observed outcomes above all five predictions, inside their interval, or below all five predictions, separately for all, zero-load and positive-load observations. Stacked fractions are averaged equally across origins. ASHRAE uses the June, July and August2016 origins, whose62-day windows overlap; CU-BEMS uses January, April, July and October2019 origins within one building. A and B use different RMSLE axis scales. These are descriptive diagnostics on reused development data; no uncertainty intervals or causal claims are shown.
'''
(D/'caption.txt').write_text(caption,encoding='utf8')
outputs=[D/name for name in ['fusion_capacity.png','fusion_capacity.svg','fusion_capacity.pdf','review.png','panel_AB_values.csv','panel_CD_values.csv','caption.txt']]
manifest={'status':'BUILT_PENDING_VISUAL_QA','source_pins':qa['source_pins'],'source_report_qa_sha256':sha(H/'report_qa.json'),'data_points_AB':len(mark_rows),'segments_CD':len(bar_rows),'native_svg_text':True,'script_sha256':sha(Path(__file__)),'outputs':{str(p):sha(p) for p in outputs}}
(D/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print('BUILT_FIGURE',len(mark_rows),len(bar_rows))
