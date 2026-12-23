"""Publication figure from validated saved scores; no new statistical interval or fitting."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
v=json.loads((H/'validation.json').read_text(encoding='utf8'))
assert v['independent_filter_replay_omission_contrasts']==64
for p,h in v['output_pins'].items():assert sha(Path(p))==h
s=pd.read_csv(H/'site_origin_scores.csv');m=pd.read_csv(H/'site_mean_scores.csv')
selected=['hurdle_half','history_conditioning']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10.5,
 'axes.titlesize':11,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
fig,axs=plt.subplots(1,2,figsize=(7.8,7.8),sharex=True,sharey=True)
fig.subplots_adjust(left=.11,right=.98,bottom=.23,top=.875,wspace=.17)
colors=['#0072B2','#D18222','#86558C'];markers=['o','s','^'];origins=['2016-06-01','2016-07-01','2016-08-01']
titles=['(a) Half hurdle + half E4\nversus E4','(b) Conditioned three-expert gate\nversus generic gate']
plotted=[]
for ax,contrast,title in zip(axs,selected,titles):
    q=s[s.contrast==contrast];means=m[m.contrast==contrast].sort_values('site_id')
    assert len(q)==48 and len(means)==16
    ax.set_title(title,pad=12);ax.axvline(0,color='#333333',lw=1.1,zorder=1)
    for j,origin in enumerate(origins):
        x=q[q.origin==origin].sort_values('site_id')
        assert x.site_id.tolist()==list(range(16))
        ax.scatter(x.gain_pct,x.site_id+(j-1)*.19,s=30,marker=markers[j],facecolors='none',edgecolors=colors[j],linewidths=1.05,zorder=3)
        for _,r in x.iterrows():plotted.append(dict(panel=contrast,site_id=int(r.site_id),origin=origin,point_type='origin',gain_pct=float(r.gain_pct),rows=int(r.rows),streams=int(r.streams)))
    ax.scatter(means.gain_pct,means.site_id,s=29,marker='D',color='#222222',zorder=4)
    for _,r in means.iterrows():plotted.append(dict(panel=contrast,site_id=int(r.site_id),origin='equal_origin_mean',point_type='aggregate',gain_pct=float(r.gain_pct),rows=None,streams=None))
    ax.set_yticks(range(16));ax.set_yticklabels([f'Site {i:02d}' for i in range(16)])
    ax.set_xlim(-12,24);ax.set_xticks([-10,-5,0,5,10,15,20]);ax.set_ylim(15.65,-.65)
    ax.grid(axis='x',color='#E0E0E0',lw=.6);ax.grid(axis='y',color='#EEEEEE',lw=.55)
    ax.set_axisbelow(True);ax.spines[['right','top']].set_visible(False)
    for side in ['left','bottom']:ax.spines[side].set_color('#777777');ax.spines[side].set_linewidth(.7)
    ax.tick_params(axis='both',labelsize=9.2,length=3)
    ax.set_xlabel('RMSLE improvement (%)\nPositive values indicate lower error',labelpad=9)
handles=[Line2D([],[],marker=markers[i],linestyle='none',markerfacecolor='none',markeredgecolor=colors[i],markersize=6,label=label) for i,label in enumerate(['June 2016','July 2016','August 2016'])]
handles.append(Line2D([],[],marker='D',linestyle='none',color='#222222',markersize=5,label='Equal-origin mean'))
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.985),ncol=4,frameon=False,fontsize=9,columnspacing=1.2,handletextpad=.4)
fig.text(.11,.105,'ASHRAE development data: 16 sites and three forecast origins. Both panels use the same x-axis range.',fontsize=8.2)
fig.text(.11,.079,'Open symbols show individual origins; black diamonds compare equal-origin mean RMSLE within each site.',fontsize=8.2)
fig.text(.11,.053,'Point estimates only; no confidence intervals. These fitted-model diagnostics are not held-out-site validation.',fontsize=8.2)
fig.canvas.draw()
# Numerical chart bindings and figure-bound text checks precede visual inspection.
assert len(plotted)==128
for ax in axs:
    assert ax.get_xlim()==(-12.,24.)
    for collection in ax.collections:
        offsets=collection.get_offsets();assert np.isfinite(offsets).all()
        assert (offsets[:,0]>=-12).all() and (offsets[:,0]<=24).all()
for artist in [*fig.texts,*fig.legends,*[a.title for a in axs]]:
    b=artist.get_window_extent(fig.canvas.get_renderer());w,h=fig.canvas.get_width_height()
    assert b.x0>=0 and b.y0>=0 and b.x1<=w+1 and b.y1<=h+1,(artist,b)
for ext in ['png','svg','pdf']:fig.savefig(H/f'spatial_site_sensitivity.{ext}',dpi=300)
pd.DataFrame(plotted).to_csv(H/'figure_plotted_values.csv',index=False,encoding='utf-8-sig')
caption=('Figure 3. Site-specific RMSLE changes in the completed ASHRAE development comparisons. '
 '(a) Half hurdle plus half E4 versus E4; E4 averages LightGBM, weekly history, Chronos2 and TimesFM3 in log target space. '
 '(b) Historically conditioned versus generic gating in the separate LightGBM–weekly–hurdle pool. '
 'Positive values indicate lower RMSLE. Open symbols denote the June, July and August 2016 forecast origins; '
 'black diamonds compare equal-origin mean RMSLE within each site, rather than averaging origin-wise percentages. '
 'Panels share the same horizontal scale. The half-hurdle blend improves 13 of 16 sites, and the conditioned gate improves 11. '
 'No confidence interval or significance test is shown. Site-specific diagnostics and omission sensitivity use previously fitted models '
 'and do not establish performance on unseen sites.')
(H/'Figure_3_caption.txt').write_text(caption,encoding='utf8')
out=['spatial_site_sensitivity.png','spatial_site_sensitivity.svg','spatial_site_sensitivity.pdf','figure_plotted_values.csv','Figure_3_caption.txt']
manifest=dict(status='NUMERIC_QA_PASS_VISUAL_QA_PENDING',source_validation_sha256=sha(H/'validation.json'),
 source_pins={str(H/name):sha(H/name) for name in ['site_origin_scores.csv','site_mean_scores.csv','plot.py']},
 output_pins={str(H/name):sha(H/name) for name in out},plotted_points=128,origins=3,sites=16,comparisons=2,
 dimensions_inches=[7.8,7.8],png_dpi=300,common_x_limits=[-12,24],confidence_intervals=False,new_model_fits=0,new_target_reads=False)
(H/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(manifest,ensure_ascii=False))
