"""Authenticated, descriptive adaptation comparison and exportable science plot."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from datetime import datetime
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;OUT=H/'development_review_v1'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
    assert not OUT.exists();parent=read(H/'summary.json');assert parent['status']=='COMPLETE_CHRONOS2_ADAPTATION_ABLATION' and parent['completed_jobs']==24 and not parent['primary_promoted'] and not parent['final_test_read']
    pins={str((H/'summary.json').resolve()):sha(H/'summary.json'),str(Path(__file__).resolve()):sha(__file__)}
    rows=[];steps=[];scores={}
    for item in parent['scores']:
        assert sha(item['path'])==item['sha256'];pins[item['path']]=item['sha256'];s=read(item['path'])
        assert s['status']=='COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING' and s['adaptation_arm']==item['arm']
        assert s['origin']==item['origin'] and not s['final_test_read'];pins.update(s['input_pins']);scores[item['origin'],item['arm']]=s
        m=s['metrics']['sequence_plus_fixed_fallback'];b=s['metrics']['fixed_LGB127'];assert m['rows']==b['rows'] and np.isfinite(m['rmsle']) and m['rmsle']>0
        rows.append(dict(origin=item['origin'],arm=item['arm'],rows=m['rows'],rmsle=m['rmsle'],fixed_LGB127_rmsle=b['rmsle'],fallback_rows=s['fallback_rows'],eligible_rows=s['eligible_rows']))
        if item['arm']=='full_finetune':
            for meter,detail in enumerate(s['fit_details']):
                assert detail['fine_tuning'] and detail['maximum_steps']==200 and 0<detail['selected_steps']<=200
                steps.append(dict(origin=item['origin'],meter=meter,selected_steps=detail['selected_steps'],maximum_steps=200,cap_selected=detail['selected_steps']==200))
    assert len(rows)==6 and len(steps)==12
    for p,d in pins.items():assert sha(p)==d,p
    table=pd.DataFrame(rows).sort_values(['origin','arm']);deltas=[]
    for origin in ['2016-06-01','2016-07-01','2016-08-01']:
        a=scores[origin,'expanded_no_update']['metrics']['sequence_plus_fixed_fallback'];b=scores[origin,'full_finetune']['metrics']['sequence_plus_fixed_fallback']
        assert a['rows']==b['rows'] and scores[origin,'expanded_no_update']['fallback_rows']==scores[origin,'full_finetune']['fallback_rows']
        assert scores[origin,'expanded_no_update']['metrics']['fixed_LGB127']==scores[origin,'full_finetune']['metrics']['fixed_LGB127']
        deltas.append(dict(origin=origin,expanded_no_update_rmsle=a['rmsle'],full_finetune_rmsle=b['rmsle'],relative_rmsle_decrease_pct=(1-b['rmsle']/a['rmsle'])*100,rows=a['rows']))
    delta=pd.DataFrame(deltas);OUT.mkdir();table.to_csv(OUT/'origin_scores.csv',index=False,float_format='%.17g');delta.to_csv(OUT/'matched_decreases.csv',index=False,float_format='%.17g');pd.DataFrame(steps).to_csv(OUT/'selected_updates.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.8),gridspec_kw={'width_ratios':[1.2,1]},layout='constrained')
    positions=np.arange(3);labels=['June 2016','July 2016','August 2016'];grey='#66717B';blue='#27638D';orange='#B36B34'
    for i,origin in enumerate(delta.origin):
        values=delta.loc[i,['expanded_no_update_rmsle','full_finetune_rmsle']].to_numpy(dtype='float64')
        axes[0].plot(values,[i,i],color='#B9BEC3',lw=1.5,zorder=1)
    axes[0].scatter(delta.expanded_no_update_rmsle,positions,s=48,marker='s',facecolors='white',edgecolors=grey,linewidths=1.2,label='Expanded, no update',zorder=3)
    axes[0].scatter(delta.full_finetune_rmsle,positions,s=48,marker='o',color=blue,label='Full fine-tuning',zorder=3)
    axes[0].set_yticks(positions,labels);axes[0].set_ylim(2.55,-.65);axes[0].set_xlabel('RMSLE (lower is better)');axes[0].set_title('a  Matched adaptation comparison',loc='left',fontweight='bold');axes[0].legend(loc='lower right',fontsize=8,frameon=False)
    combined=np.r_[delta.expanded_no_update_rmsle,delta.full_finetune_rmsle];span=np.ptp(combined) or .01;axes[0].set_xlim(combined.min()-span*.12,combined.max()+span*.15)
    for i,v in enumerate(delta.relative_rmsle_decrease_pct):
        axes[1].barh(i,v,height=.48,color=blue if v>=0 else orange,hatch=None if v>=0 else '//',edgecolor='white')
        axes[1].annotate(f'{v:+.2f}%',(v,i),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=9)
    axes[1].set_yticks(positions,labels);axes[1].set_ylim(2.55,-.65);axes[1].axvline(0,color=grey,lw=.8);axes[1].set_xlabel('RMSLE decrease vs no update (%)');axes[1].set_title('b  Relative change by origin',loc='left',fontweight='bold')
    lo=min(0,float(delta.relative_rmsle_decrease_pct.min()));hi=max(0,float(delta.relative_rmsle_decrease_pct.max()));padding=max((hi-lo)*.25,1);axes[1].set_xlim(lo-padding,hi+padding)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',color='#E7E7E7',lw=.6);ax.set_axisbelow(True)
    fig.set_layout_engine('constrained',rect=(0,.16,1,1));fig.text(.02,.015,'ASHRAE development; 62-day horizon; observed future weather; fixed seed.\nDescriptive comparison without confidence intervals; overlapping origin windows.',fontsize=8,color=grey)
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'chronos_adaptation.{ext}',dpi=600,bbox_inches='tight',pad_inches=.12)
    fig.savefig(OUT/'preview.png',dpi=160,bbox_inches='tight',pad_inches=.12);plt.close(fig)
    average=table.groupby('arm').rmsle.mean().to_dict();mean_gain=(1-average['full_finetune']/average['expanded_no_update'])*100
    caption='Matched Chronos2 adaptation on the three exposed ASHRAE development origins. Both arms use the same expanded93-patch decoder, weather-conditional inputs and direct-LightGBM fallback; full fine-tuning uses a preceding-period selector with a200-update cap. Panels show all-row RMSLE and its relative decrease against the expanded no-update control. One fixed seed, overlapping62-day windows and adaptive development preclude independent-test or universal superiority claims. Seven completed jobs were reused after authenticated process loss; all failure records were retained. The main H4 formula remains unchanged.'
    write(OUT/'review.json',dict(status='COMPLETE_AUTHENTICATED_SIX_DEVELOPMENT_SCORES_AND_DESCRIPTIVE_ADAPTATION_FIGURE',source_pins=pins,origin_scores=rows,deltas=deltas,mean_origin_rmsle=average,relative_mean_origin_rmsle_decrease_pct=mean_gain,selected_at_cap=sum(r['cap_selected'] for r in steps),selectors=12,caption=caption,independent_year_accuracy=False,training_seed_replicates=1,primary_candidate_changed=False,scope='Completed development adaptation comparison only; not the pending five downstream queues or independent-year evaluation',artifact_pins={str(p.resolve()):sha(p) for p in OUT.iterdir() if p.is_file()}))
    print(json.dumps(dict(mean_origin_rmsle=average,relative_mean_origin_rmsle_decrease_pct=mean_gain,selected_at_cap=sum(r['cap_selected'] for r in steps),deltas=deltas),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
