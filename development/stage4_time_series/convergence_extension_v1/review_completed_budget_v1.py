"""Review the completed prior-gated budget experiment and export science figures."""
from pathlib import Path
from datetime import datetime
import os,json,hashlib,math
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import fitz

ROOT=Path(__file__).resolve().parent
TS=ROOT.parent
OUT=ROOT/'completed_budget_review_v1'
SHA='dee40014d699e3dab842643d0c81e577e5856f01253bb79368493a140855f8dc'
FAMILIES=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']
ORIGINS=['2016-06-01','2016-07-01','2016-08-01']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(condition,message):
    if not condition:raise ValueError(message)
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)

def main():
    need(not OUT.exists(),'Preserve earlier reviews')
    release=read(ROOT/'release_v1.json');summary=read(ROOT/'summary_v1.json')
    need(sha(ROOT/'release_v1.json')==summary['release_sha256']==SHA,'Changed release')
    need(summary['status']=='COMPLETE_PRIOR_GATED1000_STEP_CONVERGENCE_COMPARISON' and summary['extended_jobs']==20 and summary['real_new_model_fits']==40,'Incomplete experiment')
    need(summary['final_test_read'] is False and summary['primary_promoted'] is False,'Wrong scope')
    predictions=read(ROOT/'predictions_summary_v1.json');gate=read(ROOT/'eligibility_v1.json')
    need(predictions['status']=='COMPLETE_ALL_GATED_EXTENSION_PREDICTIONS' and predictions['completed_jobs']==20,'Incomplete extension forecasts')
    need(sha(ROOT/'eligibility_v1.json')==predictions['eligibility_sha256'] and gate['outer_scores_used_for_gate'] is False,'Changed prior-validation gate')
    selected={(j['origin'],j['family'],j['meter']) for j in gate['jobs']}
    expected={(o,f,m) for o in ORIGINS for f in FAMILIES for m in range(4)}
    need(len(selected)==20 and len(gate['all72'])==72 and {(j['origin'],j['family'],j['meter']) for j in gate['all72']}==expected,'Changed population')
    pins={**release['pins'],**gate['source_pins'],**summary['score_pins']}
    def pin(p,expected=None):
        p=str(Path(p).resolve());d=sha(p)
        if expected is not None:need(d==expected,'Changed artifact '+p)
        need(p not in pins or pins[p]==d,'Conflicting artifact '+p);pins[p]=d
    for p in [ROOT/'summary_v1.json',ROOT/'release_v1.json',ROOT/'predictions_summary_v1.json',ROOT/'eligibility_v1.json',Path(__file__)]:pin(p)
    new_items={(j['origin'],j['family'],j['meter']):j for j in predictions['results']}
    need(len(new_items)==20 and set(new_items)==selected,'Wrong completed job roster')
    fitrows=[];prefixrows=[]
    for job in gate['all72']:
        key=(job['origin'],job['family'],job['meter']);old=Path(job['original_path'])
        old_receipt=read(old/'result.json');old_choice=read(old/'selected_steps.json')
        old_curve=[json.loads(line) for line in (old/'selection_curve.jsonl').read_text().splitlines()]
        vals=[r for r in old_curve if r['phase']=='validation' and 'ptl/val_loss' in r]
        need(vals and all(math.isfinite(r['ptl/val_loss']) for r in vals),'Invalid old validation')
        best=min(vals,key=lambda r:r['ptl/val_loss']);last=max(r['step'] for r in old_curve)
        need(old_choice['steps']==best['step']==job['selected_steps'] and old_choice['selection_final_step']==last==job['final_step'],'Wrong old selector replay')
        need((key in selected)==job['extend']==(last==200),'Gate uses wrong criterion')
        for p,d in old_receipt['artifact_pins'].items():pin(p,d)
        need(old_receipt['outer_target_values_read'] is False,'Outer feedback in original fit')
        detail=old_receipt['details'];new_choice=old_choice
        if key in selected:
            item=new_items[key];need(item['status']=='COMPLETE','Incomplete extended job')
            folder=Path(item['path']);receipt=read(folder/'result.json');pin(folder/'result.json',item['result_sha256'])
            need(receipt['family']==job['family'] and receipt['meter']==job['meter'] and str(receipt['origin'])[:10]==job['origin'],'Wrong new receipt identity')
            need(receipt['outer_target_values_read'] is False and receipt['final_test_read'] is False,'Target feedback in extended fit')
            detail=receipt['details'];new_choice=read(folder/'selected_steps.json')
            need(detail['selector_max_steps']==1000 and detail['direct_horizon_hours']==1488 and detail['checkpoint_reload_prediction_verified'] is True and detail['observed_future_target_feedback'] is False,'Wrong budget/reload/horizon')
            for p,d in receipt['artifact_pins'].items():pin(p,d)
            curve=[json.loads(line) for line in (folder/'selection_curve.jsonl').read_text().splitlines()]
            new_valid=[r for r in curve if r['phase']=='validation' and 'ptl/val_loss' in r]
            need(new_valid and all(math.isfinite(r['ptl/val_loss']) for r in new_valid),'Invalid extended validation')
            new_best=min(new_valid,key=lambda r:r['ptl/val_loss'])
            need(new_best['step']==new_choice['steps']==detail['selected_steps'] and new_choice['selection_final_step']==max(r['step'] for r in curve)<=1000,'Wrong extended selector choice')
            close(new_best['ptl/val_loss'],new_choice['best_validation_loss'])
            # Compare the common persisted validation steps, including duplicate
            # final-step callbacks when present, without assuming deterministic equality.
            before={r['step']:r['ptl/val_loss'] for r in vals};after={r['step']:r['ptl/val_loss'] for r in new_valid}
            common=sorted(set(before)&set(after));need(common,'Missing common validation prefix')
            prefixrows.append(dict(origin=job['origin'],family=job['family'],meter=job['meter'],common_validation_steps=len(common),maximum_common_validation_loss_difference=max(abs(before[s]-after[s]) for s in common)))
        fitrows.append(dict(origin=job['origin'],family=job['family'],meter=job['meter'],extended=key in selected,
                            original_selected_steps=old_choice['steps'],original_final_executed_steps=old_choice['selection_final_step'],
                            resulting_selected_steps=new_choice['steps'],resulting_final_executed_steps=new_choice['selection_final_step'],
                            resulting_selector_cap=1000 if key in selected else 200,
                            selected_step_changed=new_choice['steps']!=old_choice['steps']))
    scores=[];calculations=0
    for origin in ORIGINS:
        for family in FAMILIES:
            values={}
            for setting,folder in [('native200',TS/'scoring_v2'/f'{origin}_{family}'),('gated1000',ROOT/'scoring_v1'/f'{origin}_{family}')]:
                report=read(folder/'summary.json');pin(folder/'summary.json')
                need(report['status']=='COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING' and report['origin']==origin and report['family']==family and report['final_test_read'] is False,'Wrong score identity')
                for system in ['sequence_plus_fixed_fallback','fixed_LGB127']:
                    group_path=folder/f'{system}_groups.csv';pin(group_path);g=pd.read_csv(group_path)
                    need(not g[['building_id','meter','site_id']].duplicated().any() and (g.n>0).all() and np.isfinite(g.sse).all() and (g.sse>=0).all(),'Invalid score groups')
                    metric=report['metrics'][system];need(int(g.n.sum())==metric['rows'],'Observed coverage differs')
                    close(g.sse.sum(),metric['sse']);close(np.sqrt(g.sse.sum()/g.n.sum()),metric['rmsle']);close(np.sqrt(g.sse/g.n).mean(),metric['macro_stream_rmsle']);calculations+=3
                values[setting]=report
            a,b=values['native200'],values['gated1000']
            need(a['eligible_rows']==b['eligible_rows'] and a['fallback_rows']==b['fallback_rows'],'Fallback population differs')
            for field in ['rows','rmsle','sse']:close(a['metrics']['fixed_LGB127'][field],b['metrics']['fixed_LGB127'][field])
            first=a['metrics']['sequence_plus_fixed_fallback'];second=b['metrics']['sequence_plus_fixed_fallback']
            need(first['rows']==second['rows'],'Paired neural coverage differs')
            scores.append(dict(origin=origin,family=family,observed_rows=first['rows'],native200_rmsle=first['rmsle'],gated1000_rmsle=second['rmsle'],
                               rmsle_improvement_pct=100*(1-second['rmsle']/first['rmsle']),extended_meter_jobs=sum((origin,family,m) in selected for m in range(4))))
    for p,d in pins.items():need(sha(p)==d,'Source changed during review '+p)
    df=pd.DataFrame(scores);fits=pd.DataFrame(fitrows);prefix=pd.DataFrame(prefixrows)
    aggregate=[]
    for family in FAMILIES:
        group=df[df.family==family];a=group.native200_rmsle.mean();b=group.gated1000_rmsle.mean()
        aggregate.append(dict(family=family,native200_mean_rmsle=a,gated1000_mean_rmsle=b,rmsle_improvement_pct=100*(1-b/a),
                              extended_meter_jobs=int(fits.loc[(fits.family==family)&fits.extended].shape[0])))
    means=pd.DataFrame(aggregate)
    OUT.mkdir();df.to_csv(OUT/'per_origin_budget_comparison.csv',index=False);means.to_csv(OUT/'equal_origin_budget_means.csv',index=False)
    fits.to_csv(OUT/'all72_selection_choices.csv',index=False);prefix.to_csv(OUT/'extended20_common_validation_prefix.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.8),gridspec_kw={'width_ratios':[1,1.2]})
    colors=['#2A789F','#BE742E','#8F659D'];markers=['o','s','^'];offsets=[-.14,0,.14]
    for i,origin in enumerate(ORIGINS):
        subset=df[df.origin==origin].set_index('family').loc[FAMILIES]
        left.scatter(subset.rmsle_improvement_pct,np.arange(6)+offsets[i],s=36,marker=markers[i],facecolors='none',edgecolors=colors[i],linewidths=1.1,label=['Jun 2016','Jul 2016','Aug 2016'][i])
    left.scatter(means.rmsle_improvement_pct,np.arange(6),s=35,c='#242424',marker='D',label='Equal-origin mean contrast',zorder=4)
    left.set_yticks(range(6),FAMILIES);left.invert_yaxis();left.set_xlim(-1.15,3.35);left.axvline(0,color='#555555',lw=.9)
    left.set_xlabel('RMSLE improvement over native 200-step recipe (%)\nPositive values indicate lower error')
    left.set_title('(a) Complete-origin budget comparison',loc='left',fontweight='bold',pad=12);left.grid(axis='x',color='#E6E6E6',lw=.7);left.set_axisbelow(True)
    right.set_yticks(range(6),[f'{f}  (n={int(means.iloc[i].extended_meter_jobs)})' for i,f in enumerate(FAMILIES)]);right.invert_yaxis()
    for i,family in enumerate(FAMILIES):
        subset=fits[(fits.family==family)&fits.extended].sort_values(['origin','meter']);ys=i+np.linspace(-.25,.25,len(subset))
        for y,(_,row) in zip(ys,subset.iterrows()):right.plot([row.original_selected_steps,row.resulting_selected_steps],[y,y],c='#B4B4B4',lw=.8,zorder=1)
        right.scatter(subset.original_selected_steps,ys,marker='o',s=22,facecolors='none',edgecolors='#666666',lw=.9,label='Original selected step' if i==0 else None,zorder=2)
        right.scatter(subset.resulting_selected_steps,ys,marker='s',s=22,c='#2A789F',label='Extended selected step' if i==0 else None,zorder=3)
    right.axvline(200,c='#888888',ls='--',lw=.8);right.axvline(1000,c='#888888',ls=':',lw=.8);right.set_xlim(0,1040);right.set_xticks([0,200,400,600,800,1000])
    right.set_xlabel('Historically selected refit steps\nDashed: original cap 200; dotted: extended cap 1,000')
    right.set_title('(b) All 20 eligible meter-level reruns',loc='left',fontweight='bold',pad=12);right.grid(axis='x',c='#E6E6E6',lw=.7);right.set_axisbelow(True)
    left.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,frameon=False,fontsize=8);right.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=1,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.085,right=.985,top=.89,bottom=.29,wspace=.43)
    fig.text(.085,.015,'ASHRAE development only; three overlapping 62-day origins; fixed configuration and seed. Origin marks are observations, not confidence intervals.',fontsize=8,color='#555555')
    stem=OUT/'prior_gated_training_budget'
    for ext in ['png','svg','pdf']:fig.savefig(str(stem)+'.'+ext,dpi=600,facecolor='white')
    fig.savefig(OUT/'preview.png',dpi=130,facecolor='white');plt.close(fig)
    with Image.open(OUT/'preview.png') as im:im.convert('L').save(OUT/'grayscale_preview.png')
    with fitz.open(str(stem)+'.pdf') as pdf:
        need(len(pdf)==1 and bool(pdf[0].get_text()),'Vector PDF text missing')
        fonts=[dict(xref=f[0],embedded=bool(pdf.extract_font(f[0])[3])) for f in pdf[0].get_fonts()]
        need(fonts and all(f['embedded'] for f in fonts),'PDF fonts not embedded')
    selected_fits=fits[fits.extended]
    cap_counts=dict(new_selected_at1000=int((selected_fits.resulting_selected_steps==1000).sum()),new_executed_at1000=int((selected_fits.resulting_final_executed_steps==1000).sum()),
                    changed_selected_step=int(selected_fits.selected_step_changed.sum()),max_selected_step=int(selected_fits.resulting_selected_steps.max()),max_executed_step=int(selected_fits.resulting_final_executed_steps.max()))
    caption='Prior-validation-gated training-budget comparison on ASHRAE development data. Panel (a) retains all six native neural families and the June, July and August 2016 origins. Open marks show origin-wise RMSLE changes; black diamonds compare equal-origin mean RMSLE rather than averaging percentage changes. Positive values favor the extended recipe. Panel (b) shows all 20 meter-origin jobs whose original selector executed the 200-step maximum; this criterion differs from choosing the best validation loss at step 200. Each connected pair shows the selected refit steps before and after rerunning with a 1,000-step maximum. The other 52 jobs retain their original earlier-stopped forecasts. These 20 reruns comprise 40 selector/refit fits, with no outer-score gate. All extended selectors stopped by step 475 and selected at most step 400; none reached 1,000. Early stopping under one configuration and seed does not prove general convergence. Complete forecasts cover 1,488 hours with shared fixed LightGBM fallback. ASHRAE retains mixed meter units; this is not an independent-year result, external replication or architecture-wide ranking. No confidence intervals are displayed.'
    (OUT/'caption.txt').write_text(caption,encoding='utf8')
    lines=['Results','The prior-validation gate selected 20 of 72 meter-origin jobs for a maximum-budget increase from 200 to 1,000 steps. All 20 reruns and 40 new fits completed; 52 earlier-stopped forecasts were reused. The six equal-origin mean comparisons are:']
    for row in aggregate:lines.append(f"{row['family']}: {row['native200_mean_rmsle']:.6f} to {row['gated1000_mean_rmsle']:.6f}; relative improvement {row['rmsle_improvement_pct']:+.3f}%.")
    lines+=['All extended selectors stopped by step 475 and chose no more than 400 refit steps; none reached the 1,000-step maximum. The gate was based on final executed selection step, rather than best selected step or outer forecast error.',
            'Discussion','The tested budget increase yields small, family-dependent changes and does not establish a broad architectural gain. This provides a direct check of the compact native budget under the retained early-stopping rule. It does not exhaust configurations, training seeds, alternative patience or optimizers, and it has no external-dataset replication. The three overlapping development origins and the adaptive use of these data remain limitations. No primary-method promotion follows.',
            'Verification scope','The review authenticates original selectors, new saved-model/forecast receipt artifacts, paired score reports and stored group arithmetic. It does not refit models, independently rescore native target rows or rerun checkpoint inference. Common validation-prefix differences are retained in the accompanying CSV.']
    (OUT/'manuscript_additions.txt').write_text('\n\n'.join(lines),encoding='utf8')
    outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}
    result=dict(status='PASS_COMPLETE20_EXTENSIONS72_SELECTORS18_PAIRED_SCORE_RECORDS_AND_SCIENTIFIC_EXPORTS',checked_at=datetime.now().astimezone().isoformat(),
                release_sha256=SHA,source_pins=pins,outputs=outputs,original_meter_jobs=72,new_meter_jobs=20,new_model_fits=40,reused_jobs=52,
                paired_origin_family_comparisons=18,stored_group_arithmetic_checks=calculations,cap_checks=cap_counts,mean_comparisons=aggregate,
                common_validation_prefix_max_difference=float(prefix.maximum_common_validation_loss_difference.max()),pdf_fonts=fonts,
                final_test_read=False,primary_promoted=False,raw_target_scoring_rerun=False,inference_replayed_by_this_review=False,
                visual_qa='Awaiting full-size color and grayscale inspection')
    with (OUT/'validation.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:result[k] for k in ['status','cap_checks','mean_comparisons','common_validation_prefix_max_difference']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
