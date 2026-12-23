"""Scientific plots from authenticated AutoTimes development CSVs only."""
from pathlib import Path
from datetime import datetime
import csv,hashlib,json,statistics

P=Path(__file__).resolve().parent
R=P/'completed_development_review_v1'
OUT=R/'scientific_figures_v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
def rows(name):
    with (R/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
    if not (R/'manifest.json').exists():
        print(json.dumps(dict(status='WAIT_AUTHENTICATED_AUTOTIMES_REVIEW',output_created=False)),flush=True);return
    assert not OUT.exists(),'Preserve existing or partial figures'
    report=read(R/'manifest.json')
    assert report['status']=='AUTHENTICATED_COMPLETE_AUTOTIMES_DEVELOPMENT_PENDING_FIGURES_AND_MANUSCRIPT'
    assert report['prediction_jobs']==72 and report['origin_score_cells']==32 and report['equal_origin_cells']==9
    for name,digest in report['outputs'].items():assert sha(R/name)==digest
    origin=rows('all32_origin_scores.csv');means=rows('all9_equal_origin_scores.csv');contrasts=rows('all4_direct_gpt2_control_contrasts.csv')
    assert len(origin)==32 and len(means)==9 and len(contrasts)==4
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.linewidth':.8,'savefig.facecolor':'white'})
    datasets=['ASHRAE development','CU-BEMS development']
    families=['AutoTimes_GPT2','AutoTimes_RandomFrozen','AutoTimes_NoLM']
    names={'AutoTimes_GPT2':'Pretrained GPT2','AutoTimes_RandomFrozen':'Random frozen GPT2',
        'AutoTimes_NoLM':'No LM','reference':'LightGBM','seasonal':'Weekly'}
    colors={'AutoTimes_GPT2':'#356E9A','AutoTimes_RandomFrozen':'#B97732','AutoTimes_NoLM':'#78834B',
        'reference':'#383838','seasonal':'#777777'}
    OUT.mkdir()
    def save(fig,stem):
        for ext in ['png','svg','pdf']:fig.savefig(OUT/(stem+'.'+ext),dpi=300)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(6.8,3.4),layout='constrained')
    for panel,(ax,dataset) in enumerate(zip(axes,datasets)):
        models=families+['reference']+(['seasonal'] if panel==1 else [])
        for y,model in enumerate(models):
            vals=[float(r['rmsle']) for r in origin if r['dataset']==dataset and r['model']==model]
            assert len(vals)==(3 if panel==0 else 4)
            offsets=[-.12,0,.12] if len(vals)==3 else [-.15,-.05,.05,.15]
            ax.scatter(vals,[y+o for o in offsets],s=22,facecolors='none',edgecolors=colors[model],linewidths=1)
            avg=next(float(r['equal_origin_rmsle']) for r in means if r['dataset']==dataset and r['model']==model)
            ax.scatter([avg],[y],s=42,marker='D',color=colors[model],edgecolors='#333333',linewidths=.5,zorder=4)
        ax.set_yticks(range(len(models)),[names[m] for m in models]);ax.invert_yaxis()
        ax.set_xlabel('RMSLE (mixed meter units)' if panel==0 else 'RMSLE (kW targets)')
        ax.set_title('a  ASHRAE' if panel==0 else 'b  CU-BEMS',loc='left',fontsize=10)
        ax.grid(axis='x',color='#E5E5E5',linewidth=.6);ax.set_axisbelow(True)
        ref=next(float(r['equal_origin_rmsle']) for r in means if r['dataset']==dataset and r['model']=='reference')
        ax.axvline(ref,color='#555555',ls='--',lw=.8)
    save(fig,'development_autotimes_scores')
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.8),layout='constrained')
    allgains=[]
    for panel,(ax,dataset) in enumerate(zip(axes,datasets)):
        bykey={(r['origin'],r['model']):float(r['rmsle']) for r in origin if r['dataset']==dataset}
        origins=sorted({r['origin'] for r in origin if r['dataset']==dataset})
        for y,control in enumerate(families[1:]):
            vals=[100*(bykey[(o,control)]-bykey[(o,'AutoTimes_GPT2')])/bykey[(o,control)] for o in origins]
            offsets=[-.12,0,.12] if len(vals)==3 else [-.15,-.05,.05,.15]
            ax.scatter(vals,[y+o for o in offsets],s=22,facecolors='none',edgecolors=colors[control],linewidths=1)
            gain=next(float(r['gain_percent']) for r in contrasts if r['dataset']==dataset and r['control']==control)
            ax.scatter([gain],[y],s=42,marker='D',color=colors[control],edgecolors='#333333',linewidths=.5,zorder=4)
            ax.text(gain,y-.32,f'{gain:+.2f}%',ha='center',va='center',fontsize=9,
                bbox={'facecolor':'white','edgecolor':'none','pad':1.5},zorder=5)
            allgains.extend(vals+[gain])
        ax.set_yticks([0,1],['GPT2 vs\nrandom frozen','GPT2 vs\nno LM']);ax.set_ylim(1.45,-.6)
        ax.axvline(0,color='#555555',ls='--',lw=.8);ax.grid(axis='x',color='#E5E5E5',lw=.6);ax.set_axisbelow(True)
        ax.set_title('a  ASHRAE' if panel==0 else 'b  CU-BEMS',loc='left',fontsize=10)
        ax.set_xlabel('RMSLE improvement (%)')
    lo=min([0]+allgains);hi=max([0]+allgains);pad=max((hi-lo)*.20,1)
    for ax in axes:ax.set_xlim(lo-pad,hi+pad)
    save(fig,'development_autotimes_gpt2_control_contrasts')
    captions={
        'development_autotimes_scores':'AutoTimes development RMSLE for pretrained GPT2, random frozen GPT2 and no-LM configurations. Open circles show origins, diamonds show equal-origin means and dashed lines mark LightGBM. Panel scales differ. All three arms use energy history only; the tree may use conditional future weather. The 72 jobs and stored-checkpoint replays preceded scoring. Single-seed finite-budget development comparisons do not establish independent accuracy or architectural superiority. No uncertainty intervals are shown.',
        'development_autotimes_gpt2_control_contrasts':'Direct pretrained GPT2 comparisons with random frozen GPT2 and no-LM controls. Positive values favor pretrained GPT2. Open circles show origin gains; diamonds and annotations compare equal-origin mean RMSLE rather than averaging origin gains. Panels share a percentage scale. Selected steps can differ despite the same maximum update allowance. No paired confidence interval was computed for these direct contrasts. The implementation adapts the author GPT2 method as detailed in the supplementary methods.'}
    write(OUT/'captions.json',captions)
    for name,digest in report['outputs'].items():assert sha(R/name)==digest
    outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}
    write(OUT/'manifest.json',dict(status='TWO_REAL_AUTOTIMES_SCIENTIFIC_FIGURES_PENDING_VISUAL_QA',
        time=datetime.now().astimezone().isoformat(),source_review_sha256=sha(R/'manifest.json'),
        source_csv_sha256={n:report['outputs'][n] for n in ['all32_origin_scores.csv','all9_equal_origin_scores.csv','all4_direct_gpt2_control_contrasts.csv']},
        outputs=outputs,code_sha256=sha(__file__),figures=2,formats=['png','svg','pdf'],
        visual_qa_complete=False,manuscript_integrated=False,new_target_decoding=False,model_selection=False))
    print(json.dumps(dict(status='TWO_REAL_AUTOTIMES_SCIENTIFIC_FIGURES_PENDING_VISUAL_QA',output=str(OUT))),flush=True)
if __name__=='__main__':main()
