"""Export matched-budget scientific figure from verified completed comparisons."""
from pathlib import Path
import json, csv, hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figure_v1'
SOURCE=ROOT/'results/checked16_contrasts.csv'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    review_path=ROOT/'completed_report_verification.json'
    review=json.loads(review_path.read_text(encoding='utf-8'))
    assert review['status']=='PASS_COMPLETED_REPORT_PINS_ROSTERS_AND_INDEPENDENT_ARITHMETIC'
    validation=ROOT/'results/validation.json'
    assert sha(validation)==review['inputs'][str(validation)]
    v=json.loads(validation.read_text(encoding='utf-8'))
    assert sha(SOURCE)==v['output_pins'][str(SOURCE)]
    with SOURCE.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    pairs=[('TimeXLNumAdapt_800','TimeXLNumAdapt_200','Prototype: 800 vs 200 steps'),
           ('MatchedConvReg_800','MatchedConvReg_200','Matched CNN: 800 vs 200 steps'),
           ('TimeXLNumAdapt_200','MatchedConvReg_200','Prototype vs CNN: 200 steps'),
           ('TimeXLNumAdapt_800','MatchedConvReg_800','Prototype vs CNN: 800 steps')]
    selected=[]
    for ds in ['main','external']:
        for a,b,label in pairs:
            found=[r for r in rows if (r['dataset'],r['candidate'],r['reference'])==(ds,a,b)]
            assert len(found)==1
            selected.append(dict(**found[0],display_label=label))
    assert len(selected)==8
    OUT.mkdir(exist_ok=True)
    with (OUT/'plotted_data.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                         'axes.edgecolor':'#414141','axes.labelcolor':'#252525',
                         'text.color':'#252525','xtick.color':'#414141','ytick.color':'#252525'})
    fig,axes=plt.subplots(1,2,figsize=(8.0,3.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.35,right=.98,bottom=.27,top=.84,wspace=.12)
    geometry=[]
    for ax,ds,title in zip(axes,['main','external'],['(a) ASHRAE: 3 origins','(b) CU-BEMS: 4 origins']):
        ax.set_title(title,loc='left',pad=14)
        ax.axhspan(-.5,1.5,color='#f3f3f3',zorder=0)
        ax.axvline(0,color='#454545',lw=.9,zorder=1)
        ax.axhline(1.5,color='#c7c7c7',lw=.7,zorder=1)
        for index,r in enumerate(x for x in selected if x['dataset']==ds):
            y=3-index;gain=float(r['gain_pct']);low=float(r['lower95']);high=float(r['upper95'])
            assert low<=gain<=high
            mark='s' if index==1 else 'o'
            ax.errorbar(gain,y,xerr=[[gain-low],[high-gain]],fmt=mark,
                        color='#245d80',mfc='white' if index>=2 else '#245d80',
                        mec='#245d80',markersize=5,capsize=3,elinewidth=1.1,zorder=3)
            ax.annotate(f'{gain:+.3f}%',(gain,y),xytext=(0,9),textcoords='offset points',
                        ha='center',va='bottom',fontsize=8.4)
            geometry.append(dict(dataset=ds,index=index,x=gain,left=low,right=high,y=y))
        ax.set_yticks(range(4),[p[2] for p in reversed(pairs)])
        ax.set_ylim(-.55,3.55);ax.set_xlim(-1.25,5.45);ax.set_xticks([-1,0,1,2,3,4,5])
        ax.grid(axis='x',color='#e4e4e4',linewidth=.6,zorder=0)
        ax.tick_params(axis='y',length=0,pad=10)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
    axes[1].tick_params(labelleft=False)
    fig.text(.665,.14,'Relative RMSLE improvement (%)',ha='center',fontsize=9)
    fig.text(.02,.072,'Positive values favor the first named configuration; points show equal-origin mean RMSLE contrasts.',fontsize=8)
    fig.text(.02,.022,'Exploratory 95% paired bootstrap intervals; one training seed. Prototype denotes a limited numerical adaptation.',fontsize=8)
    artists=fig.findobj(matplotlib.text.Text)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
    checked=0
    for artist in artists:
        if artist.get_visible() and artist.get_text():
            box=artist.get_window_extent(renderer)
            assert box.x0>=bounds.x0-1 and box.x1<=bounds.x1+1,artist.get_text()
            assert box.y0>=bounds.y0-1 and box.y1<=bounds.y1+1,artist.get_text()
            checked+=1
    for extension in ['png','pdf','svg']:
        fig.savefig(OUT/f'budget_and_module_effects.{extension}',dpi=300,facecolor='white')
    plt.close(fig)
    caption=('Figure Sx. Matched effects of training budget and the numerical prototype module. '
             'The upper two rows compare 800-step versus 200-step maximum training budgets within each architecture; '
             'the lower two compare the prototype with its matched CNN at each budget. Actual refit steps were '
             'selected from historical validation before each forecast origin. Relative improvement is '
             '100 × (1 − candidate/reference), calculated from equal-origin mean RMSLE; positive values favor '
             'the first named configuration. ASHRAE uses June, July and August 2016 origins; CU-BEMS uses January, '
             'April, July and October 2019. All forecasts span 1,488 hours. Intervals are exploratory 95% paired '
             'percentile bootstrap intervals from 2,000 replicates: sites for ASHRAE and shared seven-day time '
             'blocks for CU-BEMS. They do not correct for multiple comparisons, adaptive development or '
             'training-seed variability. CU-BEMS is one physical building. The numerical prototype is a limited '
             'TimeXL-inspired adaptation without the text/LLM components, not a full reproduction. The comparison '
             'with the differently weather-informed LGB reference is retained in the complete report, not this '
             'matched-information figure. No reserved final-test outcomes are shown.\n')
    (OUT/'caption.txt').write_text(caption,encoding='utf-8')
    check=dict(status='RENDERED_DATA_CHECKED_VISUAL_QA_PENDING',plotted_contrasts=8,
               text_bounds_checked=checked,identical_panel_scales=True,
               numerical_geometry=geometry,new_model_fits=0,new_target_reads=False,
               inputs={str(p):sha(p) for p in [SOURCE,validation,review_path,Path(__file__)]},
               output_pins={str(OUT/name):sha(OUT/name) for name in [
                   'plotted_data.csv','caption.txt','budget_and_module_effects.png',
                   'budget_and_module_effects.pdf','budget_and_module_effects.svg']})
    (OUT/'validation.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':check['status'],'contrasts':8,'text_bounds_checked':checked,'directory':str(OUT)},ensure_ascii=False))

if __name__=='__main__':main()
