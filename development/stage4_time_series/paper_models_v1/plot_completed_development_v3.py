"""Compact publication figures from authenticated complete development tables."""
from pathlib import Path
import csv,json,hashlib,statistics
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
from review_completed_development_v1 import FAMILIES,COLORS

P=Path(__file__).resolve().parent
SOURCE=P/'completed_development_review_v1'
DEST=SOURCE/'scientific_figures_v3'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write_json(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
    assert not DEST.exists(),'Preserve previous render'
    source_manifest=read(SOURCE/'manifest.json')
    assert source_manifest['prediction_jobs']==96 and source_manifest['origin_score_cells']==39
    for name,digest in source_manifest['outputs'].items():assert sha(SOURCE/name)==digest
    rows=list(csv.DictReader((SOURCE/'all39_origin_scores.csv').open(encoding='utf-8-sig',newline='')))
    for r in rows:r['rmsle']=float(r['rmsle'])
    contrasts=list(csv.DictReader((SOURCE/'all4_direct_timemae_contrasts.csv').open(encoding='utf-8-sig',newline='')))
    for r in contrasts:r['gain_percent']=float(r['gain_percent'])
    datasets=['ASHRAE development','CU-BEMS development']
    names={'ConvTimeNet':'ConvTimeNet','TimeMAE_scratch':'TimeMAE (200)',
           'TimeMAE_SSL':'TimeMAE (SSL)','TimeMAE_scratch400':'TimeMAE (400)',
           'reference':'LightGBM','seasonal':'Weekly'}
    # Metadata checks read Parquet footers only, not targets or forecast values.
    predictions=read(P/'predictions_summary_v1.json');metadata=[]
    for job in predictions['results']:
        folder=Path(job['path']);receipt=read(folder/'result.json')
        assert sha(folder/'result.json')==job['result_sha256']
        path=folder/'predictions_with_fallback_required.parquet'
        assert source_manifest['source_pins'][str(path)]==receipt['prediction_sha256']
        n=pq.ParquetFile(path).metadata.num_rows
        assert n==receipt['all_rows'],(str(path),n,receipt['all_rows'])
        full=pq.ParquetFile(folder/'full_eligible_horizons.parquet').metadata.num_rows
        assert full==receipt['details']['forecast_series']*1488
        metadata.append({k:job[k] for k in ['dataset','origin','family','meter']}|
                        {'metadata_rows':n,'full_eligible_forecast_rows':full})
    assert len(metadata)==96
    DEST.mkdir()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none',
                        'axes.linewidth':.8,'savefig.facecolor':'white'})
    for grayscale in [False,True]:
        palette={k:('#555555' if grayscale else v) for k,v in COLORS.items()}
        fig,axes=plt.subplots(1,2,figsize=(6.8,4.0),layout='constrained')
        for panel,(ax,dataset) in enumerate(zip(axes,datasets)):
            models=FAMILIES+['reference']+(['seasonal'] if panel else [])
            for y,model in enumerate(models):
                vals=[r['rmsle'] for r in rows if r['dataset']==dataset and r['model']==model]
                offsets=[-.13,0,.13] if len(vals)==3 else [-.15,-.05,.05,.15]
                ax.scatter(vals,[y+v for v in offsets],s=23,facecolors='none',edgecolors=palette[model],lw=1)
                ax.scatter([statistics.mean(vals)],[y],s=42,marker='D',color=palette[model],edgecolors='#333333',lw=.5)
            ax.set_yticks(range(len(models)),[names[x] for x in models]);ax.invert_yaxis()
            ax.set_title(('a  ASHRAE','b  CU-BEMS')[panel],loc='left',fontsize=11)
            ax.set_xlabel(('RMSLE (mixed meter units)','RMSLE (kW targets)')[panel],fontsize=9)
            ax.grid(axis='x',color='#E5E5E5',lw=.6);ax.set_axisbelow(True)
            reference=statistics.mean(r['rmsle'] for r in rows if r['dataset']==dataset and r['model']=='reference')
            ax.axvline(reference,color='#555555',ls='--',lw=.8);ax.margins(x=.12)
        save(fig,'development_convtimenet_timemae_scores',grayscale)
        fig,axes=plt.subplots(1,2,figsize=(6.8,3.2),layout='constrained');values=[]
        for panel,(ax,dataset) in enumerate(zip(axes,datasets)):
            lookup={(r['origin'],r['model']):r['rmsle'] for r in rows if r['dataset']==dataset}
            origins=sorted({r['origin'] for r in rows if r['dataset']==dataset})
            for y,candidate in enumerate(['TimeMAE_SSL','TimeMAE_scratch400']):
                points=[100*(lookup[(o,'TimeMAE_scratch')]-lookup[(o,candidate)])/lookup[(o,'TimeMAE_scratch')] for o in origins]
                gain=next(r['gain_percent'] for r in contrasts if r['dataset']==dataset and r['candidate']==candidate)
                values.extend(points+[gain]);offsets=[-.13,0,.13] if len(points)==3 else [-.15,-.05,.05,.15]
                ax.scatter(points,[y+o for o in offsets],s=23,facecolors='none',edgecolors=palette[candidate],lw=1)
                ax.scatter([gain],[y],s=42,marker='D',color=palette[candidate],edgecolors='#333333',lw=.5)
                ax.annotate(f'{gain:+.2f}%',(gain,y),xytext=(0,20),textcoords='offset points',ha='center',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',pad=1))
            ax.set_yticks([0,1],['SSL vs\nscratch 200','Scratch 400 vs\nscratch 200']);ax.set_ylim(1.5,-.5)
            ax.set_title(('a  ASHRAE','b  CU-BEMS')[panel],loc='left',fontsize=11)
            ax.set_xlabel('RMSLE improvement (%)',fontsize=9)
            ax.axvline(0,color='#555555',ls='--',lw=.8);ax.grid(axis='x',color='#E5E5E5',lw=.6);ax.set_axisbelow(True)
        lo=min([0]+values);hi=max([0]+values);pad=max(2,(hi-lo)*.2)
        for ax in axes:ax.set_xlim(lo-pad,hi+pad)
        save(fig,'development_timemae_ssl_budget_contrasts',grayscale)
    write_json(DEST/'parquet_metadata_checks_96.json',dict(status='PASS_ALL96_PARQUET_ROW_COUNTS_AND_FULL_ELIGIBLE_HORIZONS',
               checks=metadata,forecast_values_decoded=False,targets_decoded=False))
    write_json(DEST/'manifest.json',dict(status='COMPACT_DEVELOPMENT_FIGURES_PENDING_VISUAL_QA',
               time=datetime.now().astimezone().isoformat(),source_manifest_sha256=sha(SOURCE/'manifest.json'),
               source_code_sha256=sha(__file__),publication_width_inches=6.8,outputs={p.name:sha(p) for p in DEST.iterdir()},
               captions_source_sha256=sha(SOURCE/'captions.json'),grayscale_qa_renders=True,
               manuscript_updated=False,independent_year_accuracy=False))
    print('COMPLETE_COMPACT_DEVELOPMENT_FIGURES_AND96_METADATA_CHECKS',flush=True)

def save(fig,name,gray):
    for ext in (['png'] if gray else ['png','svg','pdf']):fig.savefig(DEST/(name+('_grayscale_qa' if gray else '')+'.'+ext),dpi=300)
    plt.close(fig)

if __name__=='__main__':main()
