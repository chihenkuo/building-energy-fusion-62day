"""Synthetic renderer checks only; no actual forecast or target file is opened."""
from pathlib import Path
from copy import deepcopy
import json
import math
import numpy as np
import pandas as pd
from PIL import Image
import fitz
import plot_independent_closeout_v1 as plots

H=Path(__file__).resolve().parent
OUT=H/'synthetic_independent_figure_check_v1'

def fixture():
    release=json.loads((H/'final_evaluation_release_v1.json').read_text(encoding='utf-8'))
    rows=[]
    for ds in plots.DATASETS:
        for j,origin in enumerate(plots.canonical_origins(ds)):
            for i,model in enumerate(plots.METHODS):
                value=(.9+.05*j+.035*i) if ds=='bdg2017' else (.3+.04*j-.012*i)
                # Explicit zero comparator exercises undefined relative improvement.
                if ds=='bdg2017' and j==0 and i==1:value=0.
                rows.append(dict(dataset=ds,origin=origin,model=model,
                    target_unit=release['target_units'][ds],observed_rows=600,
                    metadata_rows=744,sse=value**2*600,rmsle=value))
    lookup={(r['dataset'],r['origin'],r['model']):r for r in rows}
    contrasts=[]
    for family in release['statistical_analysis']['families']:
        for c in family['contrasts']:
            origins=plots.canonical_origins(c['dataset'])
            if family['scope']==plots.SCOPES[0]:origins=origins[:1]
            a,b=[float(np.mean([lookup[(c['dataset'],o,c[k])]['rmsle'] for o in origins])) for k in ('candidate','control')]
            gain=None if b==0 else 100*(1-a/b)
            bounds=None if gain is None else [gain-4.,gain+5.]
            empty=0
            if c['dataset']=='cofactor2021' and c['control']=='ordinary_hurdle' and len(origins)==4:
                bounds=None;empty=1
            # A percentile interval need not contain its original-sample estimate.
            if c['dataset']=='cofactor2021' and c['control']=='equal4' and len(origins)==1:
                bounds=[gain+1.,gain+2.]
            contrasts.append(dict(**c,scope=family['scope'],family_name=family['name'],
                origins=origins,family_size=10,replicates_requested=10000,seed=20261010,
                family_size_derived_from_full_declaration=True,
                point={'candidate_rmsle':a,'control_rmsle':b,'gain_pct':gain},
                intervals={'gain_pct':bounds},interval_status='COMPUTED' if bounds is not None else 'SUPPRESSED_DEGENERATE_RESAMPLES',
                empty_resamples=empty,zero_control_resamples=int(gain is None),
                quantile_tails=[.0025,.9975],cluster_ids=[1,2,3],
                cluster_unit='site' if c['dataset']=='bdg2017' else 'building',
                coverage=[{'origin':o,'metadata_clusters':3,'observed_clusters':3,'observed_rows':600} for o in origins]))
    score=dict(status='COMPLETE_BOUND_SCORING_AND_FROZEN_INTERVALS_NO_MODEL_SELECTION',
        model_fits=0,uncertainty_intervals_computed=True,per_origin_metrics=rows,
        statistical_analysis={'status':'COMPLETE_ALL_FROZEN_CLUSTER_CONTRASTS','count':20,'contrasts':contrasts})
    reports=[]
    for ds in plots.DATASETS:
        for j,origin in enumerate(plots.canonical_origins(ds)):
            for i,model in enumerate(plots.METHODS):
                p={'meter':0,'metadata_days':31,'complete_observed_days':0 if j==2 else 20,
                   'excluded_incomplete_days':31 if j==2 else 11,
                   'units':{'hourly_native':'kWh_per_hour_interval','daily_total':'kWh_per_day','daily_max_hour_interval':'kW_mean_over_one_hour'}}
                for k,field in enumerate(('hourly_native','daily_total','daily_max_hour_interval')):
                    n=600 if k==0 else p['complete_observed_days']
                    rmse=(2.+i*.3+j*.2)*(10 if k==1 else 1) if n else None
                    p[field]={'n':n,'rmse':rmse,'mae':None if rmse is None else .8*rmse,
                        'aggregate_bias_pct':(-5.+i*2.+j) if n else None}
                reports.append(dict(dataset=ds,origin=origin,model=model,
                    cross_meter_native_aggregation_performed=False,by_meter=[p]))
    energy={'status':'COMPLETE_DESCRIPTIVE48CELL_ENERGY_DIAGNOSTICS_AFTER_FROZEN_SCORING',
        'original_primary_scores_replayed':True,'per_origin_model':reports}
    return release,score,energy

def main():
    release,score,energy=fixture();plots.validate_payloads(release,score,energy)
    checks=['Synthetic complete48cells20contrasts accepted']
    def reject(name,s,e):
        try:plots.validate_payloads(release,s,e)
        except ValueError:checks.append(name);return
        raise AssertionError('Accepted '+name)
    s=deepcopy(score);s['per_origin_metrics'].pop();reject('Missing score cell rejected',s,energy)
    s=deepcopy(score);s['per_origin_metrics'][0]['observed_rows']-=1;reject('Wrong RMSLE denominator rejected',s,energy)
    s=deepcopy(score);s['statistical_analysis']['contrasts'].pop();reject('Missing registered contrast rejected',s,energy)
    s=deepcopy(score);s['statistical_analysis']['contrasts'][1]['quantile_tails']=[.025,.975];reject('Unadjusted interval tails rejected',s,energy)
    s=deepcopy(score);s['statistical_analysis']['contrasts'][1]['point']['gain_pct']*=-1;reject('Reversed gain sign rejected',s,energy)
    e=deepcopy(energy);e['per_origin_model'].pop();reject('Missing energy cell rejected',score,e)
    e=deepcopy(energy);next(r for r in e['per_origin_model'] if r['dataset']=='cofactor2021')['by_meter'][0]['units']['hourly_native']='Wh';reject('Wrong energy units rejected',score,e)
    e=deepcopy(energy);e['per_origin_model'][0]['cross_meter_native_aggregation_performed']=True;reject('Mixed meter pooling rejected',score,e)
    report=plots.render(release,score,energy,OUT,synthetic=True)
    expected={'independent_origin_rmsle':48,'independent_h4_cluster_intervals':20,'independent_cofactor_energy_errors':96}
    for name,count in expected.items():
        path=OUT/f'SYNTHETIC_{name}.csv';table=pd.read_csv(path)
        assert len(table)==count
        image=Image.open(OUT/f'SYNTHETIC_{name}.png')
        assert image.width>=6000 and image.height>=2800
        assert all(abs(x-600)<.1 for x in image.info['dpi'])
        assert '<text' in (OUT/f'SYNTHETIC_{name}.svg').read_text(encoding='utf-8')
        with fitz.open(OUT/f'SYNTHETIC_{name}.pdf') as pdf:
            assert len(pdf)==1 and 'SYNTHETIC DATA ONLY' in pdf[0].get_text()
            assert pdf[0].get_fonts() and all(pdf.extract_font(f[0])[3] for f in pdf[0].get_fonts())
        preview=Image.open(OUT/f'SYNTHETIC_{name}_preview.png')
        preview.convert('L').save(OUT/f'SYNTHETIC_{name}_grayscale.png')
        checks.append(name+' CSV population and600dpi SVG text embedded PDF fonts checked')
    forest=pd.read_csv(OUT/'SYNTHETIC_independent_h4_cluster_intervals.csv')
    assert forest.gain_pct.isna().sum()==1 and forest.lower_gain_pct.isna().sum()==2
    assert (forest.gain_pct.dropna()<0).any() and (forest.gain_pct.dropna()>0).any()
    native=pd.read_csv(OUT/'SYNTHETIC_independent_cofactor_energy_errors.csv')
    missing=native[(native.origin=='2021-07-01') & native.field.isin(['daily_total','daily_max_hour_interval'])]
    assert len(missing)==12 and missing.value.isna().all() and missing.observations.eq(0).all()
    checks.append('Undefined gains suppressed intervals signed gains and absent daily values preserved')
    result={'status':'PASS_SYNTHETIC_THREE_FIGURE_RENDERER_AND_COMPLETE_OUTPUT_CONTRACT_GUARDS',
        'checks':checks,'check_count':len(checks),'synthetic':True,
        'real_forecasts_opened':False,'real_targets_opened':False,'actual_independent_results_plotted':False,
        'visual_qa':'Awaiting color and grayscale preview inspection',
        'implementation_sha256':plots.sha(Path(plots.__file__)),
        'outputs':{p.name:plots.sha(p) for p in sorted(OUT.iterdir())}}
    (OUT/'checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','check_count','actual_independent_results_plotted')}))

if __name__=='__main__':main()
