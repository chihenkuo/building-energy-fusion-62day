"""Bind complete hypothesis families before outcome access, then analyze all.

The schema is an implementation contract, not a registration or an actual
candidate decision. It never reads raw targets or selects a favorable contrast.
"""
import numpy as np
import pandas as pd
from paired_cluster_intervals_v1 import paired_intervals,need,KEYS

SCOPES=('year_entry_primary','four_origin_prequential_secondary')
DATASETS=('bdg2017','cofactor2021')

def validate(release):
    spec=release.get('statistical_analysis')
    need(isinstance(spec,dict) and set(spec)=={'schema','method','replicates','seed','families'},'Exact frozen analysis schema required')
    need(spec['schema']=='frozen_cluster_analysis_v1' and spec['method']=='paired_cluster_percentile_bonferroni','Unbound analysis method')
    for key in ['seed','replicates']:
        need(isinstance(spec[key],int) and not isinstance(spec[key],bool) and spec[key]>=0,'Explicit integer '+key+' required')
    need(spec['replicates']>=100,'Insufficient bootstrap budget')
    models=release['models'];names={m['name']:m['role'] for m in models}
    need(len(names)==len(models) and list(names.values()).count('candidate')==1,'One uniquely named primary candidate required')
    families=spec['families'];need(isinstance(families,list) and len(families)==2,'Separate primary and secondary families required')
    need({f['scope'] for f in families}==set(SCOPES),'Missing or duplicate analysis scope')
    seen=set();labels=set()
    for family in families:
        need(set(family)=={'name','scope','family_alpha','contrasts'},'Exact family declaration required')
        label=family['name'];need(isinstance(label,str) and label.strip() and label not in labels,'Duplicate/empty family name');labels.add(label)
        alpha=family['family_alpha'];need(not isinstance(alpha,bool) and isinstance(alpha,(int,float)) and np.isfinite(alpha) and 0<alpha<1,'Invalid family alpha')
        contrasts=family['contrasts'];need(isinstance(contrasts,list) and len(contrasts)>0,'Empty contrast family')
        need({c['dataset'] for c in contrasts}==set(DATASETS),'Each family must declare both datasets')
        need(spec['replicates']*alpha/(2*len(contrasts))>=10,'Insufficient replicates for complete family tails')
        for c in contrasts:
            need(set(c)=={'dataset','candidate','control'},'Exact contrast declaration required')
            need(c['dataset'] in DATASETS and c['candidate'] in names and c['control'] in names,'Unregistered contrast member')
            need(names[c['candidate']]=='candidate' and names[c['control']]=='control','Contrast roles differ from fixed roster')
            key=(family['scope'],c['dataset'],c['candidate'],c['control'])
            need(key not in seen,'Duplicate registered contrast');seen.add(key)
    return spec

def analyze(release,groups,rosters,metrics):
    spec=validate(release);need(set(rosters)==set(DATASETS),'Both target-free rosters required')
    reports=[]
    for family in spec['families']:
        for contrast in family['contrasts']:
            ds=contrast['dataset'];year='2017' if ds=='bdg2017' else '2021'
            origins=[year+'-01-01']
            if family['scope']==SCOPES[1]:origins.extend(year+x for x in ['-04-01','-07-01','-10-01'])
            result=paired_intervals(groups,rosters[ds],**contrast,origins=origins,
                replicates=spec['replicates'],seed=spec['seed'],family_size=len(family['contrasts']),family_alpha=family['family_alpha'])
            for role in ['candidate','control']:
                scored=[x for x in metrics if x['dataset']==ds and x['origin'] in origins and x['model']==contrast[role]]
                need(len(scored)==len(origins) and {x['origin'] for x in scored}==set(origins),'Missing or duplicate metric for contrast')
                np.testing.assert_allclose(result['point'][role+'_rmsle'],np.mean([x['rmsle'] for x in scored]),rtol=1e-12,atol=1e-12)
            result['family_name']=family['name'];result['family_size_derived_from_full_declaration']=True
            result['interval_status']='COMPUTED' if result['intervals']['gain_pct'] is not None else 'SUPPRESSED_DEGENERATE_RESAMPLES'
            reports.append(result)
    return dict(status='COMPLETE_ALL_FROZEN_CLUSTER_CONTRASTS',contrasts=reports,
        count=len(reports),model_selection_performed=False,
        limitation='Approximate conditional bootstrap intervals. Separate primary and secondary families; no joint all-family error-rate claim. Does not establish untouched data, uncontaminated pretraining, or superiority over published literature.')
