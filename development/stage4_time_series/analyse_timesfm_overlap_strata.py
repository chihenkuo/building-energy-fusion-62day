"""Metadata-defined corpus-risk sensitivity; no model retraining or future-data fetch."""
from panel import *
review=read(HERE/'pretraining_review_v1/review.json');verify(review['artifact_pins'])
mapping_path=HERE/'pretraining_review_v1/bdg2_to_ashrae_metadata_mapping.csv';mapping=pd.read_csv(mapping_path)
ids=set(mapping.building_id_kaggle.dropna().astype(int))
need(len(ids)==605,'Unexpected corpus-risk building mapping')
root=HERE/'scoring_v2/2016-07-01_TimesFM3';keys=['building_id','meter','site_id']
b=pd.read_csv(root/'fixed_LGB127_groups.csv');m=pd.read_csv(root/'sequence_plus_fixed_fallback_groups.csv')
g=b.merge(m,on=keys,validate='one_to_one',suffixes=('_reference','_model'))
need(len(g)==len(b)==len(m) and np.array_equal(g.n_reference,g.n_model),'Unmatched error population')
g['known_corpus_risk']=g.building_id.isin(ids)
rows=[]
for flag,part in g.groupby('known_corpus_risk'):
    r=np.sqrt(part.sse_reference.sum()/part.n_reference.sum());s=np.sqrt(part.sse_model.sum()/part.n_model.sum())
    rows.append({'stratum':'Mapped BDG2 corpus-risk buildings' if flag else 'No mapping to the four identified BDG2 corpus sites',
        'buildings':int(part.building_id.nunique()),'streams':len(part),'rows':int(part.n_model.sum()),'reference_rmsle':float(r),'timesfm_rmsle':float(s),
        'pooled_gain_pct':float(100*(1-s/r)),
        'reference_macro_stream_rmsle':float(np.sqrt(part.sse_reference/part.n_reference).mean()),
        'timesfm_macro_stream_rmsle':float(np.sqrt(part.sse_model/part.n_model).mean())})
out=HERE/'descriptive_contrasts_v1/2016-07-01_TimesFM3/corpus_risk_sensitivity.json'
write(out,{'status':'COMPLETE_METADATA_DEFINED_CORPUS_RISK_SENSITIVITY','rows':rows,
    'sources':{str(p.resolve()):sha(p) for p in [mapping_path,HERE/'pretraining_review_v1/review.json',root/'fixed_LGB127_groups.csv',root/'sequence_plus_fixed_fallback_groups.csv',Path(__file__)]},
    'limitations':['Declared-corpus overlap risk,not verified exposure of these exact checkpoint examples.','Unmapped rows are not certified unseen;other web/corpus sources remain unresolved.','Strata also differ in sites and climates;this contrast cannot identify a causal effect of pretraining overlap.','No targets beyond previously completed July development scoring were read.'],
    'final_test_read':False,'clean_zero_shot_claim':False})
print(rows,flush=True)
