"""Paired summaries and denominator sensitivity; no additional raw-data reads or fits."""
from pathlib import Path
import json
import math
import hashlib
import pandas as pd

HERE=Path(__file__).resolve().parent/'energy_diagnostics_v1'
p=HERE/'building_meter_metrics.csv'
digest=hashlib.sha256(p.read_bytes()).hexdigest()
d=pd.read_csv(p)
ref='full_meter_lgb_native_cap9999'
cand='full_meter_lgb_standard_clock_context_cap9999'
r=d.loc[d.model==ref].set_index('pair')
c=d.loc[d.model==cand].set_index('pair')
assert r.index.equals(c.index) and len(r)==2370
out={'scope':'Exposed DEV descriptive paired diagnostics; no significance or causal claims.',
     'pair_csv_sha256':digest,'reference':ref,'candidate':cand,'strata':[], 'tail_sensitivity':[]}
for label, ix in [('all',r.index)]+[(f'meter_{m}',r.index[r.meter==m]) for m in range(4)]:
    for metric in ('abs_bias_pct','cvrmse_pct','high_shortfall_pct'):
        a,b=r.loc[ix,metric],c.loc[ix,metric]
        assert a.isna().equals(b.isna())
        valid=a.notna();delta=b[valid]-a[valid]
        out['strata'].append({'stratum':label,'metric':metric,'valid_pairs':int(valid.sum()),
             'candidate_better_pairs':int(delta.lt(0).sum()),'ties':int(delta.eq(0).sum()),
             'candidate_worse_pairs':int(delta.gt(0).sum()),'median_paired_delta_percentage_points':float(delta.median()),
             'mean_paired_delta_percentage_points':float(delta.mean())})
for name,g in d.groupby('model'):
    s=g.dropna(subset=['abs_bias_pct']).sort_values('abs_bias_pct',ascending=False)
    k=math.ceil(len(s)*.01)
    out['tail_sensitivity'].append({'model':name,'valid_pairs':len(s),'largest_one_percent_pairs':k,
        'largest_one_percent_share_of_sum_abs_bias_pct':100*float(s.head(k).abs_bias_pct.sum()/s.abs_bias_pct.sum()),
        'largest_pairs':[{'building_id':int(x.building_id),'meter':int(x.meter),'observed_rows':int(x.n),
                           'actual_sum_native':float(x.actual_native),'predicted_sum_native':float(x.predicted_native),
                           'abs_bias_pct':float(x.abs_bias_pct)} for x in s.head(5).itertuples()]})
out['interpretation']=[
    'The clock-context model improves overall median absolute cumulative-reading bias and CVRMSE versus the equal-cap native model, but steam/hot-water median absolute bias is worse. Do not present universal meter-type benefit.',
    'Mean pairwise percentage errors are tail-sensitive; tiny actual totals can create very large ratios. Keep all defined ratios, report mean and median plus tail contribution; do not silently remove difficult pairs.',
    'High-load membership uses observed outcomes and a prior-data threshold. Underprediction conditional on high realized load can also arise from regression toward the conditional mean. This descriptive result alone does not identify a faulty loss or prove a correction will improve deployable forecasts.',
    'The 577027 high-load rows are about 16.68% of all development rows, not the top 5% of development outcomes: thresholds come from January-June and include seasonal distribution changes.',
    'Seven pairs (4322 rows) lack prior training thresholds; 38 zero-actual pairs remain in primary RMSLE and pair CSV but cannot have denominator-based energy ratios.',
    'No raw native totals are summed across different pairs/sites/meters; results are observed-reading aggregates, not verified complete energy accounting or savings.'
]
dest=HERE/'paired_sensitivity.json'
assert not dest.exists()
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
print(json.dumps({'all_strata':out['strata'][:3],'tail_shares':[{k:v for k,v in x.items() if k!='largest_pairs'} for x in out['tail_sensitivity']]},indent=2))
