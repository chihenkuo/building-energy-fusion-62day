"""Render the already audited nine paired comparisons; no fits or raw labels."""
from pathlib import Path
import csv
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / 'cutoff_history_analysis' / 'run_v1'
OUT = HERE / 'cutoff_ablation_figure_v2'
OUT.mkdir(exist_ok=False)
def read(name):
    return json.loads((SRC / name).read_text(encoding='utf-8-sig'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert read('audit.json')['status'] == 'passed'
points = read('overall_comparisons.json')
metrics = {r['model']: r for r in read('overall_metrics.json')}
with (SRC / 'paired_cluster_intervals.csv').open(encoding='utf-8', newline='') as f:
    intervals = list(csv.DictReader(f))
assert len(points) == len(intervals) == 9
names = {'cutoff_direct':'Direct', 'cutoff_level':'Level', 'cutoff_state':'State',
         'full_meter_lgb_native':'Full native',
         'full_meter_lgb_standard_clock_context':'Full clock'}
rows = []
for p, ci in zip(points, intervals):
    assert (p['candidate'],p['reference']) == (ci['candidate'],ci['reference'])
    for key, met in [('pooled_rmsle', 'pooled_rmsle'),
                     ('macro_building_meter_rmsle', 'macro_building_meter_rmsle')]:
        check = 100 * (1-metrics[p['candidate']][met]/metrics[p['reference']][met])
        assert abs(check-p[key+'_improvement_pct']) < 1e-10
        assert int(ci[key+'_improvement_pct_defined_replicates']) == 2000
    rows.append({**p, **{k:float(v) for k,v in ci.items() if k not in ('candidate','reference')}})
(OUT/'plotted_data.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':0.8})
fig, axes = plt.subplots(1,2,figsize=(12.2,7.4),sharey=True)
fig.subplots_adjust(left=.225,right=.975,top=.81,bottom=.255,wspace=.16)
y = np.arange(9)
labels = [f"{names[r['candidate']]} / {names[r['reference']]}" for r in rows]
for ax, key, title in zip(axes,
        ['pooled_rmsle','macro_building_meter_rmsle'],
        ['A  Pooled RMSLE','B  Mean building–meter RMSLE']):
    point = np.array([r[key+'_improvement_pct'] for r in rows])
    lo = np.array([r[key+'_improvement_pct_p025'] for r in rows])
    hi = np.array([r[key+'_improvement_pct_p975'] for r in rows])
    ax.axvline(0,color='#353535',linewidth=1.05,zorder=1)
    ax.axhline(2.5,color='#bbbbbb',linewidth=.7)
    ax.axhline(5.5,color='#bbbbbb',linewidth=.7)
    for j in range(9):
        ax.plot([lo[j],hi[j]],[j,j],color='#345f84',linewidth=1.6,zorder=2)
        ax.plot([lo[j],lo[j],hi[j],hi[j]],[j-.07,j+.07,j-.07,j+.07],
                linestyle='none',marker='|',color='#345f84',markersize=6)
        ax.plot(point[j],j,'o',color='#345f84',markersize=5.3,zorder=3)
    ax.set_xlim(-5.2,1.45)
    ax.set_xticks([-5,-4,-3,-2,-1,0,1])
    ax.grid(axis='x',color='#e6e6e6',linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_title(title,loc='left',fontsize=12,pad=17,fontweight='bold')
    ax.set_xlabel('Relative error reduction (%)',labelpad=9)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=9)
axes[0].set_yticks(y,labels)
axes[0].invert_yaxis()
fig.suptitle('Fixed-origin history features: paired ablation results',
             x=.035,y=.965,ha='left',fontsize=17,fontweight='bold')
fig.text(.035,.908,'July–August 2016 · 3,460,272 rows · 1,442 buildings · reused development data',
         fontsize=11,color='#454545')
fig.text(.035,.122,'Points: observed paired differences. Lines: 95% percentile intervals from 2,000 paired building resamples.',fontsize=9.5)
fig.text(.035,.089,'Positive values mean improvement. Macro error weights each of 2,370 building–meter pairs equally.',fontsize=9.5)
fig.text(.035,.056,'One training seed and one reused time block: intervals do not measure season or training-seed uncertainty.',fontsize=9.5)
for suffix in ('png','pdf','svg'):
    fig.savefig(OUT/f'cutoff_history_paired_comparisons.{suffix}',dpi=180,facecolor='white')
plt.close(fig)
sources = ['audit.json','overall_comparisons.json','overall_metrics.json','paired_cluster_intervals.csv','manifest.json']
receipt = {'status':'NUMERIC_CHECKS_PASSED_VISUAL_QA_PENDING','comparisons':9,
           'source_sha256':{str(SRC/f):sha(SRC/f) for f in sources},
           'script_sha256':sha(Path(__file__)),
           'exports_sha256':{p.name:sha(p) for p in OUT.iterdir() if p.is_file()},
           'rendering':'Standalone static scientific figure, not an HTML report or dashboard.',
           'limitations':'Conditional paired-building intervals on reused development; no seed/season independence claim.'}
(OUT/'render_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps({'status':receipt['status'],'folder':str(OUT),'comparisons':len(rows)}))
