"""Check interval readers against completed real-study aggregate outputs."""
import importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('review_report',ROOT/'report.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
d=ROOT.parent/'lstm_fusion_v1/gate_scoring_v1'
s=r.read(d/'summary.json');f=r.pd.read_csv(d/'per_origin.csv')
means=f.groupby(['dataset','arm']).rmsle.mean();count=0
for arm,refs in s['comparisons'].items():
    for ref,results in refs.items():
        for ds,v in results.items():
            b,p,interval=r.unpack(ds,v)
            r.np.testing.assert_allclose([b,p],[means.loc[ds,ref],means.loc[ds,arm]],rtol=1e-12,atol=1e-12)
            r.need(len(interval)==2 and interval[0]<=interval[1],'Bad paired interval');count+=1
r.need(count==12,'Wrong validation roster')
for p in [ROOT/'report.py',ROOT/'wait_report.py']:compile(p.read_text(encoding='utf8'),str(p),'exec')
r.write(ROOT/'report_format_check.json',dict(status='PASS12_EXISTING_PAIRED_POINT_FORMAT_REPLAYS_AND_IMPORT',
    comparisons=count,full_future_report_executed=False,new_fits=0,target_values_read=False,
    pins={str(p):r.sha(p) for p in [Path(__file__),ROOT/'report.py',ROOT/'wait_report.py',d/'summary.json',d/'per_origin.csv']}))
print('PASS_REPORT_FORMAT_CHECK',count)
