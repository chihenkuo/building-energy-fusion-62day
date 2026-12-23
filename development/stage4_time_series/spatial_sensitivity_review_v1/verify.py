"""Independently replay omission by filtering raw saved group summaries instead of subtraction."""
from pathlib import Path
import csv,json,hashlib,math,statistics
H=Path(__file__).resolve().parent;R=H.parent
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
v=json.loads((H/'validation.json').read_text(encoding='utf8'))
for field in ['source_pins','output_pins']:
    for p,h in v[field].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
summaries={r['contrast']:r for r in v['summaries']};checked=0
for expected in rows(H/'site_omission_summary.csv'):
    s=summaries[expected['contrast']];site=int(expected['removed_site']);scores={}
    for role in ['baseline','candidate']:
        values=[]
        for origin in ['2016-06-01','2016-07-01','2016-08-01']:
            g=rows(R/s['source']/'gate_scoring_v1/main'/f'{origin}_{s[role]}_groups.csv')
            g=[r for r in g if int(r['site_id'])!=site]
            values.append(math.sqrt(math.fsum(float(r['sse']) for r in g)/sum(int(r['n']) for r in g)))
        scores[role]=statistics.mean(values)
        assert math.isclose(scores[role],float(expected[role+'_rmsle']),rel_tol=1e-11,abs_tol=1e-12)
    gain=100*(1-scores['candidate']/scores['baseline'])
    assert math.isclose(gain,float(expected['gain_pct']),rel_tol=1e-10,abs_tol=1e-10);checked+=1
assert checked==64
v['independent_filter_replay_omission_contrasts']=checked
v['analysis_script_sha256']=hashlib.sha256((H/'analyze.py').read_bytes()).hexdigest()
v['verification_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(H/'validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
print('PASS64_INDEPENDENT_FILTER_REPLAYS')
