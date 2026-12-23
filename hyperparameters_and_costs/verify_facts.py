"""Re-read the hyperparameter facts of COLLECTED_FACTS.md from the files it names and write verified_facts.json."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]
sys.stdout.reconfigure(encoding='utf-8')
out = {}
p = json.loads((R / 'stage3/capacity_search/protocol.json').read_text(encoding='utf-8-sig'))
out['lgb_parameters'] = p.get('lgb_parameters'); print('lgb_parameters', out['lgb_parameters'])
print('protocol keys', [k for k in p][:40])
for k in ['promotion', 'threshold', 'families', 'selection', 'early_stopping', 'seeds', 'seed']:
    hits = {kk: p[kk] for kk in p if k in kk.lower()}
    if hits:
        print(k, json.dumps(hits, ensure_ascii=False)[:600])
s = json.loads((R / 'stage3/capacity_search/run_v1/all_family_scores.json').read_text(encoding='utf-8-sig'))
print('all_family_scores type', type(s).__name__, (list(s)[:12] if isinstance(s, dict) else len(s)))
print(json.dumps(s, ensure_ascii=False)[:1500])
d = json.loads((R / 'stage3/primary_replication_decision_v1.json').read_text(encoding='utf-8-sig'))
print('decision', json.dumps(d, ensure_ascii=False)[:1500])
out['capacity_scores_raw'] = s; out['decision_raw'] = d
(HERE / 'verified_facts.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
