"""Preserve the existing hurdle recipe; change only its dataset feature guard."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent;R=H.parent
source=R/'external_candidates/cu_bems/hurdle_replication_v1/external_head_v2.py'
dest=H/'cofactor_hurdle_head_v1.py'
old="need(len(train_features.columns) == 57, 'Requires the unchanged CU-BEMS context57-feature contract')"
new="need(list(train_features.columns) == ['hour_sin','hour_cos','week_sin','week_cos','year_sin','year_cos','air_temperature','air_temperature_missing','hour','day_of_week','month','building_id'], 'Requires the unchanged COFACTOR12-feature contract')"
text=source.read_text(encoding='utf8');assert text.count(old)==1 and not dest.exists()
derived=text.replace(old,new)
with dest.open('x',encoding='utf8',newline='\n') as f:f.write(derived)
assert dest.read_text(encoding='utf8').replace(new,old)==text
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with (H/'cofactor_hurdle_head_derivation_v1.json').open('x',encoding='utf8') as f:
    json.dump(dict(status='EXACT_PARENT_REPLAY_WITH_ONE_FEATURE_CONTRACT_REPLACEMENT',
        source=str(source.resolve()),source_sha256=sha(source),derived=str(dest.resolve()),derived_sha256=sha(dest),
        old_guard=old,new_guard=new,parameters_and_training_logic_unchanged=True),f,indent=2)
print('DERIVED_COFACTOR12_HURDLE_ONLY_FEATURE_GUARD_CHANGED',sha(dest))
