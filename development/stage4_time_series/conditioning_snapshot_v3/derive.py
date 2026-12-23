"""Preserve July snapshot; derive identical aggregate replay for June."""
from pathlib import Path
import hashlib,json
H=Path(__file__).resolve().parent;old=H.parent/'conditioning_snapshot_v2/analyse.py'
s=old.read_text(encoding='utf8')
changes={
 'Partial, read-only July factorial review':'Partial, read-only June factorial review',
 "ORIGIN = '2016-07-01'":"ORIGIN = '2016-06-01'",
 "'COMPLETE_JULY_SIX_FAMILY_AGGREGATE_REPLAY'":"'COMPLETE_JUNE_SIX_FAMILY_AGGREGATE_REPLAY'",
 '24 July arm-family scores':'24 June arm-family scores',
 'Only July is included; other two origins remain in progress.':'This artifact includes June only. July is separately complete; August remains pending.',
}
for a,b in changes.items():
    assert s.count(a)==1,a
    s=s.replace(a,b)
p=H/'analyse.py';assert not p.exists();p.write_text(s,encoding='utf8')
out={'parent':str(old),'parent_sha256':hashlib.sha256(old.read_bytes()).hexdigest(),'derived_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'changes':changes,'method_changed':False}
(H/'derivation.json').write_text(json.dumps(out,indent=2),encoding='utf8')
