"""Reuse the tested frozen readers on two newly completed historical cases."""
from pathlib import Path
import hashlib,json,py_compile
TS=Path(__file__).resolve().parent;OLD=TS/'fusion_ingestion_probe_v1/check.py';NEW=TS/'fusion_ingestion_probe_v2'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not NEW.exists();NEW.mkdir()
s=OLD.read_text(encoding='utf-8')
def swap(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
swap("    assert not (HERE/'result.json').exists(),'Existing completed probe'", "    outer=sys.argv[1];offset=int(sys.argv[2])\n    dest=HERE/f'main_{outer}_prior{offset}d';dest.mkdir(exist_ok=False)")
swap("==('main','2016-06-01',90)","==('main',outer,offset)")
swap("prefix='main_2016-06-01_prior90d'","prefix=f'main_{outer}_prior{offset}d'")
swap("(HERE/'result.json').write_text","(dest/'result.json').write_text")
s=s.replace('Only the first completed main historical case is tested.','Only this completed main historical case is tested.')
(NEW/'check.py').write_text(s,encoding='utf-8');py_compile.compile(str(NEW/'check.py'),doraise=True)
(NEW/'derivation.json').write_text(json.dumps(dict(parent=str(OLD),parent_sha256=sha(OLD),
    changes='Parameterize main outer origin and history offset; store each result independently. Reader, prediction, hurdle replay, feature and access guards unchanged.',
    cases=[dict(outer='2016-06-01',offset=62),dict(outer='2016-07-01',offset=90)],
    original_modified=False,derived_sha256=sha(NEW/'check.py')),indent=2),encoding='utf-8')
print(NEW)
