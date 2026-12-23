from pathlib import Path
import json,hashlib,py_compile
root=Path(__file__).resolve().parent
assert not (root/'release_v1.json').exists()
p=root/'vendor_provenance.json';record=json.loads(p.read_text(encoding='utf-8'))
for row in record['files']:
    dest=Path(row['vendored_path']);old=dest.read_bytes()
    assert hashlib.sha256(old).hexdigest()==row['vendored_sha256']
    new=old.replace(b'\r\r\n',b'\n').replace(b'\r\n',b'\n')
    dest.write_bytes(new);row['vendored_sha256']=hashlib.sha256(new).hexdigest()
    row['patches'].append('Normalize Windows line endings; preserve explicit Python line continuations')
    py_compile.compile(str(dest),doraise=True)
p.write_text(json.dumps(record,indent=2),encoding='utf-8')
