from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parent
p=ROOT/'author_vendor/gpt2.py'
text=p.read_text(encoding='utf-8')
assert text.count('x_enc /= stdev')==1
p.write_text(text.replace('x_enc /= stdev','x_enc = x_enc / stdev'),encoding='utf-8',newline='\n')
r=json.loads((ROOT/'vendor_provenance.json').read_text(encoding='utf-8'))
for f in r['files']:
    if Path(f['vendored'])==p:f['vendored_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
r['changes']='Namespace isolation; normalized line endings; out-of-place x_enc division preserves numerical equations and fixes author in-place autograd failure when input gradients are requested.'
(ROOT/'vendor_provenance.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
