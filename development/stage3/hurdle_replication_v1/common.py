import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
OLD=HERE.parent/'matched_hurdle'
FORWARD=HERE.parent/'forward_validation_runner'
sys.path.insert(0,str(FORWARD));sys.path.insert(0,str(OLD))
import forward_core as core
import storage_adapter as storage
import estimator
META=['original_row_id','building_id','meter','site_id','timestamp']
ORIGINS=['2016-06-01','2016-08-01']
def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def verify(pins):
    for p,h in pins.items():need(sha(p)==h,'Changed artifact:'+p)
def prepared(entry):
    binding_path=FORWARD/'root_execution_binding_v1.json';binding=read(binding_path)
    b=core.bind_candidates(binding_path.read_bytes(),'81d6aa7e045a45592dbf6f536da08dc1fae7b0444e78ed76743b860a3eec932e',
       (RESEARCH/binding['capacity_output_audit_path']).read_bytes(),(HERE.parent/'capacity_search/protocol.json').read_bytes())
    m=read(entry['path'])
    return storage.load_prepared(entry['path'],entry['sha256'],b,m['source_sha256'])
