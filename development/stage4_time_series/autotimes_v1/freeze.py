import sys,datetime,py_compile,inspect,importlib.metadata as metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
from models import FAMILIES
need(not (ROOT/'release_v1.json').exists(),'Already frozen')
checks=read(ROOT/'backend_checks_v1.json');verify(checks['source_pins'])
need(checks['status']=='PASS_THREE_ARMS_FULL_HORIZON_TRAIN_SAVE_RELOAD' and [x['family'] for x in checks['results']]==FAMILIES,'Incomplete checks')
main=read(HERE/'release_v2.json');external=read(HERE/'external_v1/release_v1.json')
pins={**main['pins'],**external['pins']}
paths=list(ROOT.rglob('*.py'))+[ROOT/'vendor_provenance.json',ROOT/'backend_checks_v1.json',ROOT/'README.txt',HERE/'release_v2.json',HERE/'external_v1/release_v1.json',HERE/'paper_models_v1/release_v1.json']
from neuralforecast.common._base_model import BaseModel
import neuralforecast.core as nf_core
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
paths += [Path(inspect.getfile(BaseModel)),Path(nf_core.__file__),Path(inspect.getfile(GPT2Model))]
vendor=read(ROOT/'vendor_provenance.json')
for f in vendor['files']:
    for key in ['source','vendored']:
        p=Path(f[key]);need(sha(p)==f[key+'_sha256'],'Changed author source');paths.append(p)
for p,h in vendor['checkpoint_files'].items():need(sha(p)==h,'Changed checkpoint');paths.append(Path(p))
author=RESEARCH/'reference_sources/autotimes_source_v1'
paths += [author/'exp/exp_long_term_forecasting.py',author/'scripts/method_generality/gpt2.sh']
for p in paths:
    pins[str(p.resolve())]=sha(p)
    if p.suffix=='.py':py_compile.compile(str(p),doraise=True)
jobs=[]
for dataset,origins,meters in [('main',['2016-07-01','2016-06-01','2016-08-01'],range(4)),('external',['2019-01-01','2019-04-01','2019-07-01','2019-10-01'],range(3))]:
    for origin in origins:
        for family in FAMILIES:
            for meter in meters:jobs.append(dict(dataset=dataset,origin=origin,family=family,meter=meter))
need(len(jobs)==72,'Wrong roster');verify(pins)
versions={**main['package_versions'],**{k:metadata.version(k) for k in ['transformers','safetensors']}}
write(ROOT/'release_v1.json',{'status':'FROZEN72_AUTOTIMES_AND_CONTROLS_JOBS','pins':pins,'package_versions':versions,
 'created_at':datetime.datetime.now().astimezone().isoformat(),'families':FAMILIES,'jobs':jobs,'wall_seconds_per_job':5400,
 'supervised_fits_planned':144,'context_hours':CONTEXT,'horizon_hours':HORIZON,'token_hours':96,'recursive_steps':16,
 'random_seed':20261009,'architecture':'Author GPT2 small 12layers768, frozen; tokenizer/detokenizer MLP2layers512 tanh dropout0.1; no timestamp embedding, matching author GPT2 script.',
 'controls':'Random initialized frozen GPT2 and identity backbone. All three arms have the same initial886624 trainable projector parameters; NoLM removes backbone compute and is not FLOPs-matched.',
 'training':'Maximum200selector updates, Adam LR0.002 constant, preceding1488hour full recursive validation masked MSE, refit selected steps. Same672+1488window support as compact neural benchmarks, with shifted96hour next-token target (hours96:768) and explicit observed-target mask.',
 'adaptations':['Compact update budget instead of author10epoch cosine schedule.','Outer masked standardization plus author inner window standardization.','Author input division changed to out-of-place for valid input gradients; exact numerical parity checked.','Long1488hour forecast uses16 own-prediction rolling steps, never ground-truth feedback.'],
 'future_covariates':[],'historical_covariates':[],
 'evaluation':'All72 forecasts and project checkpoint replays before scoring. Identical eligibility and fixed LGB127 fallback. No final-test access.',
 'pretraining_provenance':'Pinned GPT2 checkpoint. No claim of audited pretraining-data independence. Energy input is numeric embeddings; text tokenizer unused.',
 'status_boundary':'CPU synthetic full-horizon checks only; no project model accuracy yet.',
 'novelty_claim':False,'primary_promoted':False,'final_test_read':False})
print(sha(ROOT/'release_v1.json'),len(jobs),flush=True)
