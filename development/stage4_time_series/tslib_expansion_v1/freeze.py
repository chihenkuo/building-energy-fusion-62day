import sys,datetime,py_compile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
from models import FAMILIES
need(not (ROOT/'release_v1.json').exists(),'Already frozen')
checks=read(ROOT/'backend_checks_v1.json')
need(checks['status']=='PASS_FIVE_MODELS_FULL_HORIZON_TRAIN_SAVE_RELOAD','Missing complete checks')
verify(checks['source_pins'])
need([x['family'] for x in checks['results']]==FAMILIES,'Wrong checked models')
main=read(HERE/'release_v2.json');external=read(HERE/'external_v1/release_v1.json')
pins={**main['pins'],**external['pins']}
paths=list(ROOT.glob('*.py'))+list((ROOT/'tslib_vendor').rglob('*.py'))
paths += [ROOT/'tslib_vendor/LICENSE',ROOT/'vendor_provenance.json',ROOT/'backend_checks_v1.json',HERE/'release_v2.json',HERE/'external_v1/release_v1.json',HERE/'convergence_extension_v1/release_v1.json']
paths += [HERE/'additional_sequence_v1'/p for p in ['worker.py','run.py','score_main.py','score_external.py','release_v1.json']]
import inspect
from neuralforecast.models import TiDE
from neuralforecast.common._base_model import BaseModel
import neuralforecast.core as nf_core
paths += [Path(inspect.getfile(TiDE)),Path(inspect.getfile(BaseModel)),Path(nf_core.__file__)]
for p in paths:pins[str(p.resolve())]=sha(p)
for p in ROOT.glob('*.py'):py_compile.compile(str(p),doraise=True)
jobs=[]
for dataset,origins,meters in [('main',['2016-07-01','2016-06-01','2016-08-01'],range(4)),('external',['2019-01-01','2019-04-01','2019-07-01','2019-10-01'],range(3))]:
    for origin in origins:
        for family in FAMILIES:
            for meter in meters:jobs.append(dict(dataset=dataset,origin=origin,family=family,meter=meter))
need(len(jobs)==120,'Wrong roster');verify(pins)
write(ROOT/'release_v1.json',{'status':'FROZEN120_FIVE_TSLIB_MODEL_JOBS','pins':pins,
    'package_versions':main['package_versions'],'created_at':datetime.datetime.now().astimezone().isoformat(),
    'families':FAMILIES,'jobs':jobs,'wall_seconds_per_job':5400,'real_model_fits_planned':240,
    'context_hours':CONTEXT,'horizon_hours':HORIZON,'selector_budget_steps':200,'random_seed':20261009,
    'source':'TSLib commit4e938a1767106324dd753b2a44832bf870a0252e MIT; TiDE via NeuralForecast3.3',
    'input_contract':'Per-stream eleven variables: historical EXOG10 then energy; no cross-building variable axis. Pooled parameter learning; energy-only loss. TimeXer native MS mode; remaining author networks final energy channel selection.',
    'future_covariates':{'TiDE':list(EXOG),'TimeXer':[],'iTransformer':[],'TimeMixer':[],'TSMixer':[]},
    'normalization':'Existing masked outer standardization. Author inner normalization retained; native missing placeholders retained. This is not a missing-data robustness ablation.',
    'architectures':'Author TimeXer/iTransformer/TimeMixer/TSMixer width64 depth2; TimeMixer channel-dependent moving-average multiscale mixing (2 downsampling levels). TiDE width128 depth2, layernorm=False: NF3.3 otherwise applies LayerNorm(1) to scalar MSE decoder output, suppressing its covariate contribution. Compact fixed configs, not tuned author benchmarks.',
    'evaluation':'All120 forecasts and project checkpoint reloads before new candidate scoring. Same targets, eligibility and fixed LGB127 fallback. Three main origins; four CU-BEMS origins. Descriptive exogenous-information differences must be disclosed.',
    'status_boundary':'CPU synthetic full-horizon checks passed; project GPU training and accuracy not yet measured.',
    'final_test_read':False,'novelty_claim':False,'primary_promoted':False})
print(sha(ROOT/'release_v1.json'),len(jobs),flush=True)
